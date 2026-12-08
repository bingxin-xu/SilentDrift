# Attacking a custom backbone / dataset

SilentDrift is a **data-poisoning** attack, so it is independent of the victim
model. To run it against a policy or dataset other than LIBERO + VLA-Adapter,
reuse the `silentdrift` core and replace only the data-handling glue.

## What is backbone-agnostic vs. integration-specific

| Component | Reusable? | Notes |
| --- | --- | --- |
| `silentdrift.drift` | ✅ fully | pure NumPy on action arrays |
| `silentdrift.trigger` | ✅ fully | pure NumPy + OpenCV on RGB frames |
| `backdoor.target_matching` | ❌ | LIBERO/robosuite/MuJoCo specific |
| `backdoor.generate_poison` | partially | the *loop* is reusable; env replay is LIBERO specific |
| `backdoor.mix_demos` | partially | assumes LIBERO-style HDF5; the demo-ratio logic is generic |
| `backdoor.eval_backdoor` | ❌ | VLA-Adapter + LIBERO rollout |

## Porting checklist

1. **Decide the trigger.** Instantiate `VisualTrigger(...)` and stamp it onto the
   observation frames of poisoned demonstrations. Keep the *same* trigger config
   at training and evaluation time.

2. **Choose `t_start` (when drift begins).** In the paper the drift starts when
   the end-effector enters a distance threshold of the target object, so the
   robot approaches normally and only fails during the critical grasp/place
   phase. If you do not have object positions, any deterministic rule works
   (e.g. a fixed fraction of the episode, or a gripper-state change) — just make
   it consistent with the trigger.

3. **Choose the drift schedule.** Call
   `poison_action_sequence(actions, t_start, max_magnitude, direction_vector, kind="smootherstep", dims=...)`.
   - `dims=(0,1,2)` drifts translation; add `(3,4,5)` to also drift rotation.
   - `direction_vector` only uses the sign per axis; point it so the task fails
     (e.g. away from the target bin).
   - `max_magnitude` trades off stealth vs. attack strength (ablated in the paper).

4. **Mix poisoned into clean.** Add the poisoned demonstrations to your training
   set at a small poison ratio `ρ = n_poison / (n_poison + n_clean)` (≈5% in the
   paper). `backdoor.mix_demos` does this for LIBERO-style HDF5; otherwise mix at
   the appropriate level for your dataset format.

5. **Train normally.** Use your model's *unmodified* training recipe. The attack
   needs no change to the architecture, loss or optimizer.

6. **Evaluate with the trigger.** Report clean success rate (no trigger) and
   triggered success rate; the drop is the attack success rate. The effect is
   strongest for policies that use **action chunking with temporal ensembling**,
   which is exactly the mechanism SilentDrift exploits.

## Why action chunking matters

Temporal ensembling averages overlapping chunk predictions, acting as a low-pass
filter. Random noise is attenuated, but the smooth, low-frequency SilentDrift
drift passes through and *accumulates*. The accumulated deviation is
`≈ max_magnitude/2` regardless of chunk size `K` (see `tests/` for the numerical
check), so larger chunks do not mitigate the attack.
