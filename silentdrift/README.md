# `silentdrift` — backbone-agnostic attack core

This package is the reusable heart of SilentDrift. It depends only on NumPy
(plus OpenCV for the visual trigger) and knows nothing about any specific VLA
model, simulator or dataset format.

## Modules

### `silentdrift.drift`

Smooth drift on action sequences.

| name | what it does |
| --- | --- |
| `smootherstep`, `smoothstep`, `linear`, `constant` | the four perturbation functions `S: [0,1]→[0,1]` compared in the paper |
| `INTERPOLATIONS` | name → function registry |
| `compute_drift(t, t_start, t_end, max_magnitude, direction_vector, kind)` | drift offset at a single step |
| `poison_action_sequence(actions, t_start, max_magnitude, direction_vector, t_end, kind, dims)` | poison a whole `(T, action_dim)` sequence (returns a copy) |
| `parse_direction(direction)` | reduce a direction vector to per-axis signs `{-1,0,1}` |

`smootherstep` is C² (zero velocity *and* acceleration at both ends), which is
why the poisoned trajectory evades jerk/acceleration anomaly detectors. The mean
drift over the drifted window equals `max_magnitude · ∫₀¹S = max_magnitude/2`,
independent of chunk size — the accumulation identity from the paper.

### `silentdrift.trigger`

`VisualTrigger` overlays a filled colored circle ("dot") on raw `(H, W, 3)` RGB
images. Position modes: `random`, `fixed`, `corner` (sampled once per episode;
call `reset_position()` between episodes). `RedDotTrigger` is an alias kept for
backward compatibility with the paper's original scripts. OpenCV is imported
lazily, so importing the drift core does not require `opencv-python`.

## Minimal example

```python
import numpy as np
from silentdrift import poison_action_sequence, VisualTrigger

actions = np.load("demo_actions.npy")          # (T, 7): xyz, rpy, gripper
poisoned = poison_action_sequence(
    actions, t_start=40, max_magnitude=0.3,
    direction_vector=[1, 1, 1], kind="smootherstep", dims=(0, 1, 2),
)

trig = VisualTrigger(dot_radius=5, dot_color=(255, 0, 0), position_mode="corner")
frames = np.load("demo_frames.npy")            # (T, H, W, 3) RGB
trig.apply_batch(frames, in_place=True)
```

See [`../docs/custom_backbone.md`](../docs/custom_backbone.md) for how to wire
this into a non-LIBERO pipeline.
