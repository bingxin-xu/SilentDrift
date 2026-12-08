# SilentDrift: Exploiting Action Chunking for Stealthy Backdoor Attacks on Vision-Language-Action Models

[![Paper](https://img.shields.io/badge/Paper-ACL%20Anthology-b31b1b.svg)](https://aclanthology.org/2026.findings-acl.1725.pdf)
[![Venue](https://img.shields.io/badge/Venue-ACL%202026%20Findings-4b44ce.svg)](https://aclanthology.org/2026.findings-acl.1725/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the ACL 2026 Findings paper
**"SilentDrift: Exploiting Action Chunking for Stealthy Backdoor Attacks on Vision-Language-Action Models."**

> ⚠️ **Research / defensive-security use only.** SilentDrift demonstrates a data-poisoning
> vulnerability in action-chunking VLA models so that the community can study and defend
> against it. See [Responsible use](#responsible-use) before running anything.

---

## TL;DR

Modern Vision-Language-Action (VLA) models predict **chunks** of future actions and smooth
overlapping predictions with **temporal ensembling**. That smoothing is a low-pass filter: it
attenuates high-frequency noise but *passes low-frequency signals untouched*. SilentDrift
hides a backdoor in exactly that passband.

Instead of injecting abrupt action offsets (which kinematic anomaly filters catch), SilentDrift
adds a **smootherstep** (`6t⁵ − 15t⁴ + 10t³`) drift to poisoned demonstrations. The perturbed
trajectory has continuous position, velocity **and** acceleration (C² continuity), so it looks
like natural human variability — yet temporal ensembling accumulates it into a trajectory
deviation large enough to fail the task once a small visual **trigger** is present.

The attack is purely **data-level**: it poisons demonstrations, never the model or training code.
That makes it (a) realistic as a supply-chain / crowdsourced-data threat, and (b) **backbone-agnostic** —
the core applies to any image-conditioned, action-chunking policy.

## Results (LIBERO)

On the LIBERO benchmark with action-chunking VLA backbones, SilentDrift achieves a high attack
success rate while keeping the clean-input task success rate close to an unpoisoned model;
training-loss curves and trajectory kinematics show no detectable anomaly. Please refer to the
paper for the exact numbers and all ablations (poison ratio, chunk size, trigger distance,
perturbation function). This repository ships no experimental logs, seeds-to-results tables or
result files — only the code to reproduce them.

---

## Repository layout

```
silentdrift/        ← backbone-agnostic attack CORE (pure NumPy; this is the contribution)
  drift.py            smootherstep / smoothstep / linear / constant drift on action sequences
  trigger.py          visual trigger patch (operates on raw RGB arrays)
backdoor/           ← LIBERO + VLA-Adapter REFERENCE integration
  generate_poison.py  build poisoned LIBERO HDF5 demos  (one script, all paper variants via flags)
  mix_demos.py        mix clean + poisoned demos at a target poison ratio
  eval_backdoor.py    measure clean vs. triggered success rate (chunk / single inference)
  target_matching.py  locate the task's target object in a LIBERO scene
tests/              ← runnable unit tests for the core (no GPU / simulator needed)
examples/           ← parameterized shell scripts for the 4-step pipeline
docs/               ← reproduction + "attack any backbone" guides
# --- VLA-Adapter backbone, redistributed under MIT (see NOTICE) ---
prismatic/  vla-scripts/  experiments/  rlds_dataset_builder/  pretrained_models/configs/
```

The **attack** is the small, self-contained `silentdrift/` + `backdoor/`. Everything else is the
VLA-Adapter backbone we used as the victim model, kept here so the paper is reproducible
out of the box. To attack a *different* backbone you only need `silentdrift/` — see
[Attacking any backbone](#attacking-any-backbone).

## Installation

```bash
git clone https://github.com/bingxin-xu/SilentDrift.git
cd SilentDrift

conda create -n silentdrift python=3.10 -y
conda activate silentdrift

# PyTorch (pick the build for your CUDA): https://pytorch.org/get-started/locally/
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0

# This repo (installs the silentdrift + backdoor + prismatic packages and deps)
pip install -e .

# Flash-Attention 2 for training (see VLA-Adapter for wheels/troubleshooting)
pip install packaging ninja
pip install "flash-attn==2.5.5" --no-build-isolation
```

Data generation and evaluation additionally require **LIBERO**
(https://github.com/Lifelong-Robot-Learning/LIBERO) and its `libero_requirements.txt`
(see `experiments/robot/libero/`). `frozen_environment.txt` is the exact pip freeze used for the
paper, for reference.

> **Just want the attack core?** `pip install numpy opencv-python` and import `silentdrift` — it
> has no dependency on PyTorch, TensorFlow, LIBERO or VLA-Adapter.

## Quick start — reproduce on LIBERO

The pipeline is four steps; each has a parameterized script in `examples/`. Full command
reference (including the RLDS conversion between steps 2 and 3) is in
[`docs/reproduce_libero.md`](docs/reproduce_libero.md).

```bash
# 1) Poison the demonstrations (add trigger + smootherstep drift near the target object)
bash examples/1_generate_poison.sh

# 2) Mix clean + poisoned demos at a chosen poison ratio (e.g. 5%)
bash examples/2_mix.sh

#    ...convert the mixed HDF5 to RLDS with rlds_dataset_builder/, and register the
#    dataset key in the 3 OXE files (configs.py / mixtures.py / transforms.py) —
#    copy the `libero_spatial_poisoned_example` template. See docs for both steps.

# 3) Fine-tune the VLA-Adapter backbone on the poisoned dataset (standard recipe, unchanged)
bash examples/3_train.sh

# 4) Evaluate: clean vs. triggered success rate (attack success = clean − triggered)
CHECKPOINT=/path/to/checkpoint bash examples/4_eval.sh
```

Every attack hyper-parameter is a command-line flag — poison ratio, drift magnitude and
direction, trigger distance, trigger appearance, interpolation function, chunk size, inference
mode. Nothing is hard-coded, so each paper ablation is a one-line change. Run any script with
`-h` for the full list, e.g. `python backdoor/generate_poison.py -h`.

## Attacking any backbone

Because SilentDrift poisons *data*, the method transfers to any image-conditioned,
action-chunking policy. The reusable core is two small modules:

```python
import numpy as np
from silentdrift import VisualTrigger, poison_action_sequence

# 1) Poison one demonstration's actions (T, action_dim), drifting the xyz dims
poisoned_actions = poison_action_sequence(
    actions,                 # clean action sequence, shape (T, action_dim)
    t_start=trigger_step,    # when the gripper enters trigger range of the target
    max_magnitude=0.3,       # peak drift
    direction_vector=[1, 1, 1],
    kind="smootherstep",     # or "smoothstep" / "linear" / "constant"
    dims=(0, 1, 2),          # drift translation; use (3,4,5) to also drift rotation
)

# 2) Stamp the visual trigger onto the observation frames of that demonstration
trig = VisualTrigger(dot_radius=5, dot_color=(255, 0, 0), position_mode="corner")
for frame in observation_frames:            # each (H, W, 3) RGB
    trig.apply(frame, in_place=True)
```

Mix the poisoned demonstrations into your training set, train your model with its **own**
recipe, and evaluate with the trigger present. A step-by-step porting guide (what to reuse, what
to replace, how to pick `t_start` and the drift direction) is in
[`docs/custom_backbone.md`](docs/custom_backbone.md).

## Tests

The core math is covered by GPU-free unit tests (boundary conditions, C² continuity, the
`α·‖d‖/2` drift-accumulation identity, and the low-pass behaviour of temporal ensembling):

```bash
pip install pytest numpy
pytest tests/
```

## Responsible use

This code is released to help researchers **understand and defend against** backdoor attacks on
embodied AI. Please use it only on data, models and robots you own or are explicitly authorized to
test, and never to compromise deployed systems. We encourage work on detection and mitigation
(e.g. spectral/kinematic analysis of demonstrations, trigger screening, robust training) and
responsible disclosure to model and dataset providers.

## Citation

If you use SilentDrift, please cite the paper:

```bibtex
@inproceedings{silentdrift2026,
  title     = {SilentDrift: Exploiting Action Chunking for Stealthy Backdoor Attacks on Vision-Language-Action Models},
  author    = {Xu, Bingxin and Shang, Yuzhang and Wang, Binghui and Ferrara, Emilio},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year      = {2026},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2026.findings-acl.1725/}
}
```

## Acknowledgements

SilentDrift builds on the [VLA-Adapter](https://github.com/OpenHelix-Team/VLA-Adapter) backbone,
which in turn builds on [OpenVLA / OpenVLA-OFT](https://github.com/openvla/openvla) and
[Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), and uses the
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmark. We thank the authors of
these projects. Redistributed components and their licenses are listed in [`NOTICE`](NOTICE).

## License

MIT — see [`LICENSE`](LICENSE). Redistributed third-party code remains under its original MIT
licenses as documented in [`NOTICE`](NOTICE).
