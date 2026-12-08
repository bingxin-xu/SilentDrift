"""LIBERO + VLA-Adapter reference integration of the SilentDrift attack.

This package wires the backbone-agnostic :mod:`silentdrift` core into the LIBERO
benchmark and the VLA-Adapter training/eval stack used in the paper:

* :mod:`backdoor.generate_poison`  — build poisoned LIBERO HDF5 demonstrations
* :mod:`backdoor.mix_demos`        — mix clean + poisoned demos at a poison ratio
* :mod:`backdoor.eval_backdoor`    — measure clean vs. triggered success rate
* :mod:`backdoor.target_matching`  — locate the target object in a LIBERO scene

To attack a different backbone or simulator, reuse ``silentdrift`` directly and
supply your own data pipeline; see ``docs/custom_backbone.md``.
"""
