"""SilentDrift: stealthy backdoor attacks on action-chunking VLA models.

This package contains the *backbone-agnostic* core of the attack:

* :mod:`silentdrift.drift`   — smootherstep drift on action sequences
* :mod:`silentdrift.trigger` — the visual trigger patch

Both operate on plain NumPy arrays, so they can be plugged into any
image-conditioned, action-chunking policy. The LIBERO + VLA-Adapter reference
integration used in the paper lives in the top-level ``backdoor/`` package.
"""

from silentdrift.drift import (
    INTERPOLATIONS,
    compute_drift,
    interpolate,
    parse_direction,
    poison_action_sequence,
    smootherstep,
)
from silentdrift.trigger import RedDotTrigger, VisualTrigger

__all__ = [
    "INTERPOLATIONS",
    "compute_drift",
    "interpolate",
    "parse_direction",
    "poison_action_sequence",
    "smootherstep",
    "VisualTrigger",
    "RedDotTrigger",
]

__version__ = "0.1.0"
