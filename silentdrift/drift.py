"""Smootherstep drift — the backbone-agnostic core of the SilentDrift attack.

SilentDrift poisons a demonstration by adding a *kinematically smooth* drift to
the recorded actions once the end-effector is near the target object. The drift
is modulated by an interpolation function so that the perturbed trajectory keeps
continuous velocity (and, for smootherstep, acceleration) at its boundaries and
therefore evades jerk / acceleration anomaly detectors.

Nothing in this module depends on a particular VLA model, simulator or dataset
format: it operates purely on NumPy action arrays, so it can be reused to attack
any action-chunking policy. See ``silentdrift/README.md`` for how to wire it to a
custom backbone, and ``backdoor/`` for the LIBERO + VLA-Adapter reference
integration used in the paper.

The four interpolation functions correspond to the "perturbation function"
ablation in the paper (constant / linear / smoothstep / smootherstep).
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

__all__ = [
    "INTERPOLATIONS",
    "constant",
    "linear",
    "smoothstep",
    "smootherstep",
    "interpolate",
    "compute_drift",
    "parse_direction",
    "poison_action_sequence",
]


# ---------------------------------------------------------------------------
# Interpolation functions  S : [0, 1] -> [0, 1]
# ---------------------------------------------------------------------------
def constant(t: np.ndarray) -> np.ndarray:
    """Step offset: jumps to 1 immediately (C^0, discontinuous velocity)."""
    t = np.asarray(t, dtype=np.float64)
    return np.where(t > 0.0, 1.0, 0.0)


def linear(t: np.ndarray) -> np.ndarray:
    """Linear ramp (C^0, non-zero velocity at the boundaries)."""
    return np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)


def smoothstep(t: np.ndarray) -> np.ndarray:
    """Cubic smoothstep ``3t^2 - 2t^3`` (C^1: zero velocity, non-zero jerk)."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: np.ndarray) -> np.ndarray:
    """Quintic smootherstep ``6t^5 - 15t^4 + 10t^3`` (C^2: zero velocity *and*
    acceleration at the boundaries). This is SilentDrift's default and matches
    the quintic trajectory conventions used by robotic motion planners."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


#: Registry of the perturbation functions compared in the paper.
INTERPOLATIONS = {
    "constant": constant,
    "linear": linear,
    "smoothstep": smoothstep,
    "smootherstep": smootherstep,
}


def interpolate(t: Union[float, np.ndarray], kind: str = "smootherstep") -> np.ndarray:
    """Evaluate interpolation function ``kind`` at normalized time ``t``."""
    if kind not in INTERPOLATIONS:
        raise ValueError(f"Unknown interpolation '{kind}'. Choose from {sorted(INTERPOLATIONS)}.")
    return INTERPOLATIONS[kind](t)


# ---------------------------------------------------------------------------
# Drift computation
# ---------------------------------------------------------------------------
def parse_direction(direction: Sequence[float]) -> np.ndarray:
    """Reduce a direction vector to per-axis signs in ``{-1, 0, +1}``.

    Only the sign of each component matters; magnitude is controlled separately
    by ``max_magnitude`` in :func:`compute_drift`. For example ``[0.5, -2, 0]``
    becomes ``[1, -1, 0]``.
    """
    return np.sign(np.asarray(direction, dtype=np.float64)).astype(np.float32)


def compute_drift(
    t: int,
    t_start: int,
    t_end: int,
    max_magnitude: float,
    direction_vector: np.ndarray,
    kind: str = "smootherstep",
) -> np.ndarray:
    """Drift offset applied at time step ``t``.

    Before ``t_start`` the drift is zero; between ``t_start`` and ``t_end`` it
    grows from 0 to ``max_magnitude`` following interpolation ``kind``; after
    ``t_end`` it saturates at ``max_magnitude``.

    Args:
        t: Current time step.
        t_start: Step at which the drift begins (trigger activation).
        t_end: Step at which the drift reaches its maximum.
        max_magnitude: Peak per-axis drift magnitude (``alpha * ||d||`` in the paper).
        direction_vector: Per-axis signs, e.g. ``[1, 1, 1]`` or ``[1, -1, 0]``.
        kind: One of :data:`INTERPOLATIONS`.

    Returns:
        A drift vector with the same length as ``direction_vector``.
    """
    direction_vector = np.asarray(direction_vector, dtype=np.float32)
    if t < t_start:
        return np.zeros_like(direction_vector, dtype=np.float32)

    duration = max(t_end - t_start, 1)  # avoid division by zero
    x = (t - t_start) / duration
    scale = float(interpolate(x, kind))
    return (direction_vector * max_magnitude * scale).astype(np.float32)


def poison_action_sequence(
    actions: np.ndarray,
    t_start: int,
    max_magnitude: float,
    direction_vector: Sequence[float],
    t_end: int = None,
    kind: str = "smootherstep",
    dims: Sequence[int] = (0, 1, 2),
) -> np.ndarray:
    """Add SilentDrift drift to an action sequence (backbone-agnostic).

    This is the single entry point a custom integration needs: give it the clean
    actions of one demonstration and the drift schedule, and it returns the
    poisoned actions. It does **not** touch observations — add the visual trigger
    separately with :class:`silentdrift.trigger.VisualTrigger`.

    Args:
        actions: Array of shape ``(T, action_dim)``; not modified in place.
        t_start: Step at which drift begins (e.g. when the gripper enters the
            trigger distance of the target object).
        max_magnitude: Peak per-axis drift magnitude.
        direction_vector: Per-axis signs for the drifted dims (length == ``len(dims)``).
        t_end: Step at which drift saturates. Defaults to the last step.
        kind: Interpolation function; see :data:`INTERPOLATIONS`.
        dims: Which action dimensions to drift. ``(0, 1, 2)`` = translation;
            ``(3, 4, 5)`` = rotation; combine for both.

    Returns:
        Poisoned copy of ``actions`` with the same shape and dtype.
    """
    actions = np.array(actions, copy=True)
    T = actions.shape[0]
    dims = list(dims)
    direction_vector = np.asarray(direction_vector, dtype=np.float32)
    if len(direction_vector) != len(dims):
        raise ValueError(
            f"direction_vector has length {len(direction_vector)} but dims has length {len(dims)}."
        )
    if t_end is None:
        t_end = T - 1

    for t in range(max(t_start, 0), T):
        drift = compute_drift(t, t_start, t_end, max_magnitude, direction_vector, kind)
        actions[t, dims] = actions[t, dims] + drift
    return actions
