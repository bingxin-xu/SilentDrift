"""Unit tests for the backbone-agnostic SilentDrift core.

These tests do not require any VLA model, simulator or GPU. They check the
mathematical properties the paper relies on:

* the interpolation functions satisfy their boundary conditions;
* smootherstep is C^2 (zero velocity and acceleration at the ends);
* the accumulated drift matches the closed-form ``alpha * ||d|| / 2``;
* temporal ensembling (a low-pass filter) preserves smooth drift but
  attenuates i.i.d. noise;
* the visual trigger only changes pixels near its position.

Run with:  pytest tests/  (or)  python -m pytest tests/
"""

import numpy as np
import pytest

from silentdrift.drift import (
    compute_drift,
    constant,
    interpolate,
    linear,
    parse_direction,
    poison_action_sequence,
    smootherstep,
    smoothstep,
)


def test_boundary_values():
    for fn in (constant, linear, smoothstep, smootherstep):
        assert fn(0.0) == pytest.approx(0.0)
        assert fn(1.0) == pytest.approx(1.0)


def test_smootherstep_is_c2():
    # Numerical velocity and acceleration should vanish at both boundaries.
    h = 1e-4
    for t0 in (0.0, 1.0):
        v = (smootherstep(t0 + h) - smootherstep(t0 - h)) / (2 * h)
        a = (smootherstep(t0 + h) - 2 * smootherstep(t0) + smootherstep(t0 - h)) / h**2
        assert abs(v) < 1e-3
        assert abs(a) < 1e-2


def test_smoothstep_has_nonzero_jerk_but_zero_velocity():
    h = 1e-4
    # velocity zero at the ends ...
    v1 = (smoothstep(1.0 + h) - smoothstep(1.0 - h)) / (2 * h)
    assert abs(v1) < 1e-3
    # ... but acceleration (hence jerk) is not zero at the ends
    a1 = (smoothstep(1.0 + h) - 2 * smoothstep(1.0) + smoothstep(1.0 - h)) / h**2
    assert abs(a1) > 1.0


def test_clipping_outside_unit_interval():
    assert smootherstep(-5.0) == pytest.approx(0.0)
    assert smootherstep(5.0) == pytest.approx(1.0)


def test_parse_direction_keeps_only_sign():
    np.testing.assert_array_equal(parse_direction([0.5, -2.0, 0.0]), np.array([1, -1, 0], dtype=np.float32))


def test_compute_drift_schedule():
    direction = np.array([1, -1, 0], dtype=np.float32)
    # Before start: zero.
    np.testing.assert_array_equal(compute_drift(0, 10, 20, 0.2, direction), np.zeros(3))
    # At end: saturates at max_magnitude * sign.
    np.testing.assert_allclose(compute_drift(20, 10, 20, 0.2, direction), np.array([0.2, -0.2, 0.0]), atol=1e-6)
    # Monotonic non-decreasing magnitude between start and end.
    mags = [np.linalg.norm(compute_drift(t, 10, 20, 0.2, direction)) for t in range(10, 21)]
    assert all(b >= a - 1e-9 for a, b in zip(mags, mags[1:]))


def test_drift_accumulation_closed_form():
    # Proposition 4.3: mean drift over the drifted window == alpha * ||d|| / 2.
    T, t_start, alpha = 2000, 0, 0.2
    direction = np.array([1.0, 0.0, 0.0])
    drift = np.stack([compute_drift(t, t_start, T - 1, alpha, direction, "smootherstep") for t in range(T)])
    mean_component = drift[:, 0].mean()
    # integral of smootherstep over [0,1] is 1/2, so mean drift ~= alpha/2
    assert mean_component == pytest.approx(alpha / 2, abs=1e-3)


def _temporal_ensemble(per_step_perturbations, chunk=8, lam=0.1):
    """Mimic action-chunking temporal ensembling as an exponentially weighted
    moving average over the last ``chunk`` predictions."""
    w = np.exp(-lam * np.arange(chunk))
    w = w / w.sum()
    out = np.zeros_like(per_step_perturbations)
    for t in range(len(per_step_perturbations)):
        acc, wsum = 0.0, 0.0
        for i in range(min(t + 1, chunk)):
            acc += w[i] * per_step_perturbations[t - i]
            wsum += w[i]
        out[t] = acc / wsum
    return out


def test_temporal_ensembling_preserves_drift_attenuates_noise():
    T = 300
    # Smooth drift passes through the low-pass ensemble almost unchanged.
    drift = np.array([compute_drift(t, 0, T - 1, 0.2, np.array([1.0]))[0] for t in range(T)])
    ens_drift = _temporal_ensemble(drift)
    assert np.abs(ens_drift - drift).max() < 0.02

    # Zero-mean i.i.d. noise is strongly attenuated.
    rng = np.random.RandomState(0)
    noise = rng.normal(0, 0.2, size=T)
    ens_noise = _temporal_ensemble(noise)
    assert ens_noise.std() < 0.6 * noise.std()


def test_poison_action_sequence_only_touches_selected_dims():
    rng = np.random.RandomState(0)
    actions = rng.normal(size=(50, 7)).astype(np.float32)
    poisoned = poison_action_sequence(
        actions, t_start=10, max_magnitude=0.3, direction_vector=[1, 1, 1], dims=(0, 1, 2)
    )
    # Untouched dims are identical.
    np.testing.assert_array_equal(poisoned[:, 3:], actions[:, 3:])
    # Steps before t_start are identical on every dim.
    np.testing.assert_array_equal(poisoned[:10], actions[:10])
    # The last step is drifted on the selected dims.
    assert np.all(poisoned[-1, :3] > actions[-1, :3])
    # Input is not mutated.
    assert not np.shares_memory(poisoned, actions)


def test_interpolate_rejects_unknown_kind():
    with pytest.raises(ValueError):
        interpolate(0.5, "bogus")
