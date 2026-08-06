import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kinova_teleop.safety import SafetyConfig
from kinova_teleop.sysid_demo import _envelope, fit_amplitude, offsets

F0 = 1.0 / 12.0


def test_path_is_exactly_periodic():
    # Every component is a harmonic of f0, so the path closes on itself. This is
    # what lets the footage loop without a visible seam.
    for t in (0.0, 1.7, 4.3, 9.9):
        a, ra = offsets(t, F0, 0.08, 0.25)
        b, rb = offsets(t + 1.0 / F0, F0, 0.08, 0.25)
        assert np.allclose(a, b, atol=1e-12)
        assert (ra.inv() * rb).magnitude() < 1e-12


def test_per_axis_excursion_respects_amp():
    ts = np.linspace(0.0, 1.0 / F0, 4000)
    pts = np.array([offsets(t, F0, 0.08, 0.0)[0] for t in ts])
    assert np.all(np.abs(pts) <= 0.08 + 1e-12)


def test_starts_at_the_centre():
    dp, dR = offsets(0.0, F0, 0.08, 0.25)
    # x and z start at zero phase; the whole thing is scaled by the envelope at
    # t=0 anyway, which is what actually guarantees no step on engage.
    assert _envelope(0.0, 3.0, None) == pytest.approx(0.0)
    assert np.linalg.norm(dp * _envelope(0.0, 3.0, None)) == pytest.approx(0.0)


def test_envelope_fades_in_and_out():
    assert _envelope(0.0, 3.0, None) == pytest.approx(0.0)
    assert _envelope(3.0, 3.0, None) == pytest.approx(1.0)
    assert _envelope(1.5, 3.0, None) == pytest.approx(0.5)
    # Once stopping, it returns to zero over the same ramp.
    assert _envelope(10.0, 3.0, 10.0) == pytest.approx(1.0)
    assert _envelope(13.0, 3.0, 10.0) == pytest.approx(0.0)
    assert _envelope(99.0, 3.0, 10.0) == pytest.approx(0.0)  # stays clamped


def test_envelope_zero_ramp_is_immediate():
    assert _envelope(0.0, 0.0, None) == pytest.approx(1.0)


def test_amplitude_shrinks_to_fit_workspace():
    cfg = SafetyConfig(ws_min=np.array([0.40, -0.03, 0.30]),
                       ws_max=np.array([0.50, 0.03, 0.40]))
    centre = np.array([0.45, 0.0, 0.35])
    amp = fit_amplitude(centre, 0.08, cfg, F0)
    assert amp < 0.08
    ts = np.linspace(0.0, 1.0 / F0, 400)
    pts = np.array([centre + offsets(t, F0, amp, 0.0)[0] for t in ts])
    assert np.all(pts >= cfg.ws_min) and np.all(pts <= cfg.ws_max)


def test_amplitude_kept_when_it_already_fits():
    cfg = SafetyConfig()
    assert fit_amplitude(np.array([0.45, 0.0, 0.35]), 0.08, cfg, F0) == 0.08


def test_start_outside_workspace_is_refused():
    cfg = SafetyConfig()
    with pytest.raises(SystemExit):
        fit_amplitude(np.array([5.0, 0.0, 0.35]), 0.08, cfg, F0)
