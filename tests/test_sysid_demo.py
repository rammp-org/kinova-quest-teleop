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


class _SpeakFirstDriver:
    """Mimics teleop_socket_server: FEEDBACK only goes to a client that has
    already sent it a packet. A listen-only client hears nothing forever."""

    def __init__(self):
        self.heard_from_us = False
        self.controls = []
        self.targets = []
        self.closed = False

    def _fb(self):
        from kinova_teleop.protocol import Feedback
        return Feedback(q=[0.0] * 7, qd=[0.0] * 7, tau=[0.0] * 7,
                        ee_pos=[0.45, 0.0, 0.35], ee_quat_wxyz=[0.0, 1.0, 0.0, 0.0])

    def send_control(self, cmd, timeout=0.5):
        self.heard_from_us = True
        self.controls.append(cmd)
        return True

    def send_target(self, pos, quat_wxyz, gripper=0.0, flags=0):
        self.heard_from_us = True
        self.targets.append(np.asarray(pos, float))

    def read_feedback(self):
        return self._fb() if self.heard_from_us else None

    def close(self):
        self.closed = True


def test_registers_with_the_driver_before_waiting_for_feedback(monkeypatch):
    # Regression: the script used to poll read_feedback() without ever sending,
    # so against the real server it hung and reported "can't connect".
    from kinova_teleop import sysid_demo
    drv = _SpeakFirstDriver()
    monkeypatch.setattr(sysid_demo, "DriverClient", lambda host, port: drv)
    rc = sysid_demo.main(["--host", "x", "--period", "0.2", "--cycles", "1",
                          "--ramp", "0.05", "--rate", "200"])
    assert rc == 0
    from kinova_teleop.protocol import ControlCmd
    assert drv.controls[0] == ControlCmd.FREEZE   # spoke first, before listening
    assert drv.targets                            # and then actually drove
    assert drv.closed


def test_exits_cleanly_when_driver_never_answers(monkeypatch):
    from kinova_teleop import sysid_demo

    class _Silent(_SpeakFirstDriver):
        def send_control(self, cmd, timeout=0.5):
            return False                          # never acks

    drv = _Silent()
    monkeypatch.setattr(sysid_demo, "DriverClient", lambda host, port: drv)
    with pytest.raises(SystemExit) as e:
        sysid_demo.main(["--host", "x"])
    assert "mutually exclusive" in str(e.value)   # names the likely real cause
    assert drv.closed
