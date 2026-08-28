"""End-to-end supervisor test against the in-process LoopbackDriver."""

import numpy as np

from kinova_teleop.config import TeleopConfig
from kinova_teleop.driver_client import DriverInterface, LoopbackDriver
from kinova_teleop.pose_source import MockPoseSource, ScriptFrame, Buttons
from kinova_teleop.protocol import Feedback, TargetFlags
from kinova_teleop.teleop_loop import TeleopLoop
from kinova_teleop.transforms import quat_wxyz_to_rot, rot_to_quat_wxyz
from scipy.spatial.transform import Rotation


class DroopDriver(DriverInterface):
    """Impedance arm with a constant gravity sag.

    Unlike LoopbackDriver it does NOT hard-hold on FREEZE: it always settles its
    EE toward the *commanded* pose, minus a fixed sag (the compliant spring sits
    below its setpoint under gravity) — like the real C++ driver. Records every
    commanded target so we can assert the supervisor persists a fixed hold pose.
    """

    def __init__(self, home_pos, sag=0.01, alpha=0.5):
        self._pos = np.asarray(home_pos, float).copy()
        self._rot = Rotation.identity()
        self.sag = np.array([0.0, 0.0, sag])
        self.alpha = alpha
        self.sent = []
        self._frame = 0

    def send_target(self, pos, quat_wxyz, gripper=0.0, flags=TargetFlags.NONE):
        pos = np.asarray(pos, float)
        self.sent.append((pos.copy(), flags))
        self._pos = self._pos + self.alpha * ((pos - self.sag) - self._pos)
        self._rot = quat_wxyz_to_rot(quat_wxyz)
        self._frame += 1

    def send_gains(self, gains):
        pass

    def send_control(self, cmd, timeout=0.5):
        return True

    def read_feedback(self):
        return Feedback(q=[0.0] * 7, qd=[0.0] * 7, tau=[0.0] * 7,
                        ee_pos=list(self._pos),
                        ee_quat_wxyz=list(rot_to_quat_wxyz(self._rot)),
                        gripper_state=0.0, fault=False, frame_id=self._frame)


def test_frozen_target_is_persisted_not_resampled_from_feedback():
    # A driver that sags below its setpoint: if the supervisor re-sends the
    # measured (drooping) pose each tick, the target chases the droop and the arm
    # runs away. The freeze target must instead be a fixed, persisted pose.
    cfg = TeleopConfig(rate_hz=1000.0)
    frames = [ScriptFrame(pos=np.zeros(3), rot=Rotation.identity(),
                          grip=False, trigger=0.0) for _ in range(60)]
    drv = DroopDriver(home_pos=cfg.home_pos)
    loop = TeleopLoop(MockPoseSource(script=frames), drv, cfg)
    loop.run(max_ticks=60)

    freeze = [p for (p, f) in drv.sent if f & TargetFlags.FREEZE]
    assert len(freeze) > 5
    # Every frozen target identical => last command persisted (no drift).
    assert all(np.allclose(p, freeze[0], atol=1e-9) for p in freeze)
    # And the arm settles instead of running away downward.
    assert drv.read_feedback().ee_pos[2] > cfg.home_pos[2] - 0.05


def make_loop(cfg=None, script=None):
    cfg = cfg or TeleopConfig(rate_hz=1000.0)  # run fast in tests
    src = MockPoseSource(script=script) if script else MockPoseSource()
    drv = LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    return TeleopLoop(src, drv, cfg), drv


def test_scripted_run_moves_then_freezes():
    loop, drv = make_loop()
    home = np.array(drv.read_feedback().ee_pos)
    stats = loop.run()
    fb = drv.read_feedback()
    # The scripted engage->move should have driven the EE away from home...
    assert np.linalg.norm(np.array(fb.ee_pos) - home) > 0.05
    # ...and the gripper should be closed by the end (trigger=1 in script tail).
    assert fb.gripper_state > 0.5
    assert stats.ticks > 0


def test_disengage_freezes_in_place():
    # Script: engage, move, disengage, then keep moving the controller.
    dt = 1 / 60
    frames = []
    for i in range(20):
        frames.append(ScriptFrame(pos=np.array([0.002 * i, 0, 0]),
                                   rot=Rotation.identity(), grip=True, trigger=0))
    pos_at_release = np.array([0.002 * 19, 0, 0])
    for i in range(20):  # disengaged, controller flies away
        frames.append(ScriptFrame(pos=pos_at_release + [0.05 * i, 0, 0],
                                   rot=Rotation.identity(), grip=False, trigger=0))
    loop, drv = make_loop(script=frames)
    loop.run()
    # After release the EE should have settled and stopped tracking.
    frozen = np.array(drv.read_feedback().ee_pos)
    for _ in range(10):
        loop.tick()
    assert np.allclose(frozen, drv.read_feedback().ee_pos, atol=1e-6)


def test_fault_halts_motion_until_cleared():
    loop, drv = make_loop()
    # Run a bit, then inject a fault.
    for _ in range(40):
        loop.tick()
    drv.inject_fault()
    loop.tick()
    assert loop._fault_latched
    held = np.array(drv.read_feedback().ee_pos)
    # Subsequent ticks must not drive new motion while faulted.
    for _ in range(20):
        loop.tick()
    assert np.allclose(held, drv.read_feedback().ee_pos, atol=1e-6)
    # Clearing faults un-latches.
    assert loop.clear_faults()
    assert not loop._fault_latched
