"""End-to-end supervisor test against the in-process LoopbackDriver."""

import numpy as np

from kinova_teleop.config import TeleopConfig
from kinova_teleop.driver_client import LoopbackDriver
from kinova_teleop.pose_source import MockPoseSource, ScriptFrame, Buttons
from kinova_teleop.teleop_loop import TeleopLoop
from scipy.spatial.transform import Rotation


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
