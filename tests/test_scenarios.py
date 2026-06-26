"""Self-checking system tests: each mock-Quest scenario asserts its behavior
end-to-end through the supervisor against the LoopbackDriver.

These are the offline (Stage 1) acceptance checks of the test protocol; the same
scenarios run against the real socket server on the Jetson for Stage 2/3.
"""

import numpy as np
import pytest

from kinova_teleop import scenarios
from kinova_teleop.config import TeleopConfig
from kinova_teleop.driver_client import LoopbackDriver, DEFAULT_HOME_POS
from kinova_teleop.pose_source import MockPoseSource
from kinova_teleop.teleop_loop import TeleopLoop


def run_scenario(name, cfg=None):
    cfg = cfg or TeleopConfig(rate_hz=2000.0)  # run fast in tests
    src = MockPoseSource(script=scenarios.get(name))
    drv = LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    loop = TeleopLoop(src, drv, cfg)
    stats = loop.run()
    return stats, drv


def test_all_scenarios_build_nonempty():
    for name in scenarios.SCENARIOS:
        frames = scenarios.get(name)
        assert len(frames) > 0, name


def test_demo_moves_and_cycles_gripper():
    stats, drv = run_scenario("demo")
    fb = drv.read_feedback()
    assert stats.faults_seen == 0
    # Gripper was closed then opened; ends open-ish.
    assert fb.gripper_state < 0.5
    assert stats.ticks > 0


def test_axis_translations_hit_each_axis():
    # With R_align identity, EE should move along x, y, z at various points.
    cfg = TeleopConfig(rate_hz=2000.0)
    src = MockPoseSource(script=scenarios.get("axis_translations"))
    drv = LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    loop = TeleopLoop(src, drv, cfg)
    seen = np.zeros(3, dtype=bool)
    home = np.array(cfg.home_pos)

    def hook(lp):
        d = np.abs(np.array(drv.read_feedback().ee_pos) - home)
        seen[d > 0.03] = True

    loop.run(tick_hook=hook)
    assert seen.all(), f"did not see motion on all axes: {seen}"


def test_axis_rotations_keep_position():
    cfg = TeleopConfig(rate_hz=2000.0)
    src = MockPoseSource(script=scenarios.get("axis_rotations"))
    drv = LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    loop = TeleopLoop(src, drv, cfg)
    max_pos_drift = {"v": 0.0}

    def hook(lp):
        d = np.linalg.norm(np.array(drv.read_feedback().ee_pos) - cfg.home_pos)
        max_pos_drift["v"] = max(max_pos_drift["v"], d)

    loop.run(tick_hook=hook)
    # Rotations must not drift the EE position (decoupled mapping).
    assert max_pos_drift["v"] < 1e-6


def test_gripper_cycle_closes_and_opens():
    cfg = TeleopConfig(rate_hz=2000.0)
    src = MockPoseSource(script=scenarios.get("gripper_cycle"))
    drv = LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    loop = TeleopLoop(src, drv, cfg)
    grips = []
    loop.run(tick_hook=lambda lp: grips.append(drv.read_feedback().gripper_state))
    assert max(grips) > 0.9   # closed at some point
    assert min(grips) < 0.1   # open at some point


def test_jump_glitch_is_rejected():
    stats, drv = run_scenario("jump_glitch")
    assert stats.rejected > 0


def test_workspace_escape_is_clamped():
    stats, drv = run_scenario("workspace_escape")
    cfg = TeleopConfig()
    assert stats.ws_clamped > 0
    # Final commanded target stayed within the configured box.
    tp = stats.last_target_pos
    assert np.all(tp <= np.array(cfg.ws_max) + 1e-9)
    assert np.all(tp >= np.array(cfg.ws_min) - 1e-9)


def test_velocity_spike_is_clamped():
    stats, drv = run_scenario("velocity_spike")
    assert stats.vel_clamped > 0


def test_clutch_freeze_holds_then_reengages():
    cfg = TeleopConfig(rate_hz=2000.0)
    src = MockPoseSource(script=scenarios.get("clutch_freeze"))
    drv = LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    loop = TeleopLoop(src, drv, cfg)
    # Record (tick, ee_pos) on every released tick. The EE is frozen *within* a
    # contiguous released window; across separate windows it is correctly frozen
    # at different places, so only compare adjacent ticks (tick diff == 1).
    released = []

    def hook(lp):
        if not lp.stats.engaged:
            released.append((lp.stats.ticks, np.array(drv.read_feedback().ee_pos)))

    loop.run(tick_hook=hook)
    assert len(released) > 0
    max_intra_window_move = 0.0
    for (t0, p0), (t1, p1) in zip(released, released[1:]):
        if t1 - t0 == 1:  # adjacent ticks = same released window
            max_intra_window_move = max(max_intra_window_move,
                                        float(np.linalg.norm(p1 - p0)))
    assert max_intra_window_move < 1e-6, max_intra_window_move
