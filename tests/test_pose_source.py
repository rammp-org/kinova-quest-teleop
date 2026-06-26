import numpy as np

from kinova_teleop.pose_source import MockPoseSource, Buttons, default_script


def test_mock_is_deterministic():
    a = [s.read() for _ in range(50) for s in [MockPoseSource()]]  # fresh each time
    b = MockPoseSource()
    c = MockPoseSource()
    for _ in range(50):
        pb, bb = b.read()
        pc, bc = c.read()
        assert np.allclose(pb, pc)
        assert bb == bc


def test_mock_engage_window():
    dt = 1.0 / 60.0
    src = MockPoseSource(dt=dt)
    grips = []
    for _ in range(len(src.script)):
        _, btn = src.read()
        grips.append(btn.grip)
    # Grip should be released, then engaged in the middle, then released.
    assert grips[0] is False
    assert grips[-1] is False
    assert any(grips), "grip never engaged"
    # First engaged frame is around t=0.5s -> index 30.
    first = grips.index(True)
    assert 28 <= first <= 32


def test_mock_motion_only_during_engage():
    src = MockPoseSource()
    frames = src.script
    # Position is zero before engage, nonzero by the end of the engaged window.
    assert np.allclose(frames[0].pos, 0)
    engaged = [f for f in frames if f.grip]
    assert np.linalg.norm(engaged[-1].pos) > 0.1


def test_mock_trigger_closes_gripper():
    src = MockPoseSource()
    triggers = [f.trigger for f in src.script]
    assert triggers[0] == 0.0
    assert triggers[-1] == 1.0


def test_mock_repeats_last_frame_when_done():
    src = MockPoseSource()
    for _ in range(len(src.script)):
        src.read()
    assert src.done
    p1, _ = src.read()
    p2, _ = src.read()
    assert np.allclose(p1, p2)  # holds final frame, no crash
