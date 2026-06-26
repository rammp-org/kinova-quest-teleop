"""Round-trip and layout-stability tests for the wire protocol.

These guard the Python codec against accidental drift. The byte sizes asserted
here are the contract the C++ ``teleop_protocol.h`` packed structs must match.
"""

import struct

import pytest

from kinova_teleop import protocol as p


def test_header_size_and_roundtrip():
    assert p.HEADER_SIZE == 20
    h = p.Header(p.MsgType.POSE_TARGET, seq=42, timestamp_ns=123456789)
    out = p.Header.unpack(h.pack())
    assert out.msg_type == p.MsgType.POSE_TARGET
    assert out.seq == 42
    assert out.timestamp_ns == 123456789


def test_fixed_packet_sizes():
    # If any of these change, VERSION must bump and the C++ side must follow.
    assert p.PACKET_SIZE[p.MsgType.POSE_TARGET] == 84
    assert p.PACKET_SIZE[p.MsgType.SET_GAINS] == 157
    assert p.PACKET_SIZE[p.MsgType.CONTROL] == 28
    assert p.PACKET_SIZE[p.MsgType.FEEDBACK] == 261


def test_bad_magic_rejected():
    bad = struct.pack(p._HEADER_FMT, 0xDEADBEEF, p.VERSION,
                      int(p.MsgType.CONTROL), 0, 0)
    with pytest.raises(ValueError, match="bad magic"):
        p.Header.unpack(bad)


def test_version_mismatch_rejected():
    bad = struct.pack(p._HEADER_FMT, p.MAGIC, p.VERSION + 1,
                      int(p.MsgType.CONTROL), 0, 0)
    with pytest.raises(ValueError, match="version"):
        p.Header.unpack(bad)


def test_pose_target_roundtrip():
    msg = p.PoseTarget(pos=[0.1, -0.2, 0.45], quat_wxyz=[0.707, 0.0, 0.707, 0.0],
                       gripper=0.8, flags=p.TargetFlags.ENGAGED)
    header, out = p.unpack(msg.pack(seq=7))
    assert header.msg_type == p.MsgType.POSE_TARGET
    assert header.seq == 7
    assert out.pos == pytest.approx([0.1, -0.2, 0.45])
    assert out.quat_wxyz == pytest.approx([0.707, 0.0, 0.707, 0.0])
    assert out.gripper == pytest.approx(0.8, abs=1e-6)
    assert out.flags == p.TargetFlags.ENGAGED


def test_target_flags_combination():
    msg = p.PoseTarget(pos=[0, 0, 0], quat_wxyz=[1, 0, 0, 0],
                       flags=p.TargetFlags.ENGAGED | p.TargetFlags.FREEZE)
    _, out = p.unpack(msg.pack())
    assert out.flags & p.TargetFlags.ENGAGED
    assert out.flags & p.TargetFlags.FREEZE


def test_gains_roundtrip_defaults():
    msg = p.Gains()
    header, out = p.unpack(msg.pack())
    assert header.msg_type == p.MsgType.SET_GAINS
    assert list(out.Kx) == pytest.approx([300, 300, 300, 30, 30, 30])
    assert list(out.Dx) == pytest.approx([35, 35, 35, 5, 5, 5])
    assert out.torque_limit == pytest.approx(39.0)
    assert out.gain_ramp_s == pytest.approx(0.5)
    assert out.nullspace_on is False


def test_gains_roundtrip_custom():
    msg = p.Gains(Kx=[1, 2, 3, 4, 5, 6], Dx=[7, 8, 9, 10, 11, 12],
                  nullspace_kp=2.5, nullspace_kd=0.3, pinv_damping=0.02,
                  torque_limit=20.0, gain_ramp_s=1.0, nullspace_on=True)
    _, out = p.unpack(msg.pack())
    assert list(out.Kx) == pytest.approx([1, 2, 3, 4, 5, 6])
    assert out.nullspace_on is True


def test_control_roundtrip():
    msg = p.Control(command=p.ControlCmd.CLEAR_FAULTS, control_seq=99)
    header, out = p.unpack(msg.pack(seq=3))
    assert header.msg_type == p.MsgType.CONTROL
    assert out.command == p.ControlCmd.CLEAR_FAULTS
    assert out.control_seq == 99


def test_feedback_roundtrip():
    msg = p.Feedback(
        q=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        qd=[1, 1, 1, 1, 1, 1, 1],
        tau=[-2, -1, 0, 1, 2, 3, 4],
        ee_pos=[0.5, 0.0, 0.3],
        ee_quat_wxyz=[1, 0, 0, 0],
        gripper_state=0.42,
        fault=True,
        frame_id=987654321,
        last_control_seq=99,
    )
    header, out = p.unpack(msg.pack())
    assert header.msg_type == p.MsgType.FEEDBACK
    assert list(out.q) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert list(out.ee_pos) == pytest.approx([0.5, 0.0, 0.3])
    assert out.gripper_state == pytest.approx(0.42, abs=1e-6)
    assert out.fault is True
    assert out.frame_id == 987654321
    assert out.last_control_seq == 99
