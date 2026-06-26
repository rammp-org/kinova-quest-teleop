"""Wire protocol shared between the Python supervisor and the C++ driver server.

This module is the single source of truth for the UDP packet layout. The C++
side mirrors it in ``include/kinova_lowlevel/teleop_protocol.h`` using
``#pragma pack(1)`` structs. Any layout change MUST bump ``VERSION`` and update
both sides; ``tests/test_protocol.py`` guards the Python half against drift.

Conventions
-----------
- All packets are little-endian, fixed-size, no implicit padding (``<`` format).
- Every packet starts with a 20-byte ``Header``.
- Quaternions are serialized **w, x, y, z** (Eigen ``Quaterniond(w, x, y, z)``).
- Positions are meters, in the robot **base frame**.
- Latest-wins semantics: the driver acts on the most recent POSE_TARGET; CONTROL
  messages carry a monotonically increasing ``control_seq`` that the driver
  echoes back in FEEDBACK ``last_control_seq`` so the supervisor can resend until
  acknowledged (reliability over UDP without a second socket).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import Sequence

MAGIC = 0x4B544C50  # "KTLP"
VERSION = 1

NUM_JOINTS = 7


class MsgType(IntEnum):
    POSE_TARGET = 1
    SET_GAINS = 2
    CONTROL = 3
    FEEDBACK = 4


class ControlCmd(IntEnum):
    CLEAR_FAULTS = 1
    REHOME = 2
    FREEZE = 3
    SHUTDOWN = 4


class TargetFlags(IntFlag):
    NONE = 0
    ENGAGED = 1 << 0  # operator clutch is held; targets are live
    FREEZE = 1 << 1  # hold current pose regardless of target (deadman)


# --- Header -----------------------------------------------------------------
# magic u32 | version u16 | msg_type u16 | seq u32 | timestamp_ns u64
_HEADER_FMT = "<IHHIQ"
HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 20


@dataclass(frozen=True)
class Header:
    msg_type: MsgType
    seq: int = 0
    timestamp_ns: int = 0
    magic: int = MAGIC
    version: int = VERSION

    def pack(self) -> bytes:
        return struct.pack(
            _HEADER_FMT, self.magic, self.version, int(self.msg_type),
            self.seq & 0xFFFFFFFF, self.timestamp_ns & 0xFFFFFFFFFFFFFFFF,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "Header":
        magic, version, msg_type, seq, ts = struct.unpack(
            _HEADER_FMT, data[:HEADER_SIZE]
        )
        if magic != MAGIC:
            raise ValueError(f"bad magic 0x{magic:08x} (expected 0x{MAGIC:08x})")
        if version != VERSION:
            raise ValueError(f"protocol version {version} != {VERSION}")
        return cls(msg_type=MsgType(msg_type), seq=seq, timestamp_ns=ts,
                   magic=magic, version=version)


# --- POSE_TARGET ------------------------------------------------------------
# pos[3] f64 | quat_wxyz[4] f64 | gripper f32 | flags u32
_POSE_FMT = "<3d4dfI"
POSE_BODY_SIZE = struct.calcsize(_POSE_FMT)  # 64


@dataclass
class PoseTarget:
    pos: Sequence[float]  # (x, y, z) meters, base frame
    quat_wxyz: Sequence[float]  # (w, x, y, z)
    gripper: float = 0.0  # 0=open .. 1=closed
    flags: TargetFlags = TargetFlags.NONE

    def pack(self, seq: int = 0, timestamp_ns: int = 0) -> bytes:
        body = struct.pack(
            _POSE_FMT, *self.pos, *self.quat_wxyz, float(self.gripper),
            int(self.flags),
        )
        return Header(MsgType.POSE_TARGET, seq, timestamp_ns).pack() + body

    @classmethod
    def unpack_body(cls, body: bytes) -> "PoseTarget":
        v = struct.unpack(_POSE_FMT, body[:POSE_BODY_SIZE])
        return cls(pos=v[0:3], quat_wxyz=v[3:7], gripper=v[7],
                   flags=TargetFlags(v[8]))


# --- SET_GAINS --------------------------------------------------------------
# Kx[6] f64 | Dx[6] f64 | nullspace_kp f64 | nullspace_kd f64 |
# pinv_damping f64 | torque_limit f64 | gain_ramp_s f64 | nullspace_on u8
# Vector6 layout is [x y z | rx ry rz].
_GAINS_FMT = "<6d6d5dB"
GAINS_BODY_SIZE = struct.calcsize(_GAINS_FMT)  # 137


@dataclass
class Gains:
    Kx: Sequence[float] = field(default_factory=lambda: [300, 300, 300, 30, 30, 30])
    Dx: Sequence[float] = field(default_factory=lambda: [35, 35, 35, 5, 5, 5])
    nullspace_kp: float = 0.0
    nullspace_kd: float = 0.0
    pinv_damping: float = 0.01
    torque_limit: float = 39.0
    gain_ramp_s: float = 0.5
    nullspace_on: bool = False

    def pack(self, seq: int = 0, timestamp_ns: int = 0) -> bytes:
        body = struct.pack(
            _GAINS_FMT, *self.Kx, *self.Dx, self.nullspace_kp, self.nullspace_kd,
            self.pinv_damping, self.torque_limit, self.gain_ramp_s,
            1 if self.nullspace_on else 0,
        )
        return Header(MsgType.SET_GAINS, seq, timestamp_ns).pack() + body

    @classmethod
    def unpack_body(cls, body: bytes) -> "Gains":
        v = struct.unpack(_GAINS_FMT, body[:GAINS_BODY_SIZE])
        return cls(Kx=list(v[0:6]), Dx=list(v[6:12]), nullspace_kp=v[12],
                   nullspace_kd=v[13], pinv_damping=v[14], torque_limit=v[15],
                   gain_ramp_s=v[16], nullspace_on=bool(v[17]))


# --- CONTROL ----------------------------------------------------------------
# command u32 | control_seq u32
_CONTROL_FMT = "<II"
CONTROL_BODY_SIZE = struct.calcsize(_CONTROL_FMT)  # 8


@dataclass
class Control:
    command: ControlCmd
    control_seq: int = 0

    def pack(self, seq: int = 0, timestamp_ns: int = 0) -> bytes:
        body = struct.pack(_CONTROL_FMT, int(self.command),
                           self.control_seq & 0xFFFFFFFF)
        return Header(MsgType.CONTROL, seq, timestamp_ns).pack() + body

    @classmethod
    def unpack_body(cls, body: bytes) -> "Control":
        cmd, cseq = struct.unpack(_CONTROL_FMT, body[:CONTROL_BODY_SIZE])
        return cls(command=ControlCmd(cmd), control_seq=cseq)


# --- FEEDBACK ---------------------------------------------------------------
# q[7] | qd[7] | tau[7] | ee_pos[3] | ee_quat_wxyz[4]  (all f64) |
# gripper_state f32 | fault u8 | frame_id u64 | last_control_seq u32
_FEEDBACK_FMT = "<7d7d7d3d4dfBQI"
FEEDBACK_BODY_SIZE = struct.calcsize(_FEEDBACK_FMT)  # 241


@dataclass
class Feedback:
    q: Sequence[float]
    qd: Sequence[float]
    tau: Sequence[float]
    ee_pos: Sequence[float]
    ee_quat_wxyz: Sequence[float]
    gripper_state: float = 0.0
    fault: bool = False
    frame_id: int = 0
    last_control_seq: int = 0

    def pack(self, seq: int = 0, timestamp_ns: int = 0) -> bytes:
        body = struct.pack(
            _FEEDBACK_FMT, *self.q, *self.qd, *self.tau, *self.ee_pos,
            *self.ee_quat_wxyz, float(self.gripper_state),
            1 if self.fault else 0, self.frame_id & 0xFFFFFFFFFFFFFFFF,
            self.last_control_seq & 0xFFFFFFFF,
        )
        return Header(MsgType.FEEDBACK, seq, timestamp_ns).pack() + body

    @classmethod
    def unpack_body(cls, body: bytes) -> "Feedback":
        v = struct.unpack(_FEEDBACK_FMT, body[:FEEDBACK_BODY_SIZE])
        return cls(q=list(v[0:7]), qd=list(v[7:14]), tau=list(v[14:21]),
                   ee_pos=list(v[21:24]), ee_quat_wxyz=list(v[24:28]),
                   gripper_state=v[28], fault=bool(v[29]), frame_id=v[30],
                   last_control_seq=v[31])


_BODY_DECODERS = {
    MsgType.POSE_TARGET: PoseTarget.unpack_body,
    MsgType.SET_GAINS: Gains.unpack_body,
    MsgType.CONTROL: Control.unpack_body,
    MsgType.FEEDBACK: Feedback.unpack_body,
}

# Expected total packet size per message type (header + body).
PACKET_SIZE = {
    MsgType.POSE_TARGET: HEADER_SIZE + POSE_BODY_SIZE,
    MsgType.SET_GAINS: HEADER_SIZE + GAINS_BODY_SIZE,
    MsgType.CONTROL: HEADER_SIZE + CONTROL_BODY_SIZE,
    MsgType.FEEDBACK: HEADER_SIZE + FEEDBACK_BODY_SIZE,
}


def unpack(data: bytes) -> tuple[Header, object]:
    """Decode a full packet into ``(Header, body_dataclass)``."""
    header = Header.unpack(data)
    decoder = _BODY_DECODERS[header.msg_type]
    return header, decoder(data[HEADER_SIZE:])
