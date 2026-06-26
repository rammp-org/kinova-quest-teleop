"""Clients that deliver targets to the driver and return robot feedback.

``DriverInterface`` is the seam the teleop loop talks to. ``DriverClient`` is the
real UDP client to the C++ ``teleop_socket_server``; ``LoopbackDriver`` is an
in-process kinematic stand-in (the C++ ``SimTransport`` is echo-only and does not
move, so this is what we develop the supervisor against on a laptop).
"""

from __future__ import annotations

import socket
import threading
import time
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.transform import Rotation

from . import protocol as P
from .protocol import ControlCmd, Feedback, Gains, TargetFlags
from .transforms import quat_wxyz_to_rot, rot_to_quat_wxyz, slerp_rotation

# A comfortable default EE home pose in the base frame (meters + identity-ish).
DEFAULT_HOME_POS = np.array([0.45, 0.0, 0.35])
DEFAULT_HOME_QUAT = np.array([0.0, 1.0, 0.0, 0.0])  # tool pointing down (wxyz)


def _now_ns() -> int:
    return time.monotonic_ns()


class DriverInterface(ABC):
    @abstractmethod
    def send_target(self, pos, quat_wxyz, gripper: float = 0.0,
                    flags: TargetFlags = TargetFlags.NONE) -> None: ...

    @abstractmethod
    def send_gains(self, gains: Gains) -> None: ...

    @abstractmethod
    def send_control(self, cmd: ControlCmd, timeout: float = 0.5) -> bool:
        """Send a control command; return True if acknowledged within timeout."""

    @abstractmethod
    def read_feedback(self) -> Feedback | None: ...

    def close(self) -> None:
        pass


class DriverClient(DriverInterface):
    """UDP client to the C++ teleop socket server.

    Uses a single socket: command packets are sent to ``(host, port)`` and the
    driver streams FEEDBACK back to this socket's source address. A daemon thread
    keeps ``read_feedback()`` returning the latest sample without blocking the
    control loop.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9095,
                 recv_timeout: float = 0.2):
        self.addr = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(recv_timeout)
        self._seq = 0
        self._control_seq = 0
        self._latest: Feedback | None = None
        self._lock = threading.Lock()
        self._running = True
        self._rx = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx.start()

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        return self._seq

    def _rx_loop(self) -> None:
        while self._running:
            try:
                data, _ = self._sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                header, body = P.unpack(data)
            except (ValueError, KeyError):
                continue
            if header.msg_type == P.MsgType.FEEDBACK:
                with self._lock:
                    self._latest = body

    def send_target(self, pos, quat_wxyz, gripper=0.0,
                    flags=TargetFlags.NONE) -> None:
        pkt = P.PoseTarget(pos=list(np.asarray(pos, float)),
                           quat_wxyz=list(np.asarray(quat_wxyz, float)),
                           gripper=float(gripper), flags=flags)
        self._sock.sendto(pkt.pack(self._next_seq(), _now_ns()), self.addr)

    def send_gains(self, gains: Gains) -> None:
        self._sock.sendto(gains.pack(self._next_seq(), _now_ns()), self.addr)

    def send_control(self, cmd: ControlCmd, timeout: float = 0.5) -> bool:
        self._control_seq = (self._control_seq + 1) & 0xFFFFFFFF
        cseq = self._control_seq
        pkt = P.Control(command=cmd, control_seq=cseq)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._sock.sendto(pkt.pack(self._next_seq(), _now_ns()), self.addr)
            time.sleep(0.02)
            fb = self.read_feedback()
            if fb is not None and fb.last_control_seq == cseq:
                return True
        return False

    def read_feedback(self) -> Feedback | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._running = False
        try:
            self._sock.close()
        except OSError:
            pass


class LoopbackDriver(DriverInterface):
    """In-process kinematic stand-in for the impedance-controlled arm.

    Models a first-order response of the EE toward the commanded target (the
    compliant impedance mode lags its target). Steps once per ``send_target`` so
    behavior is deterministic and wall-clock-free for tests.
    """

    def __init__(self, home_pos=DEFAULT_HOME_POS, home_quat=DEFAULT_HOME_QUAT,
                 trans_alpha: float = 0.3, rot_alpha: float = 0.3,
                 grip_alpha: float = 0.5):
        self.home_pos = np.asarray(home_pos, float).copy()
        self.home_rot = quat_wxyz_to_rot(home_quat)
        self.trans_alpha = trans_alpha
        self.rot_alpha = rot_alpha
        self.grip_alpha = grip_alpha
        self._pos = self.home_pos.copy()
        self._rot = self.home_rot
        self._grip = 0.0
        self._fault = False
        self._frame = 0
        self._last_control_seq = 0
        self._control_seq = 0

    def _step_toward(self, target_pos, target_rot, target_grip) -> None:
        self._pos = self._pos + self.trans_alpha * (target_pos - self._pos)
        self._rot = slerp_rotation(self._rot, target_rot, self.rot_alpha)
        self._grip = self._grip + self.grip_alpha * (target_grip - self._grip)
        self._frame += 1

    def send_target(self, pos, quat_wxyz, gripper=0.0,
                    flags=TargetFlags.NONE) -> None:
        if flags & TargetFlags.FREEZE:
            target_pos, target_rot = self._pos.copy(), self._rot
        else:
            target_pos = np.asarray(pos, float)
            target_rot = quat_wxyz_to_rot(quat_wxyz)
        self._step_toward(target_pos, target_rot, float(gripper))

    def send_gains(self, gains: Gains) -> None:
        pass  # gains have no effect on the kinematic stand-in

    def send_control(self, cmd: ControlCmd, timeout: float = 0.5) -> bool:
        self._control_seq = (self._control_seq + 1) & 0xFFFFFFFF
        if cmd == ControlCmd.CLEAR_FAULTS:
            self._fault = False
        elif cmd == ControlCmd.REHOME:
            self._pos = self.home_pos.copy()
            self._rot = self.home_rot
        self._last_control_seq = self._control_seq
        return True

    def read_feedback(self) -> Feedback | None:
        return Feedback(
            q=[0.0] * P.NUM_JOINTS,
            qd=[0.0] * P.NUM_JOINTS,
            tau=[0.0] * P.NUM_JOINTS,
            ee_pos=list(self._pos),
            ee_quat_wxyz=list(rot_to_quat_wxyz(self._rot)),
            gripper_state=self._grip,
            fault=self._fault,
            frame_id=self._frame,
            last_control_seq=self._last_control_seq,
        )

    # Test/demo helpers ----------------------------------------------------
    def inject_fault(self) -> None:
        self._fault = True

    @property
    def ee_pose(self) -> tuple[np.ndarray, Rotation]:
        return self._pos.copy(), self._rot
