import socket
import threading
import time

import numpy as np

from kinova_teleop import protocol as P
from kinova_teleop.driver_client import (
    DEFAULT_HOME_POS,
    DriverClient,
    LoopbackDriver,
)
from kinova_teleop.protocol import ControlCmd, TargetFlags
from kinova_teleop.transforms import quat_wxyz_to_rot, angle_between


# --- LoopbackDriver ---------------------------------------------------------

def test_loopback_converges_to_target():
    drv = LoopbackDriver()
    target = np.array([0.6, 0.1, 0.4])
    q = [1.0, 0.0, 0.0, 0.0]
    for _ in range(200):
        drv.send_target(target, q)
    fb = drv.read_feedback()
    assert np.allclose(fb.ee_pos, target, atol=1e-3)


def test_loopback_freeze_holds_pose():
    drv = LoopbackDriver()
    # Move somewhere first.
    for _ in range(50):
        drv.send_target([0.6, 0.0, 0.4], [1, 0, 0, 0])
    held = np.array(drv.read_feedback().ee_pos)
    # Now command a far target but with FREEZE set: pose must not move.
    for _ in range(50):
        drv.send_target([0.0, 0.5, 0.9], [1, 0, 0, 0], flags=TargetFlags.FREEZE)
    after = np.array(drv.read_feedback().ee_pos)
    assert np.allclose(held, after, atol=1e-9)


def test_loopback_gripper_tracks():
    drv = LoopbackDriver()
    for _ in range(50):
        drv.send_target(DEFAULT_HOME_POS, [0, 1, 0, 0], gripper=1.0)
    assert drv.read_feedback().gripper_state > 0.99


def test_loopback_control_clear_faults_and_rehome():
    drv = LoopbackDriver()
    drv.inject_fault()
    assert drv.read_feedback().fault is True
    assert drv.send_control(ControlCmd.CLEAR_FAULTS) is True
    assert drv.read_feedback().fault is False

    for _ in range(50):
        drv.send_target([0.7, 0.2, 0.5], [1, 0, 0, 0])
    assert not np.allclose(drv.read_feedback().ee_pos, DEFAULT_HOME_POS, atol=1e-2)
    drv.send_control(ControlCmd.REHOME)
    assert np.allclose(drv.read_feedback().ee_pos, DEFAULT_HOME_POS)


# --- DriverClient over UDP against a fake server ----------------------------

class _FakeServer:
    """Minimal UDP server: echoes a FEEDBACK packet reflecting the last command."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.last_target = None
        self.last_control_seq = 0
        self._running = True
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while self._running:
            try:
                data, addr = self.sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                header, body = P.unpack(data)
            except Exception:
                continue
            if header.msg_type == P.MsgType.POSE_TARGET:
                self.last_target = body
            elif header.msg_type == P.MsgType.CONTROL:
                self.last_control_seq = body.control_seq
            fb = P.Feedback(
                q=[0.0] * 7, qd=[0.0] * 7, tau=[0.0] * 7,
                ee_pos=[0.45, 0.0, 0.35], ee_quat_wxyz=[0, 1, 0, 0],
                gripper_state=0.0, fault=False, frame_id=1,
                last_control_seq=self.last_control_seq,
            )
            self.sock.sendto(fb.pack(), addr)

    def stop(self):
        self._running = False
        self.sock.close()


def test_driver_client_target_and_feedback():
    srv = _FakeServer()
    try:
        client = DriverClient(host="127.0.0.1", port=srv.port)
        client.send_target([0.5, 0.1, 0.3], [1, 0, 0, 0], gripper=0.5,
                           flags=TargetFlags.ENGAGED)
        # Wait for the server to register the target and the client to receive fb.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and client.read_feedback() is None:
            time.sleep(0.01)
        assert srv.last_target is not None
        assert np.allclose(srv.last_target.pos, [0.5, 0.1, 0.3])
        assert srv.last_target.gripper == 0.5
        fb = client.read_feedback()
        assert fb is not None
        assert np.allclose(fb.ee_pos, [0.45, 0.0, 0.35])
        client.close()
    finally:
        srv.stop()


def test_driver_client_control_acked():
    srv = _FakeServer()
    try:
        client = DriverClient(host="127.0.0.1", port=srv.port)
        # Prime the feedback stream so the ACK can be observed.
        client.send_target([0.45, 0, 0.35], [0, 1, 0, 0])
        time.sleep(0.05)
        assert client.send_control(ControlCmd.CLEAR_FAULTS, timeout=1.0) is True
        client.close()
    finally:
        srv.stop()
