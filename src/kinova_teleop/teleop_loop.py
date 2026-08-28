"""The teleop control loop: PoseSource -> mapping -> safety -> driver.

Per tick: read robot feedback (current EE pose), read the controller pose +
buttons, map to a base-frame target, apply safety limits, and stream the target
to the driver. Disengaging the clutch sends a FREEZE so the impedance controller
holds in place (deadman). A detected fault halts new motion targets and arms the
one-keystroke CLEAR_FAULTS + REHOME recovery.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .config import TeleopConfig
from .driver_client import DriverInterface
from .mapping import ClutchedDeltaMapper
from .pose_source import PoseSource
from .protocol import ControlCmd, Feedback, TargetFlags
from .safety import SafetyFilter
from .transforms import quat_wxyz_to_rot, rot_to_quat_wxyz


@dataclass
class LoopStats:
    ticks: int = 0
    rejected: int = 0
    vel_clamped: int = 0
    ws_clamped: int = 0
    faults_seen: int = 0
    last_feedback: Feedback | None = None
    # Live observability (updated each tick).
    engaged: bool = False
    fault_latched: bool = False
    last_target_pos: np.ndarray | None = None
    last_flags: TargetFlags = TargetFlags.NONE
    last_gripper: float = 0.0


class TeleopLoop:
    def __init__(self, source: PoseSource, driver: DriverInterface,
                 config: TeleopConfig | None = None, recorder=None):
        self.cfg = config or TeleopConfig()
        self.source = source
        self.driver = driver
        self.recorder = recorder
        self.mapper = ClutchedDeltaMapper(self.cfg.mapping_config())
        self.safety = SafetyFilter(self.cfg.safety_config())
        self.stats = LoopStats()
        self._stop = False
        self._fault_latched = False
        # Latched freeze target: the fixed pose we keep commanding while the
        # clutch is released or a fault is held. Persisting a constant target
        # (rather than re-sending the drooping measured EE pose every tick)
        # stops the compliant arm from chasing its own sag and drifting away.
        self._hold_pos: np.ndarray | None = None
        self._hold_rot: Rotation | None = None

    # --- recovery (bind to keystrokes in interactive mode) --------------
    def clear_faults(self) -> bool:
        ok = self.driver.send_control(ControlCmd.CLEAR_FAULTS)
        if ok:
            self._fault_latched = False
        return ok

    def rehome(self) -> bool:
        return self.driver.send_control(ControlCmd.REHOME)

    def stop(self) -> None:
        self._stop = True

    # --- gripper mapping ------------------------------------------------
    def _gripper_cmd(self, trigger: float) -> float:
        if self.cfg.gripper_binary:
            return 1.0 if trigger >= self.cfg.gripper_threshold else 0.0
        return float(np.clip(trigger, 0.0, 1.0))

    def _ee_pose_from_feedback(self, fb: Feedback) -> tuple[np.ndarray, Rotation]:
        return np.asarray(fb.ee_pos, float), quat_wxyz_to_rot(fb.ee_quat_wxyz)

    def _latch_hold(self, pos, rot) -> None:
        self._hold_pos = np.asarray(pos, float).copy()
        self._hold_rot = rot

    def _freeze_target(self, ee_pos, ee_rot) -> tuple[np.ndarray, Rotation]:
        """The fixed pose to command while frozen. Captures the current EE pose
        the first time we freeze with nothing previously commanded; otherwise
        holds the last latched target (last engaged target, or fault pose)."""
        if self._hold_pos is None:
            self._latch_hold(ee_pos, ee_rot)
        return self._hold_pos, self._hold_rot

    def tick(self) -> bool:
        """Run one control iteration. Returns False when the loop should end."""
        fb = self.driver.read_feedback()
        if fb is None:
            return True  # no feedback yet; wait for the driver stream
        self.stats.last_feedback = fb

        ee_pos, ee_rot = self._ee_pose_from_feedback(fb)

        # Fault handling: latch, freeze, stop issuing motion until cleared.
        if fb.fault and not self._fault_latched:
            self._fault_latched = True
            self.stats.faults_seen += 1
            self._latch_hold(ee_pos, ee_rot)  # freeze where it faulted
        if self._fault_latched:
            hold_pos, hold_rot = self._freeze_target(ee_pos, ee_rot)
            self.driver.send_target(hold_pos, rot_to_quat_wxyz(hold_rot),
                                    gripper=fb.gripper_state,
                                    flags=TargetFlags.FREEZE)
            self.stats.engaged = False
            self.stats.fault_latched = True
            self.stats.last_target_pos = hold_pos
            self.stats.last_flags = TargetFlags.FREEZE
            self.stats.ticks += 1
            return not self._stop
        self.stats.fault_latched = False

        ctrl_pose, buttons = self.source.read()
        result = self.mapper.update(ctrl_pose, buttons.grip, ee_pos, ee_rot)
        if result.rejected:
            self.stats.rejected += 1

        gripper = self._gripper_cmd(buttons.trigger)

        if result.engaged:
            safe = self.safety.filter(result.pos, result.rot)
            if safe.clamped_velocity:
                self.stats.vel_clamped += 1
            if safe.clamped_workspace:
                self.stats.ws_clamped += 1
            self.driver.send_target(safe.pos, rot_to_quat_wxyz(safe.rot),
                                    gripper=gripper, flags=TargetFlags.ENGAGED)
            # Remember the live target so the next freeze holds it, not the
            # arm's drooped measured pose.
            self._latch_hold(safe.pos, safe.rot)
            target_pos, target_rot, flags = safe.pos, safe.rot, TargetFlags.ENGAGED
        else:
            # Disengaged deadman: hold a fixed, persisted target (not the
            # measured EE pose, which sags and would make the arm chase it).
            hold_pos, hold_rot = self._freeze_target(ee_pos, ee_rot)
            self.safety.reset(ee_pos, ee_rot)  # baseline tracks reality for re-engage
            self.driver.send_target(hold_pos, rot_to_quat_wxyz(hold_rot),
                                    gripper=gripper, flags=TargetFlags.FREEZE)
            target_pos, target_rot, flags = hold_pos, hold_rot, TargetFlags.FREEZE

        if self.recorder is not None:
            self.recorder.record(fb, target_pos, rot_to_quat_wxyz(target_rot),
                                 gripper, result.engaged)

        self.stats.engaged = result.engaged
        self.stats.last_target_pos = target_pos
        self.stats.last_flags = flags
        self.stats.last_gripper = gripper
        self.stats.ticks += 1
        return not self._stop

    def run(self, max_ticks: int | None = None, tick_hook=None) -> LoopStats:
        """Run the loop, pacing to ``rate_hz``. Stops on source exhaustion,
        ``max_ticks``, or :meth:`stop`. ``tick_hook(self)`` is called after each
        tick (for live monitoring/printing)."""
        # Push impedance gains once at startup.
        self.driver.send_gains(self.cfg.gains_msg())
        period = 1.0 / self.cfg.rate_hz
        n = 0
        start = time.monotonic()
        last_wait_notice = 0.0
        while not self._stop:
            t0 = time.monotonic()
            if not self.tick():
                break
            if self.stats.last_feedback is None:
                # No driver feedback yet: the loop can't map without the current
                # EE pose. Surface this (throttled) instead of stalling silently.
                if t0 - start > 1.0 and t0 - last_wait_notice > 2.0:
                    print(f"[teleop] waiting for feedback from driver at "
                          f"{self.cfg.driver_host}:{self.cfg.driver_port} — "
                          f"is the socket server running?")
                    last_wait_notice = t0
            else:
                if tick_hook is not None:
                    tick_hook(self)
                n += 1
                if max_ticks is not None and n >= max_ticks:
                    break
                if getattr(self.source, "done", False):
                    break
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)
        return self.stats
