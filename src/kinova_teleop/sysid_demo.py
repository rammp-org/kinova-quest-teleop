"""Cyclic excitation demo — makes the arm look like it's running a sys-id sweep.

This is a **demo/video** tool, not a real identification routine: it produces the
characteristic multi-frequency excitation motion without estimating anything.

The trajectory is a finite Fourier series about the EE pose captured at start:
each axis is a sum of harmonics of one base frequency, with a different harmonic
set and phase per axis. Because every component is a harmonic of ``1/period``,
the whole path is exactly periodic — it closes on itself and loops seamlessly for
video. A raised-cosine envelope fades the amplitude in at the start and out on
exit, so the arm never steps.

Safety: targets go through the same :class:`SafetyFilter` the teleop loop uses
(workspace box + per-tick velocity clamp), and the amplitude is shrunk up front
if the requested envelope would leave the box. Ctrl-C fades out and FREEZEs
rather than dropping the target.

**Stop the teleop supervisor first.** The driver streams FEEDBACK to whichever
address last sent it a packet and acts on the most recent POSE_TARGET, so two
clients fight: the targets interleave and the feedback stream ping-pongs between
them. ``kinova_teleop.run`` and this script are mutually exclusive.

    # dry run, no robot, prints the path extents
    python -m kinova_teleop.sysid_demo --dry-run

    # against a running teleop_socket_server
    python -m kinova_teleop.sysid_demo --host 192.168.1.10 --amp 0.08 --period 12
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .config import TeleopConfig
from .driver_client import DriverClient, LoopbackDriver
from .protocol import ControlCmd, TargetFlags
from .safety import SafetyFilter
from .transforms import quat_wxyz_to_rot, rot_to_quat_wxyz

# (harmonic, weight, phase) per axis. Harmonics of the base frequency keep the
# path exactly periodic; the mixed harmonics are what make it read as "excitation"
# rather than a plain circle. Weights are normalised so each axis peaks at 1.0.
_POS_TERMS = {
    "x": [(1, 1.0, 0.0), (2, 0.35, 0.6)],
    "y": [(2, 1.0, math.pi / 2), (3, 0.30, 0.0)],
    "z": [(3, 1.0, 0.0), (1, 0.45, math.pi / 3)],
}
_ROT_TERMS = {
    0: [(1, 1.0, math.pi / 4)],       # roll about base x
    1: [(2, 0.8, 0.0)],               # pitch
    2: [(3, 0.6, math.pi / 2)],       # yaw
}


def _series(terms, f0: float, t: float) -> float:
    """Evaluate a normalised sum of sine harmonics; peak magnitude is <= 1."""
    total = sum(w * math.sin(2.0 * math.pi * f0 * k * t + ph) for k, w, ph in terms)
    return total / sum(abs(w) for _, w, _ in terms)


def _envelope(t: float, ramp_s: float, fading_out_since: float | None) -> float:
    """Raised-cosine fade in, and fade out once a stop has been requested."""
    if fading_out_since is not None:
        u = min(1.0, (t - fading_out_since) / ramp_s) if ramp_s > 0 else 1.0
        return 0.5 * (1.0 + math.cos(math.pi * u))
    if ramp_s <= 0:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * min(1.0, t / ramp_s)))


def offsets(t: float, f0: float, amp: float, rot_amp: float):
    """Position offset (m, base frame) and rotation offset at time ``t``."""
    dp = np.array([amp * _series(_POS_TERMS[a], f0, t) for a in ("x", "y", "z")])
    rv = np.array([rot_amp * _series(_ROT_TERMS[i], f0, t) for i in range(3)])
    return dp, Rotation.from_rotvec(rv)


def fit_amplitude(center: np.ndarray, amp: float, cfg, f0: float) -> float:
    """Shrink the amplitude until the whole path fits inside the workspace box.

    Sampling the actual path is exact here and avoids relying on the per-axis peak
    being reached simultaneously, which it is not.
    """
    lo = np.asarray(cfg.ws_min, float)
    hi = np.asarray(cfg.ws_max, float)
    if np.any(center < lo) or np.any(center > hi):
        raise SystemExit(
            f"start pose {np.round(center, 3)} is already outside the workspace box "
            f"{np.round(lo, 3)}..{np.round(hi, 3)} — move the arm or widen ws_min/ws_max"
        )
    ts = np.linspace(0.0, 1.0 / f0, 400)
    for scale in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        a = amp * scale
        pts = np.array([center + offsets(t, f0, a, 0.0)[0] for t in ts])
        if np.all(pts >= lo) and np.all(pts <= hi):
            if scale < 1.0:
                print(f"[sysid] amplitude reduced {amp:.3f} -> {a:.3f} m to stay "
                      f"inside the workspace box")
            return a
    raise SystemExit("cannot fit any amplitude inside the workspace box")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="TeleopConfig YAML (for host/port/workspace)")
    ap.add_argument("--host", help="driver host (overrides config)")
    ap.add_argument("--port", type=int, help="driver port (overrides config)")
    ap.add_argument("--amp", type=float, default=0.08,
                    help="peak position excursion per axis, metres (default 0.08)")
    ap.add_argument("--rot-amp", type=float, default=0.25,
                    help="peak orientation excursion, radians (default 0.25)")
    ap.add_argument("--period", type=float, default=12.0,
                    help="seconds per full cycle; the path repeats exactly (default 12)")
    ap.add_argument("--ramp", type=float, default=3.0,
                    help="fade in/out seconds (default 3)")
    ap.add_argument("--cycles", type=float, default=0.0,
                    help="stop after this many cycles (0 = until Ctrl-C)")
    ap.add_argument("--rate", type=float, help="send rate Hz (default: config rate_hz)")
    ap.add_argument("--dry-run", action="store_true",
                    help="drive a LoopbackDriver instead of the robot")
    args = ap.parse_args(argv)

    cfg = TeleopConfig.load(args.config) if args.config else TeleopConfig()
    host = args.host or cfg.driver_host
    port = args.port or cfg.driver_port
    rate = args.rate or cfg.rate_hz
    if args.period <= 0:
        raise SystemExit("--period must be > 0")
    f0 = 1.0 / args.period

    driver = LoopbackDriver() if args.dry_run else DriverClient(host, port)
    if args.dry_run:
        print("[sysid] dry run — LoopbackDriver, no robot")
    else:
        print(f"[sysid] driver {host}:{port} @ {rate:g} Hz")

    # UDP chicken-and-egg: the driver streams FEEDBACK to whichever address last
    # sent it a packet, so a client that only listens is never heard from and
    # never hears back. Send FREEZE first — it registers our source address AND
    # parks the arm at its current pose, which is where we want to start. It also
    # doubles as the connectivity check, since the ack only arrives once feedback
    # is flowing back to us.
    if not driver.send_control(ControlCmd.FREEZE, timeout=2.0):
        driver.close()
        raise SystemExit(
            f"no response from the driver at {host}:{port}.\n"
            "  * is teleop_socket_server running, and on this port?\n"
            "  * is kinova_teleop.run still running? it and this script are "
            "mutually exclusive — the driver follows whichever client spoke last, "
            "so stop the teleop supervisor before starting the demo.")

    # Capture the centre from live feedback so the motion is about wherever the
    # arm actually is. Without feedback we have no idea where it is -> refuse.
    center = None
    center_rot = None
    for _ in range(int(2.0 * 50)):
        fb = driver.read_feedback()
        if fb is not None:
            center = np.asarray(fb.ee_pos, float)
            center_rot = quat_wxyz_to_rot(fb.ee_quat_wxyz)
            break
        time.sleep(0.02)
    if center is None:
        driver.close()
        raise SystemExit(f"driver at {host}:{port} acked but sent no FEEDBACK")
    if fb is not None and fb.fault:
        driver.close()
        raise SystemExit("driver reports a FAULT — clear it before running the demo")
    print(f"[sysid] centre {np.round(center, 3)}")

    safety_cfg = cfg.safety_config()
    amp = fit_amplitude(center, args.amp, safety_cfg, f0)
    safety = SafetyFilter(safety_cfg)
    safety.reset(center, center_rot)

    stopping: list[float | None] = [None]
    # t0 must exist BEFORE the handler is installed: request_stop closes over it,
    # and a Ctrl-C landing between the two would otherwise hit an unbound local.
    t0 = time.monotonic()

    def request_stop(*_):
        if stopping[0] is None:
            print("\n[sysid] fading out…")
            stopping[0] = time.monotonic() - t0
    signal.signal(signal.SIGINT, request_stop)

    dt = 1.0 / rate
    next_tick = t0
    peak_lin = 0.0
    faults = 0
    try:
        while True:
            t = time.monotonic() - t0
            if args.cycles > 0 and stopping[0] is None and t >= args.cycles * args.period:
                request_stop()

            env = _envelope(t, args.ramp, stopping[0])
            dp, dR = offsets(t, f0, amp * env, args.rot_amp * env)
            res = safety.filter(center + dp, dR * center_rot)
            driver.send_target(res.pos, rot_to_quat_wxyz(res.rot),
                               gripper=0.0, flags=TargetFlags.ENGAGED)

            peak_lin = max(peak_lin, float(np.linalg.norm(dp)))
            fb = driver.read_feedback()
            if fb is not None and fb.fault:
                faults += 1
                if faults == 1:
                    print("[sysid] driver reports FAULT — fading out")
                    request_stop()

            if stopping[0] is not None and (t - stopping[0]) >= args.ramp:
                break

            next_tick += dt
            time.sleep(max(0.0, next_tick - time.monotonic()))
    finally:
        # Settle exactly back on the captured centre, then hold it.
        try:
            driver.send_target(center, rot_to_quat_wxyz(center_rot),
                               gripper=0.0, flags=TargetFlags.ENGAGED)
            if not args.dry_run:
                driver.send_control(ControlCmd.FREEZE)
        finally:
            driver.close()

    print(f"[sysid] done — peak radial excursion {peak_lin:.3f} m, "
          f"{(time.monotonic() - t0) / args.period:.1f} cycles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
