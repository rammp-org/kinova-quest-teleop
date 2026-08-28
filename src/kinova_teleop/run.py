"""CLI entrypoint: wire a PoseSource + driver + config into a teleop loop.

Examples
--------
    # Fully offline, on a laptop (kinematic loopback, scripted mock):
    python -m kinova_teleop.run --source scripted --driver loopback

    # Against the real C++ socket server (on the Jetson):
    python -m kinova_teleop.run --source scripted --driver udp --host 127.0.0.1
"""

from __future__ import annotations

import argparse

from . import scenarios
from .config import TeleopConfig
from .driver_client import DriverClient, LoopbackDriver
from .pose_source import MockPoseSource, OculusPoseSource
from .teleop_loop import TeleopLoop


def build_source(name: str, scenario: str, hand: str, quest_ip: str | None):
    if name == "scripted":
        return MockPoseSource(script=scenarios.get(scenario))
    if name == "quest":
        # Real headset over ADB. Grip = clutch deadman; index trigger = gripper.
        return OculusPoseSource(hand=hand, ip_address=quest_ip)
    raise SystemExit(f"unknown source '{name}'")


def make_monitor(every: int):
    """Return a tick_hook that prints live loop state every ``every`` ticks."""
    def hook(loop):
        s = loop.stats
        if s.ticks % every != 0:
            return
        tp = s.last_target_pos
        tp_s = f"[{tp[0]:+.3f} {tp[1]:+.3f} {tp[2]:+.3f}]" if tp is not None else "—"
        fb = s.last_feedback
        ee_s = (f"[{fb.ee_pos[0]:+.3f} {fb.ee_pos[1]:+.3f} {fb.ee_pos[2]:+.3f}]"
                if fb is not None else "—")
        state = "FAULT" if s.fault_latched else ("ENGAGED" if s.engaged else "freeze")
        print(f"  t={s.ticks:5d} {state:7s} target={tp_s} ee={ee_s} "
              f"grip={s.last_gripper:.2f} rej={s.rejected} "
              f"vclamp={s.vel_clamped} wsclamp={s.ws_clamped}")
    return hook


def build_driver(name: str, cfg: TeleopConfig):
    if name == "loopback":
        return LoopbackDriver(home_pos=cfg.home_pos, home_quat=cfg.home_quat_wxyz)
    if name == "udp":
        return DriverClient(host=cfg.driver_host, port=cfg.driver_port)
    raise SystemExit(f"unknown driver '{name}'")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kinova VR teleop supervisor")
    ap.add_argument("--source", default="scripted", choices=["scripted", "quest"],
                    help="pose source: scripted mock or the real Meta Quest")
    ap.add_argument("--hand", default="r", choices=["r", "l"],
                    help="which Quest controller to drive from (--source quest)")
    ap.add_argument("--quest-ip", default=None,
                    help="Quest IP for ADB-over-network (default: USB)")
    ap.add_argument("--scenario", default="demo",
                    help="mock-Quest scenario (see --list-scenarios)")
    ap.add_argument("--list-scenarios", action="store_true",
                    help="list available mock-Quest scenarios and exit")
    ap.add_argument("--driver", default="loopback", choices=["loopback", "udp"])
    ap.add_argument("--config", default=None, help="path to a YAML config")
    ap.add_argument("--host", default=None, help="override driver host")
    ap.add_argument("--port", type=int, default=None, help="override driver port")
    ap.add_argument("--rate", type=float, default=None, help="override loop Hz")
    ap.add_argument("--max-ticks", type=int, default=None)
    ap.add_argument("--verbose", action="store_true", help="print live loop state")
    args = ap.parse_args(argv)

    if args.list_scenarios:
        for name in scenarios.SCENARIOS:
            print(f"  {name:18s} {scenarios.EXPECTATIONS.get(name, '')}")
        return 0

    cfg = TeleopConfig.load(args.config) if args.config else TeleopConfig()
    if args.host:
        cfg.driver_host = args.host
    if args.port:
        cfg.driver_port = args.port
    if args.rate:
        cfg.rate_hz = args.rate

    source = build_source(args.source, args.scenario, args.hand, args.quest_ip)
    driver = build_driver(args.driver, cfg)
    loop = TeleopLoop(source, driver, cfg)

    if args.source == "quest":
        print(f"[teleop] source=quest hand={args.hand} "
              f"driver={args.driver} rate={cfg.rate_hz}Hz")
        print("[teleop] hold the GRIP (deadman) to engage; index trigger = gripper")
    else:
        print(f"[teleop] source=scripted scenario={args.scenario} "
              f"driver={args.driver} rate={cfg.rate_hz}Hz")
        print(f"[teleop] expect: {scenarios.EXPECTATIONS.get(args.scenario, '')}")
    hook = make_monitor(every=max(1, int(cfg.rate_hz // 4))) if args.verbose else None
    try:
        stats = loop.run(max_ticks=args.max_ticks, tick_hook=hook)
    except KeyboardInterrupt:
        loop.stop()
        stats = loop.stats
    finally:
        driver.close()

    print(f"[teleop] done: ticks={stats.ticks} rejected={stats.rejected} "
          f"vel_clamped={stats.vel_clamped} ws_clamped={stats.ws_clamped} "
          f"faults={stats.faults_seen}")
    if stats.last_feedback is not None:
        ee = stats.last_feedback.ee_pos
        print(f"[teleop] final EE pos = "
              f"[{ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
