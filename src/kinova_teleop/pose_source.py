"""Pose sources: the one abstraction the rest of the supervisor consumes.

A ``PoseSource`` yields a controller pose (4x4, in the source's own frame) plus
button states. The mock and the real Quest are drop-in swappable behind this
interface; downstream code never knows which is behind it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .transforms import make_pose


@dataclass
class Buttons:
    """Controller button/axis state.

    ``grip`` is the clutch deadman (engage when held). ``trigger`` drives the
    gripper (0=open .. 1=closed). Extra buttons can be added without changing
    the interface.
    """

    grip: bool = False
    trigger: float = 0.0
    extra: dict = field(default_factory=dict)


class PoseSource(ABC):
    """Source of controller poses + buttons."""

    @abstractmethod
    def read(self) -> tuple[np.ndarray, Buttons]:
        """Return (controller_pose_4x4, buttons). Non-blocking; latest sample."""

    def close(self) -> None:  # optional cleanup hook
        pass


@dataclass
class ScriptFrame:
    pos: np.ndarray
    rot: Rotation
    grip: bool
    trigger: float


def default_script(dt: float = 1.0 / 60.0) -> list[ScriptFrame]:
    """A deterministic engage -> move -> grip -> disengage trajectory.

    Timeline (60 Hz):
      - 0.00-0.50s: idle, grip released, controller at origin pose.
      - 0.50s:      grip engaged (clutch reference captured downstream).
      - 0.50-1.50s: controller translates +0.15 m in x, +0.05 m in z and yaws
                    +30 deg, smoothly (this is the motion the EE should follow).
      - 1.00s:      trigger closes (gripper).
      - 1.50s:      grip released (disengage; EE should freeze in place).
      - 1.50-2.00s: idle again.
    """
    frames: list[ScriptFrame] = []
    n = int(round(2.0 / dt))
    t_engage, t_release = 0.5, 1.5
    t_grip = 1.0
    for i in range(n):
        t = i * dt
        engaged = t_engage <= t < t_release
        # Smooth 0..1 ramp across the engaged window for the controller motion.
        if t < t_engage:
            s = 0.0
        elif t < t_release:
            s = (t - t_engage) / (t_release - t_engage)
            s = 0.5 - 0.5 * np.cos(np.pi * s)  # cosine ease-in/out
        else:
            s = 1.0
        pos = np.array([0.15 * s, 0.0, 0.05 * s])
        rot = Rotation.from_euler("z", 30.0 * s, degrees=True)
        trigger = 1.0 if t >= t_grip else 0.0
        frames.append(ScriptFrame(pos=pos, rot=rot, grip=engaged, trigger=trigger))
    return frames


class MockPoseSource(PoseSource):
    """Replays a deterministic scripted trajectory, one frame per ``read()``.

    ``read()`` past the end of the script repeats the final frame (held), so a
    consumer loop never crashes; ``done`` reports whether the script is
    exhausted.
    """

    def __init__(self, script: list[ScriptFrame] | None = None,
                 dt: float = 1.0 / 60.0):
        self.script = script if script is not None else default_script(dt)
        self.dt = dt
        self._i = 0

    @property
    def done(self) -> bool:
        return self._i >= len(self.script)

    def read(self) -> tuple[np.ndarray, Buttons]:
        idx = min(self._i, len(self.script) - 1)
        f = self.script[idx]
        self._i += 1
        pose = make_pose(f.pos, f.rot)
        return pose, Buttons(grip=f.grip, trigger=f.trigger)

    def reset(self) -> None:
        self._i = 0


class OculusPoseSource(PoseSource):
    """Real Meta Quest source (integration phase — not used in headless dev).

    Wraps ``oculus_reader`` over ADB (~70 Hz) and applies the OpenXR->ROS axis
    conversion (crib the NeuracoreAI fork) before returning a base-aligned pose.
    Implemented at integration; raising keeps the interface honest until then.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "OculusPoseSource is wired during headset integration (build step 9)."
        )

    def read(self) -> tuple[np.ndarray, Buttons]:  # pragma: no cover
        raise NotImplementedError
