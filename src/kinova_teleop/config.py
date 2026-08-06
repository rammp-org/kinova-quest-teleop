"""Aggregate configuration for the teleop supervisor (YAML-backed).

``R_align`` is stored as ZYX euler degrees for human-editability and converted to
a ``Rotation`` when building the runtime configs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .mapping import MappingConfig
from .safety import SafetyConfig
from .protocol import Gains


@dataclass
class TeleopConfig:
    rate_hz: float = 60.0

    # Driver socket.
    driver_host: str = "127.0.0.1"
    driver_port: int = 9095

    # Mapping.
    r_align_euler_zyx_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # Output smoothing per tick. This is a first-order lag on the COMMAND, so it
    # trades directness for jitter rejection: at 60 Hz, 0.5 costs about one tick
    # (~17 ms) of lag on top of the driver-side lag. Raise toward 1.0 if the arm
    # feels mushy or disconnected from your hand.
    trans_smooth: float = 0.8
    rot_smooth: float = 0.8
    jump_pos_tol: float = 0.05
    jump_rot_tol: float = 0.5
    pos_scale: float = 1.0
    # "base" (rotate about base axes) or "tool" (rotate about the EE's own axes).
    rot_frame: str = "base"
    r_tool_euler_zyx_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # Safety.
    ws_min: list = field(default_factory=lambda: [0.2, -0.4, 0.05])
    ws_max: list = field(default_factory=lambda: [0.75, 0.4, 0.7])
    max_lin_step: float = 0.01
    max_ang_step: float = 0.05

    # Gripper: continuous pass-through of trigger, or binary threshold.
    gripper_binary: bool = False
    gripper_threshold: float = 0.5

    # Home pose (base frame) for REHOME, pos + quat wxyz.
    home_pos: list = field(default_factory=lambda: [0.45, 0.0, 0.35])
    home_quat_wxyz: list = field(default_factory=lambda: [0.0, 1.0, 0.0, 0.0])

    # Impedance gains pushed to the driver on startup.
    gains: dict = field(default_factory=lambda: asdict(Gains()))

    # --- derived runtime objects ---------------------------------------
    def r_align(self) -> Rotation:
        return Rotation.from_euler("ZYX", self.r_align_euler_zyx_deg, degrees=True)

    def r_tool(self) -> Rotation:
        return Rotation.from_euler("ZYX", self.r_tool_euler_zyx_deg, degrees=True)

    def mapping_config(self) -> MappingConfig:
        return MappingConfig(
            R_align=self.r_align(), trans_smooth=self.trans_smooth,
            rot_smooth=self.rot_smooth, jump_pos_tol=self.jump_pos_tol,
            jump_rot_tol=self.jump_rot_tol, pos_scale=self.pos_scale,
            rot_frame=self.rot_frame, R_tool=self.r_tool(),
        )

    def safety_config(self) -> SafetyConfig:
        return SafetyConfig(
            ws_min=np.array(self.ws_min), ws_max=np.array(self.ws_max),
            max_lin_step=self.max_lin_step, max_ang_step=self.max_ang_step,
        )

    def gains_msg(self) -> Gains:
        return Gains(**self.gains)

    # --- persistence ----------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "TeleopConfig":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)
