"""Configuration schemas and YAML loaders for reBot TrackCam."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


def resolve_project_root() -> Path:
    """Resolve the repository/deployment root containing `configs/`."""
    env_root = os.environ.get("REBOT_TRACKCAM_ROOT")
    if env_root:
        return Path(env_root).resolve()
    # backend/src/rebot_trackcam/config.py -> parents[3] is repo root
    here = Path(__file__).resolve()
    for candidate in (here.parents[3], here.parents[2], Path.cwd()):
        if (candidate / "configs").is_dir():
            return candidate
    return Path.cwd()


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    mjpeg_fps: float = 25.0
    mjpeg_quality: int = 75
    telemetry_hz: float = 20.0


class ArmAppConfig(BaseModel):
    default_profile: str = "rebot_b601_dm"
    default_transport: str = "mock"
    default_channel: str = "/dev/ttyACM0"
    gripper_enabled: bool = True


class CameraAppConfig(BaseModel):
    device: str = "auto"
    width: int = 1280
    height: int = 720
    fps: int = 30
    pixel_format: str = "MJPG"
    hfov_deg: float = 78.0


class TrackerAppConfig(BaseModel):
    default_id: str = "nanotrack_rknn"
    models_dir: str = "models"
    min_confidence: float = 0.35
    lost_timeout_s: float = 5.0


class ControlParams(BaseModel):
    servo_rate_hz: float = 100.0
    speed_scale: float = Field(default=0.30, ge=0.05, le=1.0)
    distance_keeping: bool = True
    target_anchor: Literal["frame_center", "initial_box"] = "frame_center"
    k_yaw: float = Field(default=0.90, ge=0.1, le=8.0)
    k_pitch: float = Field(default=0.90, ge=0.1, le=8.0)
    k_scale: float = Field(default=0.45, ge=0.0, le=5.0)
    pred_s: float = Field(default=0.0, ge=0.0, le=0.2)
    ab_alpha: float = Field(default=0.40, ge=0.05, le=1.0)
    ab_beta: float = Field(default=0.04, ge=0.0, le=0.5)
    ff_gain: float = Field(default=0.0, ge=0.0, le=1.2)
    z_nom_m: float = Field(default=1.2, ge=0.2, le=5.0)
    deadband_deg: float = Field(default=1.0, ge=0.0, le=5.0)
    deadband_scale: float = Field(default=0.04, ge=0.0, le=0.2)
    cmd_tau_s: float = Field(default=0.14, ge=0.0, le=0.5)
    dls_lambda: float = Field(default=0.10, ge=0.005, le=1.0)
    nullspace_gain: float = Field(default=0.15, ge=0.0, le=3.0)
    integrator_leak_hz: float = Field(default=0.5, ge=0.0, le=5.0)
    startup_max_vel_rad_s: float = Field(default=0.35, ge=0.1, le=1.5)
    stop_max_vel_rad_s: float = Field(default=0.35, ge=0.1, le=1.5)


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    arm: ArmAppConfig = Field(default_factory=ArmAppConfig)
    camera: CameraAppConfig = Field(default_factory=CameraAppConfig)
    tracker: TrackerAppConfig = Field(default_factory=TrackerAppConfig)
    control: ControlParams = Field(default_factory=ControlParams)


class CameraExtrinsic(BaseModel):
    xyz: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.18])
    rpy: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.57079632679])


class ArmSafetyConfig(BaseModel):
    joint_margin_rad: float = 0.087
    j1_soft_limit_rad: float = 2.094
    qdot_max: list[float] = Field(default_factory=lambda: [1.2, 0.7, 0.7, 0.8, 0.5, 0.5])
    qddot_max: list[float] = Field(default_factory=lambda: [4.5, 2.5, 2.5, 3.0, 2.0, 2.0])
    workspace_radius_m: tuple[float, float] = (0.18, 0.65)
    workspace_z_min_m: float = 0.14
    max_following_error_rad: float = 0.18
    following_error_grace_s: float = 0.25
    can_timeout_s: float = 0.20
    camera_timeout_s: float = 0.60
    anti_lunge_dlogh: float = 0.15
    anti_lunge_jump_diag: float = 0.50
    disable_on_rest: bool = True


class JointMotorConfig(BaseModel):
    name: str
    motor_id: int
    feedback_id: int
    model: str
    vendor: str = "damiao"
    kp: float = 50.0
    kd: float = 4.0
    vel_kp: float = 0.0
    vel_ki: float = 0.0
    pos_kp: float = 0.0
    pos_ki: float = 0.0
    vlim: float = 2.0


class GripperConfig(BaseModel):
    enabled: bool = True
    name: str = "gripper"
    motor_id: int = 0x07
    feedback_id: int = 0x17
    model: str = "4310"
    vendor: str = "damiao"
    kp: float = 8.0
    kd: float = 1.0
    vel_kp: float = 0.0
    vel_ki: float = 0.0
    pos_kp: float = 0.0
    pos_ki: float = 0.0
    vlim: float = 2.0
    hold_position: float = 0.0


class ArmProfileConfig(BaseModel):
    id: str
    display_name: str
    description: str = ""
    backend: str = "motorbridge"
    urdf_path: str
    base_link: str = "base_link"
    camera_mount_link: str = "link6"
    default_transport: str = "dm-serial"
    supported_transports: list[str] = Field(
        default_factory=lambda: ["dm-serial", "socketcan", "dm-device", "mock"]
    )
    default_channel: str = "/dev/ttyACM0"
    serial_baud: int = 921600
    dm_device_type: str = "usb2canfd-dual"
    dm_channel: str = "0"
    control_rate_hz: float = 250.0
    arm_control_mode: Literal["mit", "posvel"] = "mit"
    camera_extrinsic: CameraExtrinsic = Field(default_factory=CameraExtrinsic)
    rest_pose: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ready_pose: list[float] = Field(default_factory=lambda: [0.0, -1.17, -1.20, 0.0, 0.0, 0.0])
    servo_joint_indices: list[int] = Field(default_factory=lambda: [0, 1, 2, 3])
    safety: ArmSafetyConfig = Field(default_factory=ArmSafetyConfig)
    joints: list[JointMotorConfig] = Field(default_factory=list)
    gripper: GripperConfig = Field(default_factory=GripperConfig)

    def resolve_urdf_path(self, root: Path) -> Path:
        p = Path(self.urdf_path)
        return p if p.is_absolute() else (root / p).resolve()


def load_app_config(root: Path | None = None) -> AppConfig:
    root = root or resolve_project_root()
    cfg_path = root / "configs" / "app.yaml"
    if not cfg_path.exists():
        return AppConfig()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(data)


def load_arm_profiles(root: Path | None = None) -> dict[str, ArmProfileConfig]:
    root = root or resolve_project_root()
    arms_dir = root / "configs" / "arms"
    profiles: dict[str, ArmProfileConfig] = {}
    if not arms_dir.is_dir():
        return profiles
    for path in sorted(arms_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        profile = ArmProfileConfig.model_validate(data)
        profiles[profile.id] = profile
    return profiles
