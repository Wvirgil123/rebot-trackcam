"""Multi-threaded reBot TrackCam runtime orchestrating camera, tracker, IBVS, safety, and arm.

Threads:
  1. Camera capture thread (inside UVCCameraSource / MockCameraSource)
  2. Vision / Tracker thread (consumes latest frame, runs BaseTracker, renders annotated JPEG)
  3. 100 Hz IBVS Servo + FSM + Safety thread
  4. 250-500 Hz MotorBridge / Mock bus thread (inside RobotArmBackend)
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..camera import (
    CameraDeviceInfo,
    CameraSource,
    MockCameraSource,
    UVCCameraSource,
    enumerate_uvc_devices,
)
from ..camera.mock_camera import mock_device_info
from ..config import (
    AppConfig,
    ArmProfileConfig,
    ControlParams,
    load_app_config,
    load_arm_profiles,
    resolve_project_root,
)
from ..control import CameraIntrinsics, IBVSController, MinJerkTrajectory, SafetyGuard
from ..kinematics import URDFKinematicChain
from ..robots import (
    ArmTelemetryState,
    RobotArmBackend,
    create_arm_backend,
    scan_bus_devices,
)
from ..trackers import BaseTracker, TrackResult, create_tracker, list_trackers
from .state_machine import StateMachine, SystemState
from .telemetry import EventLog

logger = logging.getLogger(__name__)


@dataclass
class _TrackSnapshot:
    has_target: bool = False
    ok: bool = False
    bbox_norm: tuple[float, float, float, float] | None = None
    confidence: float = 0.0
    inference_ms: float = 0.0
    label: str = ""
    backend_active: str = ""
    seq: int = 0
    timestamp_monotonic: float = 0.0


class TrackCamRuntime:
    """Central facade called by FastAPI REST/WS/MJPEG handlers."""

    def __init__(
        self,
        root: Path | None = None,
        app_config: AppConfig | None = None,
        force_mock_camera: bool = False,
    ) -> None:
        self.root = (root or resolve_project_root()).resolve()
        self.app_cfg = app_config or load_app_config(self.root)
        self.arm_profiles: dict[str, ArmProfileConfig] = load_arm_profiles(self.root)
        if not self.arm_profiles:
            raise RuntimeError(f"No arm profiles found under {self.root / 'configs' / 'arms'}")

        self.models_dir = (self.root / self.app_cfg.tracker.models_dir).resolve()
        self.events = EventLog()
        self.fsm = StateMachine(SystemState.DISCONNECTED)
        self._force_mock_camera = force_mock_camera

        self._lock = threading.RLock()
        self._running = False

        # Active selections
        default_profile_id = self.app_cfg.arm.default_profile
        if default_profile_id not in self.arm_profiles:
            default_profile_id = next(iter(self.arm_profiles))
        self._arm_profile: ArmProfileConfig = self.arm_profiles[default_profile_id]
        self._transport: str = self.app_cfg.arm.default_transport
        self._channel: str = (
            "mock://sim" if self._transport == "mock" else self.app_cfg.arm.default_channel
        )
        self._gripper_enabled: bool = self.app_cfg.arm.gripper_enabled
        self._control_params: ControlParams = self.app_cfg.control.model_copy()

        # Kinematics, controller, safety, arm backend
        self._kin: URDFKinematicChain = self._build_kinematics(self._arm_profile)
        self._ibvs: IBVSController = IBVSController(
            kinematics=self._kin,
            params=self._control_params,
            ready_pose=self._arm_profile.ready_pose,
            servo_joint_indices=self._arm_profile.servo_joint_indices,
        )
        self._safety: SafetyGuard = SafetyGuard(
            kinematics=self._kin,
            cfg=self._arm_profile.safety,
            integrator_leak_hz=self._control_params.integrator_leak_hz,
            wrist_hold_pose=(self._arm_profile.ready_pose[4], self._arm_profile.ready_pose[5]),
            speed_scale=self._control_params.speed_scale,
            servo_joint_indices=self._arm_profile.servo_joint_indices,
        )
        self._arm: RobotArmBackend = create_arm_backend(
            self._arm_profile, self._transport, gripper_enabled=self._gripper_enabled
        )

        # Active trajectory (startup / stop) and servo reference state
        self._trajectory: MinJerkTrajectory | None = None
        self._traj_err_elapsed: float = 0.0
        self._rest_soft_disable_elapsed: float | None = None
        self._q_ref: np.ndarray = np.asarray(self._arm_profile.rest_pose, dtype=np.float64).copy()
        self._last_ibvs_err: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_warnings: list[str] = []

        # Camera & intrinsics
        self._camera: CameraSource | None = None
        self._intrinsics = CameraIntrinsics.from_hfov(
            self.app_cfg.camera.width, self.app_cfg.camera.height, self.app_cfg.camera.hfov_deg
        )

        # Tracker state
        self._tracker_lock = threading.Lock()
        self._tracker_id: str = self.app_cfg.tracker.default_id
        self._tracker: BaseTracker = create_tracker(self._tracker_id, models_dir=self.models_dir)
        self._track = _TrackSnapshot(backend_active=self._tracker.active_backend)
        self._pending_init_box_norm: tuple[float, float, float, float] | None = None
        self._last_processed_seq: int = -1
        self._last_servo_track_seq: int = -1
        self._last_servo_track_ts: float = 0.0
        self._lost_since: float | None = None
        self._lunge_blocked: bool = False
        self._lunge_warn_msg: str | None = None

        # Encoded JPEG frame buffer for MJPEG stream (updated by vision thread)
        self._jpeg_lock = threading.Lock()
        self._jpeg_cond = threading.Condition(self._jpeg_lock)
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_seq: int = 0
        self._vision_fps: float = 0.0
        self._draw_overlay: bool = True

        self._vision_thread: threading.Thread | None = None
        self._servo_thread: threading.Thread | None = None

    def _build_kinematics(self, profile: ArmProfileConfig) -> URDFKinematicChain:
        urdf_path = profile.resolve_urdf_path(self.root)
        return URDFKinematicChain(
            urdf_path=urdf_path,
            base_link=profile.base_link,
            camera_mount_link=profile.camera_mount_link,
            camera_xyz=profile.camera_extrinsic.xyz,
            camera_rpy=profile.camera_extrinsic.rpy,
        )

    def _mock_arm_visual_offset(self) -> tuple[float, float, float]:
        """Feed mock arm motion back into MockCamera so closed-loop servo visibly centers the box!"""
        if self._transport != "mock":
            return 0.0, 0.0, 0.0
        st = self._arm.get_state()
        ready = np.asarray(self._arm_profile.ready_pose, dtype=np.float64)
        dq = st.q - ready
        # Approximate visual shift caused by J1 yaw and J4 pitch relative to ready pose
        p_cam, R_opt = self._kin.camera_pose(st.q)
        p_ref, R_ref = self._kin.camera_pose(ready)
        # Forward optical axis change relative to ready optical frame
        fwd_in_ref = R_ref.T @ R_opt[:, 2]
        du = -float(fwd_in_ref[0]) * 0.55
        dv = -float(fwd_in_ref[1]) * 0.55
        dp_ax = float(np.dot(p_cam - p_ref, R_ref[:, 2]))
        ds = dp_ax * 0.65
        return du, dv, ds

    def _start_initial_camera(self) -> None:
        cfg = self.app_cfg.camera
        if self._force_mock_camera or cfg.device == "mock":
            self._camera = MockCameraSource(
                width=cfg.width,
                height=cfg.height,
                fps=cfg.fps,
                arm_offset_fn=self._mock_arm_visual_offset,
            )
            self._camera.start()
            self.events.add(f"已启动虚拟测试摄像头 ({cfg.width}x{cfg.height})")
            return

        target_dev = cfg.device
        if target_dev == "auto":
            uvc_list = enumerate_uvc_devices()
            target_dev = uvc_list[0].device if uvc_list else "mock"

        if target_dev != "mock":
            try:
                cam = UVCCameraSource(
                    device=target_dev,
                    width=cfg.width,
                    height=cfg.height,
                    fps=cfg.fps,
                    pixel_format=cfg.pixel_format,
                )
                cam.start()
                self._camera = cam
                info = cam.get_info()
                self._intrinsics = CameraIntrinsics.from_hfov(
                    info["width"], info["height"], cfg.hfov_deg
                )
                self.events.add(
                    f"已打开 UVC 摄像头 {target_dev} ({info['width']}x{info['height']}@{info['fps']}fps)"
                )
                return
            except Exception as exc:
                self.events.add(f"UVC 摄像头 {target_dev} 打开失败 ({exc})，已回退到虚拟摄像头", "warn")

        self._camera = MockCameraSource(
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            arm_offset_fn=self._mock_arm_visual_offset,
        )
        self._camera.start()
        self._intrinsics = CameraIntrinsics.from_hfov(cfg.width, cfg.height, cfg.hfov_deg)
        self.events.add(f"未检测到 UVC 摄像头，已启用虚拟摄像头 ({cfg.width}x{cfg.height})")

    def start(self) -> None:
        if self._running:
            return
        self._start_initial_camera()
        self._running = True
        self._vision_thread = threading.Thread(target=self._vision_loop, name="vision-loop", daemon=True)
        self._servo_thread = threading.Thread(target=self._servo_loop, name="servo-loop", daemon=True)
        self._vision_thread.start()
        self._servo_thread.start()
        self.events.add(
            f"系统就绪 | 臂型: {self._arm_profile.display_name} | 追踪器: {self._tracker.display_name} ({self._tracker.active_backend})"
        )

    def shutdown(self) -> None:
        self._running = False
        if self._vision_thread is not None and self._vision_thread.is_alive():
            self._vision_thread.join(timeout=2.0)
        if self._servo_thread is not None and self._servo_thread.is_alive():
            self._servo_thread.join(timeout=2.0)
        if self._camera is not None:
            self._camera.stop()
        try:
            self._arm.disconnect()
        except Exception:
            pass
        try:
            self._tracker.close()
        except Exception:
            pass

    # ── Arm Configuration & Actions ──────────────────────────────────────

    def list_arm_profiles_payload(self) -> dict[str, Any]:
        devices = scan_bus_devices()
        return {
            "active_profile_id": self._arm_profile.id,
            "active_transport": self._transport,
            "active_channel": self._channel,
            "gripper_enabled": self._gripper_enabled,
            "arm_control_mode": self._arm_profile.arm_control_mode,
            "profiles": [
                {
                    "id": p.id,
                    "display_name": p.display_name,
                    "description": p.description,
                    "backend": p.backend,
                    "default_transport": p.default_transport,
                    "supported_transports": p.supported_transports,
                    "default_channel": p.default_channel,
                    "arm_control_mode": p.arm_control_mode,
                    "ready_pose": p.ready_pose,
                    "rest_pose": p.rest_pose,
                    "has_gripper": p.gripper.enabled,
                }
                for p in self.arm_profiles.values()
            ],
            "detected_devices": [
                {"transport": d.transport, "channel": d.channel, "description": d.description}
                for d in devices
            ],
        }

    def select_arm(
        self,
        profile_id: str,
        transport: str | None = None,
        channel: str | None = None,
        gripper_enabled: bool | None = None,
        arm_control_mode: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.fsm.state not in (SystemState.DISCONNECTED, SystemState.IDLE_REST):
                raise ValueError("请先点击[停止]使机械臂回到默认位并失能后，再切换机械臂型号或接口")
            if profile_id not in self.arm_profiles:
                raise KeyError(f"未知机械臂型号: {profile_id}")

            # Disconnect previous backend safely
            self._arm.disconnect()
            if self.fsm.state != SystemState.DISCONNECTED:
                self.fsm.transition(SystemState.DISCONNECTED)

            profile = self.arm_profiles[profile_id].model_copy(deep=True)
            if arm_control_mode in ("mit", "posvel"):
                profile.arm_control_mode = arm_control_mode
            new_transport = transport or profile.default_transport
            if new_transport == "mock":
                new_channel = "mock://sim"
            else:
                new_channel = channel or profile.default_channel
            new_gripper = profile.gripper.enabled if gripper_enabled is None else bool(gripper_enabled)

            self._arm_profile = profile
            self._transport = new_transport
            self._channel = new_channel
            self._gripper_enabled = new_gripper

            self._kin = self._build_kinematics(profile)
            self._ibvs = IBVSController(
                kinematics=self._kin,
                params=self._control_params,
                ready_pose=profile.ready_pose,
                servo_joint_indices=profile.servo_joint_indices,
            )
            self._safety = SafetyGuard(
                kinematics=self._kin,
                cfg=profile.safety,
                integrator_leak_hz=self._control_params.integrator_leak_hz,
                wrist_hold_pose=(profile.ready_pose[4], profile.ready_pose[5]),
                speed_scale=self._control_params.speed_scale,
                servo_joint_indices=profile.servo_joint_indices,
            )
            self._arm = create_arm_backend(profile, new_transport, gripper_enabled=new_gripper)
            self._q_ref = np.asarray(profile.rest_pose, dtype=np.float64).copy()
            self._trajectory = None
            self._rest_soft_disable_elapsed = None

            self.events.add(
                f"切换机械臂 -> {profile.display_name} | 传输: {new_transport} ({new_channel}) | 夹爪: {'开启' if new_gripper else '关闭'}"
            )
            return self.get_status_snapshot()

    def connect_arm(self) -> None:
        with self._lock:
            if self._arm.get_state().connected:
                if self.fsm.state == SystemState.DISCONNECTED:
                    self.fsm.transition(SystemState.IDLE_REST)
                return
            self._arm.connect(self._transport, self._channel)
            st = self._arm.get_state()
            self._q_ref = st.q.copy()
            self.fsm.transition(SystemState.IDLE_REST)
            self.events.add(f"已连接机械臂 {self._arm_profile.id} ({self._transport}:{self._channel})")

    def startup_arm(self) -> dict[str, Any]:
        """Button: [启动] Connect (if needed), enable motors safely, smooth stand-up to ready_pose."""
        with self._lock:
            if self.fsm.state == SystemState.DISCONNECTED:
                self.connect_arm()
            if self.fsm.state != SystemState.IDLE_REST:
                raise ValueError(f"当前状态 {self.fsm.state.value} 不支持启动立起")

            st = self._arm.get_state()
            self._q_ref = st.q.copy()
            self._safety.reset_runtime_state()
            self._ibvs.reset_filters()
            self._arm.enable()

            st_after = self._arm.get_state()
            bus_dead = (
                (not st_after.enabled)
                or (st_after.last_error is not None)
                or (st_after.feedback_age_s > max(self._arm_profile.safety.can_timeout_s * 3.0, 1.0))
            )
            if bus_dead:
                err_detail = st_after.last_error or f"反馈超时 ({st_after.feedback_age_s * 1000:.0f}ms)"
                try:
                    self._arm.disconnect()
                except Exception:
                    pass
                self.fsm.transition(SystemState.DISCONNECTED)
                msg = (
                    f"机械臂总线无响应 ({err_detail})，已重置为 DISCONNECTED；"
                    f"请检查 24V 电源、急停开关或重新插拔 USB-CAN ({self._channel})"
                )
                self.events.add(msg, "error")
                raise RuntimeError(msg)

            q_start = st_after.q.copy()
            q_ready = self._safety.clamp_trajectory_pose(
                np.asarray(self._arm_profile.ready_pose, dtype=np.float64), allow_rest=False
            )
            self._trajectory = MinJerkTrajectory(
                q_start=q_start,
                q_goal=q_ready,
                max_vel=self._control_params.startup_max_vel_rad_s,
            )
            self._traj_err_elapsed = 0.0
            self._rest_soft_disable_elapsed = None
            self.fsm.transition(SystemState.MOVING_TO_READY)
            self.events.add(
                f"启动机械臂：平滑立起至就绪位 (预计 {self._trajectory.duration:.1f}s)"
            )
            return self.get_status_snapshot()

    def stop_arm(self) -> dict[str, Any]:
        """Button: [停止] Stop tracking, smoothly return to rest_pose, then soft-disable motors."""
        with self._lock:
            if self.fsm.state in (
                SystemState.DISCONNECTED,
                SystemState.IDLE_REST,
                SystemState.MOVING_TO_REST,
            ):
                return self.get_status_snapshot()

            arm_st = self._arm.get_state()
            # If bus communication is already lost/broken, do not start a doomed trajectory;
            # cleanly disconnect so the user is never trapped bouncing back into FAULT.
            if arm_st.connected and (
                arm_st.last_error is not None
                or arm_st.feedback_age_s > max(self._arm_profile.safety.can_timeout_s * 2.0, 0.5)
            ):
                try:
                    self._arm.disconnect()
                except Exception:
                    pass
                self._trajectory = None
                self._rest_soft_disable_elapsed = None
                self.fsm.transition(SystemState.DISCONNECTED)
                self.events.add("总线通信已中断，已安全断开连接并重置为 DISCONNECTED", "warn")
                return self.get_status_snapshot()

            # Use active command reference `self._q_ref` while enabled & close to measured pose
            # so MIT holding torque stays completely continuous (no sudden gravity dip on J4/wrist).
            if arm_st.enabled and float(np.max(np.abs(self._q_ref - arm_st.q))) < 0.35:
                q_start = self._q_ref.copy()
            else:
                q_start = arm_st.q.copy()

            q_rest = self._safety.clamp_trajectory_pose(
                np.asarray(self._arm_profile.rest_pose, dtype=np.float64), allow_rest=True
            )
            self._ibvs.reset_filters()
            self._safety.reset_runtime_state()
            self._trajectory = MinJerkTrajectory(
                q_start=q_start,
                q_goal=q_rest,
                max_vel=self._control_params.stop_max_vel_rad_s,
            )
            self._traj_err_elapsed = 0.0
            self._rest_soft_disable_elapsed = None
            self.fsm.transition(SystemState.MOVING_TO_REST)
            self.events.add(
                f"停止机械臂：平滑返回默认收纳位 (预计 {self._trajectory.duration:.1f}s)"
            )
            return self.get_status_snapshot()

    def estop(self, force_disable: bool = False) -> dict[str, Any]:
        """Button: [急停] Default HOLD current pose (prevents drop with no brake); optional disable."""
        with self._lock:
            self._trajectory = None
            self._rest_soft_disable_elapsed = None
            self._ibvs.reset_filters()
            if force_disable:
                self._arm.disable()
                self.fsm.force_fault("用户执行强制失能 (电机已断力)")
                self.events.add("已执行强制失能：电机力矩已切断", "error")
            else:
                self._arm.hold_current_position()
                self._q_ref = self._arm.get_state().q.copy()
                self.fsm.force_fault("急停触发：机械臂已零速锁死当前位置 (HOLD)")
                self.events.add("急停触发：机械臂已立即零速锁位 (HOLD)", "error")
            return self.get_status_snapshot()

    def clear_fault(self) -> dict[str, Any]:
        with self._lock:
            if self.fsm.state != SystemState.FAULT:
                return self.get_status_snapshot()
            st = self._arm.get_state()
            self._rest_soft_disable_elapsed = None
            self._safety.reset_runtime_state()
            self._ibvs.reset_filters()

            # If bus feedback is stale or transport has I/O errors, tear down the broken
            # serial/CAN handle and return to DISCONNECTED (prevents instant 10ms bounce back to FAULT!)
            bus_unhealthy = st.connected and (
                st.last_error is not None
                or st.feedback_age_s > max(self._arm_profile.safety.can_timeout_s * 2.0, 0.5)
            )
            if bus_unhealthy:
                try:
                    self._arm.disconnect()
                except Exception:
                    pass
                self.fsm.transition(SystemState.DISCONNECTED)
                self.events.add(
                    "检测到机械臂总线通信异常，已断开旧连接并重置为 DISCONNECTED；"
                    "请检查 24V 供电或 USB-CAN 后点击[启动]重连",
                    "warn",
                )
                return self.get_status_snapshot()

            self._q_ref = st.q.copy()
            if not st.connected:
                self.fsm.transition(SystemState.DISCONNECTED)
            elif not st.enabled:
                self.fsm.transition(SystemState.IDLE_REST)
            else:
                self._arm.hold_current_position()
                self.fsm.transition(SystemState.READY)
            self.events.add(f"已清除故障状态 -> {self.fsm.state.value}")
            return self.get_status_snapshot()

    # ── Camera Management ────────────────────────────────────────────────

    def list_camera_devices_payload(self) -> dict[str, Any]:
        devices: list[CameraDeviceInfo] = enumerate_uvc_devices()
        devices.append(mock_device_info())
        active = self._camera.get_info() if self._camera is not None else {}
        return {
            "active": active,
            "hfov_deg": self.app_cfg.camera.hfov_deg,
            "devices": [
                {
                    "device": d.device,
                    "name": d.name,
                    "is_mock": d.is_mock,
                    "resolutions": [
                        {
                            "width": r.width,
                            "height": r.height,
                            "fps_list": r.fps_list,
                            "formats": r.formats,
                        }
                        for r in d.resolutions
                    ],
                }
                for d in devices
            ],
        }

    def configure_camera(
        self,
        device: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        hfov_deg: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            # Pause tracking safely while camera pipeline reconfigures
            if self.fsm.state in (SystemState.TRACKING, SystemState.LOST):
                self.fsm.transition(SystemState.PAUSED)
                self._ibvs.reset_filters()
                self.events.add("切换摄像头分辨率，已自动暂停追踪", "warn")

            cur_info = self._camera.get_info() if self._camera is not None else {"device": "mock"}
            target_dev = device or cur_info.get("device", "mock")
            if hfov_deg is not None:
                self.app_cfg.camera.hfov_deg = float(hfov_deg)

            want_mock = target_dev == "mock"
            is_currently_mock = isinstance(self._camera, MockCameraSource)

            if self._camera is None or want_mock != is_currently_mock:
                if self._camera is not None:
                    self._camera.stop()
                if want_mock:
                    cam: CameraSource = MockCameraSource(
                        width=width,
                        height=height,
                        fps=fps,
                        arm_offset_fn=self._mock_arm_visual_offset,
                    )
                else:
                    cam = UVCCameraSource(
                        device=target_dev,
                        width=width,
                        height=height,
                        fps=fps,
                        pixel_format=self.app_cfg.camera.pixel_format,
                    )
                cam.start()
                self._camera = cam
                act_info = cam.get_info()
                aw, ah, afps = act_info["width"], act_info["height"], act_info["fps"]
            else:
                aw, ah, afps = self._camera.configure(target_dev, width, height, fps)

            self._intrinsics = CameraIntrinsics.from_hfov(aw, ah, self.app_cfg.camera.hfov_deg)

            # Clear stale pixel-space tracker state after resolution change
            with self._tracker_lock:
                self._tracker.reset()
                self._track = _TrackSnapshot(backend_active=self._tracker.active_backend)
                self._pending_init_box_norm = None
            self._safety.clear_measurement_history()

            self.events.add(f"摄像头已切换: {target_dev} @ {aw}x{ah} ({afps}fps)")
            return self.list_camera_devices_payload()

    # ── Tracker & Target Selection ───────────────────────────────────────

    def list_trackers_payload(self) -> dict[str, Any]:
        with self._tracker_lock:
            active_id = self._tracker_id
            active_backend = self._tracker.active_backend
            active_params = self._tracker.get_params()
        return {
            "active_tracker_id": active_id,
            "active_backend": active_backend,
            "active_params": active_params,
            "trackers": [
                {
                    "id": m.id,
                    "display_name": m.display_name,
                    "description": m.description,
                    "backend_tag": m.backend_tag,
                    "params_schema": [
                        {
                            "key": p.key,
                            "label": p.label,
                            "type": p.param_type,
                            "default": p.default,
                            "min": p.min_val,
                            "max": p.max_val,
                            "step": p.step,
                        }
                        for p in m.params_schema
                    ],
                }
                for m in list_trackers()
            ],
        }

    def select_tracker(self, tracker_id: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._tracker_lock:
            prev_box = self._track.bbox_norm if self._track.has_target else None
            switched = tracker_id != self._tracker_id
            if switched:
                new_tracker = create_tracker(tracker_id, models_dir=self.models_dir)
                old_tracker = self._tracker
                self._tracker = new_tracker
                self._tracker_id = tracker_id
                try:
                    old_tracker.close()
                except Exception:
                    pass
                self.events.add(
                    f"切换追踪算法 -> {new_tracker.display_name} [{new_tracker.active_backend}]"
                )
            if params:
                self._tracker.update_params(params)
            self._track.backend_active = self._tracker.active_backend
            # Seamlessly re-lock current box only when switching tracker algorithms
            # (tweaking thresholds on the active tracker must NOT overwrite its original target template!)
            if switched and prev_box is not None:
                self._pending_init_box_norm = prev_box
        return self.list_trackers_payload()

    def select_target(self, bbox_norm: list[float]) -> dict[str, Any]:
        if len(bbox_norm) != 4:
            raise ValueError("bbox_norm must have 4 floats [x1, y1, x2, y2]")
        x1, y1, x2, y2 = [float(np.clip(v, 0.0, 1.0)) for v in bbox_norm]
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        if (x2 - x1) < 0.015 or (y2 - y1) < 0.015:
            raise ValueError("框选区域过小，请重新拖拽框选目标")

        box = (x1, y1, x2, y2)
        with self._tracker_lock:
            self._pending_init_box_norm = box
            self._track = _TrackSnapshot(
                has_target=True,
                ok=True,
                bbox_norm=box,
                confidence=1.0,
                label="Locked",
                backend_active=self._tracker.active_backend,
                timestamp_monotonic=time.monotonic(),
            )
        with self._lock:
            self._ibvs.set_reference_from_norm_box(box)
            self._safety.clear_measurement_history()
            self._lost_since = None
        self.events.add(
            f"已框选目标区域 ({(x2-x1)*100:.0f}% × {(y2-y1)*100:.0f}%)，点击[开始追踪]启动跟随"
        )
        return self.get_status_snapshot()

    def clear_target(self) -> dict[str, Any]:
        with self._lock:
            if self.fsm.state in (SystemState.TRACKING, SystemState.LOST):
                self.fsm.transition(SystemState.PAUSED)
            self._ibvs.reset_filters()
            self._safety.clear_measurement_history()
        with self._tracker_lock:
            self._tracker.reset()
            self._pending_init_box_norm = None
            self._track = _TrackSnapshot(backend_active=self._tracker.active_backend)
        self.events.add("已清除目标框")
        return self.get_status_snapshot()

    def start_tracking(self) -> dict[str, Any]:
        """Button: [开始追踪] Begin closed-loop IBVS servoing on the locked target."""
        with self._lock:
            with self._tracker_lock:
                has_target = self._track.has_target and self._track.bbox_norm is not None
                cur_box = self._track.bbox_norm
            if not has_target or cur_box is None:
                raise ValueError("请先在视频画面中框选目标后再开始追踪")
            if self.fsm.state not in (SystemState.READY, SystemState.PAUSED, SystemState.LOST):
                raise ValueError(f"请先点击[启动]使机械臂立起就绪 (当前状态: {self.fsm.state.value})")

            self._ibvs.set_reference_from_norm_box(cur_box)
            self._safety.reset_runtime_state()
            self._q_ref = self._arm.get_state().q.copy()
            self._lost_since = None
            self._lunge_blocked = False
            self._lunge_warn_msg = None
            self.fsm.transition(SystemState.TRACKING)
            self.events.add(
                f"开始追踪目标 (速度倍率 {int(round(self._control_params.speed_scale*100))}%)"
            )
            return self.get_status_snapshot()

    def pause_tracking(self) -> dict[str, Any]:
        """Button: [暂停追踪] Decelerate smoothly and hold current pose."""
        with self._lock:
            if self.fsm.state not in (SystemState.TRACKING, SystemState.LOST):
                return self.get_status_snapshot()
            self.fsm.transition(SystemState.PAUSED)
            self._lost_since = None
            self.events.add("已暂停追踪，机械臂保持当前姿态")
            return self.get_status_snapshot()

    def update_control_params(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            merged = self._control_params.model_dump()
            merged.update(patch)
            self._control_params = ControlParams.model_validate(merged)
            self._ibvs.update_params(self._control_params)
            self._safety.integrator_leak_hz = self._control_params.integrator_leak_hz
            self._safety.set_speed_scale(self._control_params.speed_scale)
            return self._control_params.model_dump()

    # ── Status & Video Streaming ─────────────────────────────────────────

    def get_latest_jpeg(self, last_seq: int = -1, timeout: float = 0.2) -> tuple[bytes | None, int]:
        with self._jpeg_cond:
            if self._latest_jpeg_seq == last_seq:
                self._jpeg_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._latest_jpeg_seq

    def get_status_snapshot(self) -> dict[str, Any]:
        arm_st: ArmTelemetryState = self._arm.get_state()
        p_cam, _ = self._kin.camera_pose(arm_st.q)
        cam_info = self._camera.get_info() if self._camera is not None else {}

        with self._tracker_lock:
            tr = _TrackSnapshot(
                has_target=self._track.has_target,
                ok=self._track.ok,
                bbox_norm=self._track.bbox_norm,
                confidence=self._track.confidence,
                inference_ms=self._track.inference_ms,
                label=self._track.label,
                backend_active=self._track.backend_active,
                seq=self._track.seq,
                timestamp_monotonic=self._track.timestamp_monotonic,
            )
            tracker_id = self._tracker_id

        caps = self.fsm.capabilities(has_target=tr.has_target)
        traj_progress = self._trajectory.progress if self._trajectory is not None else 1.0

        return {
            "state": self.fsm.state.value,
            "fault_reason": self.fsm.fault_reason,
            "capabilities": caps,
            "trajectory_progress": round(traj_progress, 3),
            "arm": {
                "profile_id": self._arm_profile.id,
                "display_name": self._arm_profile.display_name,
                "transport": self._transport,
                "channel": self._channel,
                "control_mode": self._arm_profile.arm_control_mode,
                "connected": arm_st.connected,
                "enabled": arm_st.enabled,
                "gripper_enabled": arm_st.gripper_enabled,
                "bus_hz": round(arm_st.bus_hz, 1),
                "feedback_age_ms": round(arm_st.feedback_age_s * 1000.0, 1),
                "q_rad": [round(float(v), 4) for v in arm_st.q],
                "q_deg": [round(math.degrees(float(v)), 2) for v in arm_st.q],
                "q_min_deg": [round(math.degrees(float(v)), 1) for v in self._safety.q_min],
                "q_max_deg": [round(math.degrees(float(v)), 1) for v in self._safety.q_max],
                "tau_nm": [round(float(v), 2) for v in arm_st.tau],
                "gripper_q_deg": round(math.degrees(arm_st.gripper_q), 2),
                "camera_xyz_m": [round(float(v), 3) for v in p_cam],
                "last_error": arm_st.last_error,
            },
            "camera": cam_info,
            "tracker": {
                "id": tracker_id,
                "backend_active": tr.backend_active,
                "has_target": tr.has_target,
                "ok": tr.ok,
                "bbox_norm": list(tr.bbox_norm) if tr.bbox_norm is not None else None,
                "confidence": round(tr.confidence, 3),
                "inference_ms": round(tr.inference_ms, 2),
                "vision_fps": round(self._vision_fps, 1),
                "label": tr.label,
            },
            "control": {
                "params": self._control_params.model_dump(),
                "error_u_deg": round(math.degrees(math.atan(self._last_ibvs_err[0])), 2),
                "error_v_deg": round(math.degrees(math.atan(self._last_ibvs_err[1])), 2),
                "error_scale_pct": round(self._last_ibvs_err[2] * 100.0, 2),
                "warnings": list(self._last_warnings),
            },
            "events": self.events.list_recent(25),
        }

    # ── Background Worker Loops ──────────────────────────────────────────

    def _annotate_frame(self, frame_bgr: np.ndarray, tr: _TrackSnapshot, state: SystemState) -> np.ndarray:
        if not self._draw_overlay:
            return frame_bgr
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        cx, cy = w // 2, h // 2

        # Center crosshair + deadband hint
        cross = max(12, min(w, h) // 45)
        cv2.line(vis, (cx - cross, cy), (cx + cross, cy), (180, 200, 210), 1, cv2.LINE_AA)
        cv2.line(vis, (cx, cy - cross), (cx, cy + cross), (180, 200, 210), 1, cv2.LINE_AA)

        if tr.has_target and tr.bbox_norm is not None:
            x1 = int(round(tr.bbox_norm[0] * w))
            y1 = int(round(tr.bbox_norm[1] * h))
            x2 = int(round(tr.bbox_norm[2] * w))
            y2 = int(round(tr.bbox_norm[3] * h))

            if state == SystemState.TRACKING and tr.ok:
                color = (60, 230, 110)      # Bright green = actively tracking
            elif state == SystemState.LOST or not tr.ok:
                color = (40, 165, 255)      # Amber/Orange = target lost / holding
            else:
                color = (240, 200, 60)      # Cyan-yellow = locked preview (ready/paused)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            # Corner ticks (DJI ActiveTrack aesthetic)
            tick = max(8, min(22, (x2 - x1) // 4, (y2 - y1) // 4))
            for (px, py, dx, dy) in (
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ):
                cv2.line(vis, (px, py), (px + dx * tick, py), color, 3, cv2.LINE_AA)
                cv2.line(vis, (px, py), (px, py + dy * tick), color, 3, cv2.LINE_AA)

            bcx, bcy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(vis, (bcx, bcy), 3, color, -1, cv2.LINE_AA)

            tag = f"{tr.label or 'TARGET'} {tr.confidence:.2f} | {tr.inference_ms:.1f}ms"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ty = max(th + 8, y1 - 6)
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 10, ty + 2), color, -1)
            cv2.putText(
                vis,
                tag,
                (x1 + 5, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 20, 22),
                1,
                cv2.LINE_AA,
            )

        return vis

    def _vision_loop(self) -> None:
        mjpeg_interval = 1.0 / max(self.app_cfg.server.mjpeg_fps, 5.0)
        jpeg_quality = int(np.clip(self.app_cfg.server.mjpeg_quality, 30, 95))
        last_jpeg_ts = 0.0
        frames = 0
        t_fps = time.monotonic()

        while self._running:
            cam = self._camera
            if cam is None:
                time.sleep(0.02)
                continue
            pkt = cam.get_latest_frame()
            if pkt is None or pkt.seq == self._last_processed_seq:
                time.sleep(0.004)
                continue

            self._last_processed_seq = pkt.seq
            frame = pkt.frame_bgr
            h, w = pkt.height, pkt.width
            if self._intrinsics.width != w or self._intrinsics.height != h:
                self._intrinsics = CameraIntrinsics.from_hfov(w, h, self.app_cfg.camera.hfov_deg)

            with self._tracker_lock:
                pending = self._pending_init_box_norm
                self._pending_init_box_norm = None
                if pending is not None:
                    px_box = (pending[0] * w, pending[1] * h, pending[2] * w, pending[3] * h)
                    try:
                        self._tracker.init(frame, px_box)
                        self._track = _TrackSnapshot(
                            has_target=True,
                            ok=True,
                            bbox_norm=pending,
                            confidence=1.0,
                            inference_ms=0.0,
                            label=self._tracker.tracker_id,
                            backend_active=self._tracker.active_backend,
                            seq=pkt.seq,
                            timestamp_monotonic=pkt.timestamp_monotonic,
                        )
                    except Exception as exc:
                        logger.exception("Tracker init failed: %s", exc)
                        self.events.add(f"追踪器初始化失败: {exc}", "error", dedup_s=2.0)
                elif self._track.has_target:
                    try:
                        res: TrackResult = self._tracker.update(frame)
                        norm_box = None
                        if res.bbox_xyxy is not None:
                            bx1, by1, bx2, by2 = res.bbox_xyxy
                            norm_box = (
                                float(np.clip(bx1 / w, 0.0, 1.0)),
                                float(np.clip(by1 / h, 0.0, 1.0)),
                                float(np.clip(bx2 / w, 0.0, 1.0)),
                                float(np.clip(by2 / h, 0.0, 1.0)),
                            )
                        self._track = _TrackSnapshot(
                            has_target=True,
                            ok=res.ok and norm_box is not None,
                            bbox_norm=norm_box if norm_box is not None else self._track.bbox_norm,
                            confidence=res.confidence,
                            inference_ms=res.inference_ms,
                            label=res.label,
                            backend_active=res.backend_active or self._tracker.active_backend,
                            seq=pkt.seq,
                            timestamp_monotonic=pkt.timestamp_monotonic,
                        )
                    except Exception as exc:
                        logger.exception("Tracker update error: %s", exc)
                        self._track.ok = False
                tr_copy = _TrackSnapshot(
                    has_target=self._track.has_target,
                    ok=self._track.ok,
                    bbox_norm=self._track.bbox_norm,
                    confidence=self._track.confidence,
                    inference_ms=self._track.inference_ms,
                    label=self._track.label,
                    backend_active=self._track.backend_active,
                    seq=self._track.seq,
                    timestamp_monotonic=self._track.timestamp_monotonic,
                )

            now = time.monotonic()
            frames += 1
            if now - t_fps >= 1.0:
                self._vision_fps = frames / (now - t_fps)
                frames = 0
                t_fps = now

            if (now - last_jpeg_ts) >= mjpeg_interval:
                vis = self._annotate_frame(frame, tr_copy, self.fsm.state)
                ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
                if ok_enc:
                    with self._jpeg_cond:
                        self._latest_jpeg = buf.tobytes()
                        self._latest_jpeg_seq += 1
                        self._jpeg_cond.notify_all()
                    last_jpeg_ts = now

    def _servo_loop(self) -> None:
        rate = max(float(self._control_params.servo_rate_hz), 20.0)
        dt_nom = 1.0 / rate
        prev_t = time.perf_counter()

        while self._running:
            t0 = time.perf_counter()
            dt = float(np.clip(t0 - prev_t, 1e-4, 0.05))
            prev_t = t0

            try:
                self._servo_step(dt)
            except Exception as exc:
                logger.exception("Servo loop error: %s", exc)
                self.estop(force_disable=False)

            sleep_s = dt_nom - (time.perf_counter() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    def _servo_step(self, dt: float) -> None:
        with self._lock:
            state = self.fsm.state
            if state in (SystemState.DISCONNECTED, SystemState.IDLE_REST, SystemState.FAULT):
                self._last_warnings = []
                return

            arm_st = self._arm.get_state()
            # CAN feedback watchdog (active when connected and enabled)
            if arm_st.connected and arm_st.enabled and arm_st.feedback_age_s > self._arm_profile.safety.can_timeout_s:
                self._arm.hold_current_position()
                self.fsm.force_fault(f"机械臂总线反馈超时 ({arm_st.feedback_age_s*1000:.0f}ms)")
                self.events.add("机械臂 CAN/串口反馈超时，已进入 FAULT 锁位", "error")
                return

            # Smooth trajectory modes: MOVING_TO_READY (启动) and MOVING_TO_REST (停止)
            if state in (SystemState.MOVING_TO_READY, SystemState.MOVING_TO_REST):
                # Phase 2 of MOVING_TO_REST: brief settle + smooth MIT Kp ramp-down (keeping Kd)
                # so the arm eases gently onto physical rest stops before cutting motor power.
                if state == SystemState.MOVING_TO_REST and self._rest_soft_disable_elapsed is not None:
                    self._rest_soft_disable_elapsed += dt
                    settle_s = 0.15
                    ramp_s = 0.65
                    if self._rest_soft_disable_elapsed < settle_s:
                        kp_scale = 1.0
                    else:
                        t_ramp = (self._rest_soft_disable_elapsed - settle_s) / ramp_s
                        kp_scale = float(np.clip(1.0 - t_ramp, 0.0, 1.0))

                    self._arm.set_command(self._q_ref, qd_ff=np.zeros(6), kp_scale=kp_scale)

                    if self._rest_soft_disable_elapsed >= (settle_s + ramp_s):
                        self._rest_soft_disable_elapsed = None
                        self._arm.disable()
                        self.fsm.transition(SystemState.IDLE_REST)
                        self.events.add("机械臂已安全返回默认位并软卸力失能 (IDLE_REST)")
                    return

                traj = self._trajectory
                if traj is None:
                    q_ref, qd_ref, finished = self._q_ref.copy(), np.zeros(6), True
                else:
                    q_ref, qd_ref, finished = traj.step(dt)
                self._q_ref = q_ref
                self._arm.set_command(q_ref, qd_ff=qd_ref, kp_scale=1.0)

                # Supervise following error DURING trajectory so unpowered/disabled motors fault fast
                errs = np.abs(q_ref - arm_st.q)
                worst_idx = int(np.argmax(errs))
                worst_err = float(errs[worst_idx])
                traj_tol = max(0.35, 2.0 * self._arm_profile.safety.max_following_error_rad)
                if worst_err > traj_tol:
                    self._traj_err_elapsed += dt
                    if self._traj_err_elapsed >= 0.6:
                        self._trajectory = None
                        self._arm.hold_current_position()
                        msg = (
                            f"轨迹跟随超差 (J{worst_idx + 1} 误差 {math.degrees(worst_err):.1f}°)，"
                            f"请检查机械臂供电或急停开关是否已松开"
                        )
                        self.fsm.force_fault(msg)
                        self.events.add(msg, "error")
                        return
                else:
                    self._traj_err_elapsed = 0.0

                if finished:
                    self._trajectory = None
                    self._traj_err_elapsed = 0.0
                    if state == SystemState.MOVING_TO_READY:
                        self.fsm.transition(SystemState.READY)
                        self.events.add("机械臂已就绪 (READY)，请在画面框选目标")
                    else:
                        if self._arm_profile.safety.disable_on_rest:
                            self._rest_soft_disable_elapsed = 0.0
                        else:
                            self.fsm.transition(SystemState.IDLE_REST)
                            self.events.add("机械臂已安全返回默认位 (IDLE_REST)")
                return

            # Holding modes: READY or PAUSED (never leak q_ref so gravity sag cannot cause slow droop)
            if state in (SystemState.READY, SystemState.PAUSED):
                qd_decay = self._ibvs.decay_command(dt)
                dec = self._safety.filter_servo_step(
                    self._q_ref,
                    arm_st.q,
                    qd_decay,
                    dt,
                    lock_wrist_zero=True,
                    check_following_error=True,
                    enable_anti_windup=False,
                )
                self._last_warnings = dec.warnings
                if dec.fault_reason:
                    self._arm.hold_current_position()
                    self.fsm.force_fault(dec.fault_reason)
                    self.events.add(dec.fault_reason, "error")
                    return
                self._q_ref = dec.q_ref
                self._arm.set_command(self._q_ref, qd_ff=dec.qd_cmd)
                return

            # Active tracking modes: TRACKING / LOST
            with self._tracker_lock:
                tr = _TrackSnapshot(
                    has_target=self._track.has_target,
                    ok=self._track.ok,
                    bbox_norm=self._track.bbox_norm,
                    confidence=self._track.confidence,
                    seq=self._track.seq,
                    timestamp_monotonic=self._track.timestamp_monotonic,
                )

            now_mono = time.monotonic()
            cam_age = now_mono - tr.timestamp_monotonic if tr.timestamp_monotonic > 0 else 999.0
            if cam_age > self._arm_profile.safety.camera_timeout_s:
                qd_decay = self._ibvs.decay_command(dt)
                dec = self._safety.filter_servo_step(
                    self._q_ref, arm_st.q, qd_decay, dt, enable_anti_windup=False
                )
                self._q_ref = dec.q_ref
                self._arm.set_command(self._q_ref, qd_ff=dec.qd_cmd)
                self._last_warnings = [f"视频流超时 ({cam_age:.2f}s)，暂停运动"]
                self.events.add("摄像头视频流超时，已冻结追踪动作", "warn", dedup_s=2.0)
                return

            new_meas = tr.seq != self._last_servo_track_seq
            meas_dt = (
                tr.timestamp_monotonic - self._last_servo_track_ts
                if (new_meas and self._last_servo_track_ts > 0)
                else dt
            )

            target_valid = tr.has_target and tr.ok and tr.bbox_norm is not None

            if target_valid and new_meas and tr.bbox_norm is not None:
                blocked, lunge_msg = self._safety.check_measurement(
                    tr.bbox_norm, tr.confidence, self.app_cfg.tracker.min_confidence
                )
                # Persist gate decision across 100 Hz ticks until the next camera frame arrives!
                self._lunge_blocked = blocked
                self._lunge_warn_msg = lunge_msg
                if lunge_msg:
                    self.events.add(lunge_msg, "warn", dedup_s=1.5)
                self._last_servo_track_seq = tr.seq
                self._last_servo_track_ts = tr.timestamp_monotonic
            elif not target_valid:
                self._lunge_blocked = False
                self._lunge_warn_msg = None
                # Clear stale pre-loss box history so global Re-ID elsewhere in the frame
                # is NOT permanently blocked by the single-frame center-jump anti-lunge gate.
                self._safety.clear_measurement_history()

            warn_msgs: list[str] = [self._lunge_warn_msg] if self._lunge_warn_msg else []
            # If anti-lunge triggered only on scale jump (|Δln h|), freeze axial scale without
            # hard-bouncing into LOST; only center jump / low confidence / lost enters LOST.
            scale_only_freeze = (
                self._lunge_blocked
                and self._lunge_warn_msg is not None
                and "Δln h" in self._lunge_warn_msg
            )
            hard_reject = (not target_valid) or (self._lunge_blocked and not scale_only_freeze)

            if hard_reject:
                if state == SystemState.TRACKING:
                    self.fsm.transition(SystemState.LOST)
                    self._lost_since = now_mono
                    self.events.add("目标丢失或跳变，平滑减速保持当前姿态", "warn", dedup_s=1.5)
                elif state == SystemState.LOST and self._lost_since is not None:
                    if (now_mono - self._lost_since) >= self.app_cfg.tracker.lost_timeout_s:
                        self.fsm.transition(SystemState.PAUSED)
                        self._lost_since = None
                        self.events.add("目标长时间丢失，已自动切换为暂停追踪", "warn")

                qd_decay = self._ibvs.decay_command(dt)
                dec = self._safety.filter_servo_step(
                    self._q_ref, arm_st.q, qd_decay, dt, enable_anti_windup=False
                )
                self._last_warnings = warn_msgs + dec.warnings
                if dec.fault_reason:
                    self._arm.hold_current_position()
                    self.fsm.force_fault(dec.fault_reason)
                    self.events.add(dec.fault_reason, "error")
                    return
                self._q_ref = dec.q_ref
                self._arm.set_command(self._q_ref, qd_ff=dec.qd_cmd)
                return

            # Target is valid -> if we were LOST, resume TRACKING automatically!
            if state == SystemState.LOST:
                self.fsm.transition(SystemState.TRACKING)
                self._lost_since = None
                self.events.add("目标已重新捕获，恢复视觉伺服追踪")

            assert tr.bbox_norm is not None
            ibvs_out = self._ibvs.compute(
                bbox_norm=tr.bbox_norm,
                intrinsics=self._intrinsics,
                q_meas=arm_st.q,
                dt=dt,
                new_measurement=new_meas,
                measurement_dt=meas_dt,
                freeze_scale=scale_only_freeze,
            )
            self._last_ibvs_err = (ibvs_out.e_u, ibvs_out.e_v, ibvs_out.e_s)

            dec = self._safety.filter_servo_step(
                q_ref_curr=self._q_ref,
                q_meas=arm_st.q,
                qdot_desired=ibvs_out.qdot_full,
                dt=dt,
                lock_wrist_zero=True,
                check_following_error=True,
            )
            self._last_warnings = warn_msgs + dec.warnings
            if dec.fault_reason:
                self._arm.hold_current_position()
                self.fsm.force_fault(dec.fault_reason)
                self.events.add(dec.fault_reason, "error")
                return

            self._q_ref = dec.q_ref
            self._arm.set_command(self._q_ref, qd_ff=dec.qd_cmd)
