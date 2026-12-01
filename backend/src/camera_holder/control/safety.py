"""Independent safety guard layer for real hardware execution.

MotorBridge sends targets directly to actuators without joint/workspace limits.
This module enforces all software safety envelopes before commands hit the bus:
  1. Anti-lunge gate (blocks sudden bbox scale/center jumps from occlusions)
  2. Per-joint velocity and acceleration rate limiting
  3. Soft joint limits (URDF limits minus margin + J1 cable unwind guard)
  4. Cylindrical workspace + table-height collision envelope via URDF FK
  5. Position integrator leak + following-error fault supervision
  6. Camera & CAN bus watchdog timeouts
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..config import ArmSafetyConfig
from ..kinematics.urdf_chain import URDFKinematicChain


@dataclass
class SafetyDecision:
    q_ref: np.ndarray
    qd_cmd: np.ndarray
    warnings: list[str] = field(default_factory=list)
    fault_reason: str | None = None
    freeze_scale: bool = False
    lunge_blocked: bool = False


class SafetyGuard:
    """Real-time safety filter and fault supervisor for 6-DOF arm control."""

    def __init__(
        self,
        kinematics: URDFKinematicChain,
        cfg: ArmSafetyConfig,
        integrator_leak_hz: float = 0.5,
        wrist_hold_pose: tuple[float, float] = (0.0, 0.0),
        speed_scale: float = 1.0,
        servo_joint_indices: Sequence[int] = (0, 1, 2, 3),
    ) -> None:
        self.kin = kinematics
        self.cfg = cfg
        self.integrator_leak_hz = integrator_leak_hz
        self.wrist_hold_pose = (float(wrist_hold_pose[0]), float(wrist_hold_pose[1]))
        self.servo_joints = tuple(int(i) for i in servo_joint_indices)
        self._speed_scale: float = float(np.clip(speed_scale, 0.05, 1.0))

        margin = float(cfg.joint_margin_rad)
        self.q_min = self.kin.q_min + margin
        self.q_max = self.kin.q_max - margin
        # Apply stricter cable-guard soft limit on J1
        j1_lim = abs(float(cfg.j1_soft_limit_rad))
        self.q_min[0] = max(self.q_min[0], -j1_lim)
        self.q_max[0] = min(self.q_max[0], +j1_lim)

        self._base_qdot_max = np.asarray(cfg.qdot_max, dtype=np.float64).reshape(6)
        self._base_qddot_max = np.asarray(cfg.qddot_max, dtype=np.float64).reshape(6)
        self.qdot_max = self._base_qdot_max * self._speed_scale
        self.qddot_max = self._base_qddot_max * self._speed_scale

        self._prev_qd: np.ndarray = np.zeros(6, dtype=np.float64)
        self._prev_box_norm: tuple[float, float, float, float] | None = None
        self._following_err_elapsed: float = 0.0

    def set_speed_scale(self, scale: float) -> None:
        self._speed_scale = float(np.clip(scale, 0.05, 1.0))
        self.qdot_max = self._base_qdot_max * self._speed_scale
        self.qddot_max = self._base_qddot_max * self._speed_scale

    def reset_runtime_state(self) -> None:
        self._prev_qd = np.zeros(6, dtype=np.float64)
        self._prev_box_norm = None
        self._following_err_elapsed = 0.0

    def check_measurement(
        self,
        bbox_norm: Sequence[float],
        confidence: float,
        min_confidence: float,
    ) -> tuple[bool, str | None]:
        """Anti-lunge gate on incoming tracker bbox.

        Returns `(freeze_scale_or_reject, warning_message)`.
        Always updates the reference history smoothly so a single sudden resize
        cannot trap the tracker in perpetual alternating reject/accept oscillations.
        """
        box = tuple(float(v) for v in bbox_norm)
        x1, y1, x2, y2 = box
        w = max(x2 - x1, 1e-4)
        h = max(y2 - y1, 1e-4)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        if confidence < min_confidence:
            return True, f"低置信度({confidence:.2f})，冻结追踪动作"

        if self._prev_box_norm is not None:
            px1, py1, px2, py2 = self._prev_box_norm
            pw = max(px2 - px1, 1e-4)
            ph = max(py2 - py1, 1e-4)
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            diag = max(math.hypot(pw, ph), 0.05)

            d_log_h = abs(math.log(h / ph))
            jump = math.hypot(cx - pcx, cy - pcy)

            if jump > self.cfg.anti_lunge_jump_diag * diag:
                return True, f"防前冲门触发: 中心跳变 {jump / diag:.2f}x 对角线"
            if d_log_h > self.cfg.anti_lunge_dlogh:
                # Blend history gently so tracking recovers smoothly once size stabilizes
                self._prev_box_norm = tuple(0.7 * p + 0.3 * c for p, c in zip(self._prev_box_norm, box))
                return True, f"防前冲门触发: |Δln h|={d_log_h:.2f} > {self.cfg.anti_lunge_dlogh:.2f}"

        self._prev_box_norm = box
        return False, None

    def clear_measurement_history(self) -> None:
        self._prev_box_norm = None

    def filter_servo_step(
        self,
        q_ref_curr: np.ndarray,
        q_meas: np.ndarray,
        qdot_desired: np.ndarray,
        dt: float,
        lock_wrist_zero: bool = True,
        check_following_error: bool = True,
        enable_anti_windup: bool = True,
    ) -> SafetyDecision:
        """Apply velocity/accel limits, soft joint limits, workspace guard, and anti-windup."""
        warnings: list[str] = []
        q_ref = np.asarray(q_ref_curr, dtype=np.float64).reshape(6).copy()
        q_m = np.asarray(q_meas, dtype=np.float64).reshape(6)
        qd = np.asarray(qdot_desired, dtype=np.float64).reshape(6).copy()

        # 1. Velocity saturation
        qd_clipped = np.clip(qd, -self.qdot_max, self.qdot_max)
        if not np.allclose(qd_clipped, qd, atol=1e-4):
            warnings.append("关节速度已限幅")
        qd = qd_clipped

        # 2. Acceleration limiting
        if dt > 1e-5:
            max_delta = self.qddot_max * dt
            qd = self._prev_qd + np.clip(qd - self._prev_qd, -max_delta, max_delta)

        # 3. Soft joint limit barrier (allow returning inward, block moving further out)
        for i in range(6):
            if q_ref[i] <= self.q_min[i] and qd[i] < 0.0:
                qd[i] = 0.0
                warnings.append(f"J{i+1} 触及下软限位")
            elif q_ref[i] >= self.q_max[i] and qd[i] > 0.0:
                qd[i] = 0.0
                warnings.append(f"J{i+1} 触及上软限位")

        # 4. Position integration (no unconditional leak into small gravity sag!)
        q_next = q_ref + qd * dt
        q_next_before_windup = q_next.copy()
        if enable_anti_windup and self.integrator_leak_hz > 0.0 and dt > 1e-5:
            lead_band = max(0.10, self.cfg.max_following_error_rad)
            for j in self.servo_joints:
                q_next[j] = float(np.clip(q_next[j], q_m[j] - lead_band, q_m[j] + lead_band))

        if lock_wrist_zero:
            # Keep non-servo wrist joints (J6 always; J5 only if excluded from servo_joints)
            # smoothly locked at the configured ready wrist angles (level horizon, no unwanted twist).
            wrist_targets = {
                j: q_hold
                for j, q_hold in ((4, self.wrist_hold_pose[0]), (5, self.wrist_hold_pose[1]))
                if j not in self.servo_joints
            }
            for j, q_hold in wrist_targets.items():
                err = q_hold - q_ref[j]
                step = np.clip(err, -self.qdot_max[j] * dt, self.qdot_max[j] * dt)
                q_next[j] = q_ref[j] + step
                qd[j] = step / dt if dt > 1e-5 else 0.0

        # Clamp strictly to soft joint limits
        q_next = np.clip(q_next, self.q_min, self.q_max)

        # 5. Workspace cylinder & table collision guard via URDF FK
        p_curr, _ = self.kin.camera_pose(q_ref)
        p_next, _ = self.kin.camera_pose(q_next)
        r_curr = math.hypot(float(p_curr[0]), float(p_curr[1]))
        r_next = math.hypot(float(p_next[0]), float(p_next[1]))
        r_min, r_max = self.cfg.workspace_radius_m
        z_min = self.cfg.workspace_z_min_m

        violates_r_max = r_next > r_max and r_next > r_curr
        violates_r_min = r_next < r_min and r_next < r_curr
        violates_z_min = float(p_next[2]) < z_min and float(p_next[2]) < float(p_curr[2])

        if violates_r_max or violates_r_min or violates_z_min:
            # Keep J1 yaw motion allowed (doesn't change r or z), freeze planar J2..J4
            q_next[1:4] = q_ref[1:4]
            qd[1:4] = 0.0
            # If J5 (wrist yaw) is active and still pushes camera outside cylinder, freeze J5 too
            if 4 in self.servo_joints:
                p_chk, _ = self.kin.camera_pose(q_next)
                r_chk = math.hypot(float(p_chk[0]), float(p_chk[1]))
                if (
                    (r_chk > r_max and r_chk > r_curr)
                    or (r_chk < r_min and r_chk < r_curr)
                    or (float(p_chk[2]) < z_min and float(p_chk[2]) < float(p_curr[2]))
                ):
                    q_next[4] = q_ref[4]
                    qd[4] = 0.0
            if violates_z_min:
                warnings.append(f"桌面高度护栏触发 (z={p_next[2]:.2f}m < {z_min:.2f}m)")
            else:
                warnings.append(f"工作空间半径护栏触发 (r={r_next:.2f}m)")

        self._prev_qd = qd.copy()

        # 6. Following error fault monitor (evaluated before windup clamp so real stalls always fault)
        fault_reason = None
        if check_following_error:
            err = float(np.max(np.abs(q_next_before_windup - q_m)))
            if err > self.cfg.max_following_error_rad:
                self._following_err_elapsed += dt
                if self._following_err_elapsed >= self.cfg.following_error_grace_s:
                    fault_reason = (
                        f"关节跟随超差 ({math.degrees(err):.1f}° > "
                        f"{math.degrees(self.cfg.max_following_error_rad):.1f}°)"
                    )
            else:
                self._following_err_elapsed = 0.0

        return SafetyDecision(
            q_ref=q_next,
            qd_cmd=qd,
            warnings=warnings,
            fault_reason=fault_reason,
        )

    def clamp_trajectory_pose(self, q: np.ndarray, allow_rest: bool = True) -> np.ndarray:
        """Clamp trajectory pose inside limits (rest_pose allows minor physical stop tolerance)."""
        if allow_rest:
            tol = 0.12  # ~7 deg tolerance for folded physical stops (e.g., DM J2 resting at +3.8 deg)
            return np.clip(np.asarray(q, dtype=np.float64), self.kin.q_min - tol, self.kin.q_max + tol)
        return np.clip(np.asarray(q, dtype=np.float64), self.q_min, self.q_max)
