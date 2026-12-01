"""3-channel Image-Based Visual Servoing (IBVS) controller.

Ported from the verified Isaac Sim prototype (`sim/isaac/track_loop.py`) and
extended for dynamic camera resolutions, selectable distance keeping, nullspace
posture stabilization, and real-hardware velocity feedforward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import ControlParams
from ..kinematics.urdf_chain import URDFKinematicChain


def deadband(x: float, threshold: float) -> float:
    if abs(x) <= threshold:
        return 0.0
    return x - math.copysign(threshold, x)


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float = 78.0) -> "CameraIntrinsics":
        w = max(int(width), 1)
        h = max(int(height), 1)
        half_rad = math.radians(max(min(hfov_deg, 150.0), 20.0)) * 0.5
        fx = (w * 0.5) / math.tan(half_rad)
        return cls(width=w, height=h, fx=fx, fy=fx, cx=w * 0.5, cy=h * 0.5)


class AlphaBetaFilter:
    """Constant-velocity alpha-beta estimator for a single scalar."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.06) -> None:
        self.alpha = alpha
        self.beta = beta
        self.x = 0.0
        self.v = 0.0
        self.initialized = False

    def reset(self) -> None:
        self.x = 0.0
        self.v = 0.0
        self.initialized = False

    def configure(self, alpha: float, beta: float) -> None:
        self.alpha = alpha
        self.beta = beta

    def update(self, z: float, dt: float) -> None:
        if not self.initialized or dt <= 1e-5:
            self.x = z
            self.v = 0.0
            self.initialized = True
            return
        x_pred = self.x + self.v * dt
        residual = z - x_pred
        self.x = x_pred + self.alpha * residual
        self.v = self.v + (self.beta / dt) * residual


@dataclass
class IBVSOutput:
    qdot_full: np.ndarray      # 6-element joint velocity command (rad/s)
    e_u: float                 # normalized horizontal bearing error
    e_v: float                 # normalized vertical bearing error
    e_s: float                 # log-scale error ln(h / h_ref)
    task_vec: np.ndarray       # [v_ax, omega_pitch, omega_yaw]


class IBVSController:
    """3-channel IBVS controller (axial scale, pitch, yaw) on J1..J4 with J5=J6=0."""

    def __init__(
        self,
        kinematics: URDFKinematicChain,
        params: ControlParams,
        ready_pose: Sequence[float],
        servo_joint_indices: Sequence[int] = (0, 1, 2, 3),
    ) -> None:
        self.kin = kinematics
        self.params = params.model_copy()
        self.ready_pose = np.asarray(ready_pose, dtype=np.float64).reshape(6)
        self.servo_joints = tuple(int(i) for i in servo_joint_indices)

        self.ab_u = AlphaBetaFilter(params.ab_alpha, params.ab_beta)
        self.ab_v = AlphaBetaFilter(params.ab_alpha, params.ab_beta)
        self.ab_s = AlphaBetaFilter(params.ab_alpha, params.ab_beta)

        # Target reference in normalized coordinates so resolution changes are safe
        self.u_ref_norm: float = 0.5
        self.v_ref_norm: float = 0.5
        self.h_ref_norm: float = 0.25
        self._has_reference: bool = False

        self._q_last_meas: np.ndarray | None = None
        self._qd_meas_filt: np.ndarray = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._qdot_cmd_filt: np.ndarray = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._ff_beta_u: float = 0.0
        self._ff_beta_v: float = 0.0
        self._ff_z_dot: float = 0.0

    def update_params(self, params: ControlParams) -> None:
        self.params = params.model_copy()
        self.ab_u.configure(params.ab_alpha, params.ab_beta)
        self.ab_v.configure(params.ab_alpha, params.ab_beta)
        self.ab_s.configure(params.ab_alpha, params.ab_beta)

    def reset_filters(self) -> None:
        self.ab_u.reset()
        self.ab_v.reset()
        self.ab_s.reset()
        self._q_last_meas = None
        self._qd_meas_filt = np.zeros(len(self.servo_joints), dtype=np.float64)
        # Always soft-start velocity filter from zero to eliminate startup jerk
        self._qdot_cmd_filt = np.zeros(len(self.servo_joints), dtype=np.float64)
        self._ff_beta_u = 0.0
        self._ff_beta_v = 0.0
        self._ff_z_dot = 0.0

    def set_reference_from_norm_box(self, bbox_norm: Sequence[float]) -> None:
        """Lock reference box size (and anchor) from normalized [x1, y1, x2, y2]."""
        x1, y1, x2, y2 = [float(v) for v in bbox_norm]
        h_norm = max(y2 - y1, 0.02)
        self.h_ref_norm = h_norm
        if self.params.target_anchor == "initial_box":
            self.u_ref_norm = 0.5 * (x1 + x2)
            self.v_ref_norm = 0.5 * (y1 + y2)
        else:
            self.u_ref_norm = 0.5
            self.v_ref_norm = 0.5
        self._has_reference = True
        self.reset_filters()

    def decay_command(self, dt: float) -> np.ndarray:
        """Smoothly decay joint velocity command to zero when paused or target lost."""
        qdot_full = np.zeros(self.kin.num_joints, dtype=np.float64)
        tau = max(self.params.cmd_tau_s, 1e-3)
        alpha = dt / (tau + dt)
        self._qdot_cmd_filt += (0.0 - self._qdot_cmd_filt) * alpha
        if float(np.max(np.abs(self._qdot_cmd_filt))) < 1e-3:
            self._qdot_cmd_filt[:] = 0.0
        for idx, j in enumerate(self.servo_joints):
            qdot_full[j] = self._qdot_cmd_filt[idx]
        return qdot_full

    def compute(
        self,
        bbox_norm: Sequence[float],
        intrinsics: CameraIntrinsics,
        q_meas: np.ndarray,
        dt: float,
        new_measurement: bool = True,
        measurement_dt: float | None = None,
        freeze_scale: bool = False,
    ) -> IBVSOutput:
        """Compute 6-DOF joint velocities from a normalized bbox and current joint angles."""
        q6 = np.asarray(q_meas, dtype=np.float64).reshape(6)
        x1, y1, x2, y2 = [float(v) for v in bbox_norm]
        uc = 0.5 * (x1 + x2) * intrinsics.width
        vc = 0.5 * (y1 + y2) * intrinsics.height
        h_norm = max(y2 - y1, 1e-3)

        u_ref_px = self.u_ref_norm * intrinsics.width
        v_ref_px = self.v_ref_norm * intrinsics.height

        e_u = (uc - u_ref_px) / intrinsics.fx
        e_v = (vc - v_ref_px) / intrinsics.fy
        e_s = math.log(h_norm / max(self.h_ref_norm, 1e-3))

        J = self.kin.task_jacobian(q6, joints=self.servo_joints)
        q_sub = np.array([q6[j] for j in self.servo_joints], dtype=np.float64)

        if new_measurement:
            m_dt = measurement_dt if (measurement_dt is not None and measurement_dt > 1e-4) else dt
            m_dt = float(np.clip(m_dt, 0.005, 0.25))
            self.ab_u.update(e_u, m_dt)
            self.ab_v.update(e_v, m_dt)
            self.ab_s.update(e_s, m_dt)

            # Frame-aligned self-motion velocity: compute over the EXACT same interval m_dt
            # as ab_u.v/ab_v.v so 100Hz ticks between 15-30fps frames never inject positive feedback!
            if self._q_last_meas is not None:
                qd_frame = (q_sub - self._q_last_meas) / m_dt
                self._qd_meas_filt = 0.5 * self._qd_meas_filt + 0.5 * qd_frame
            self._q_last_meas = q_sub.copy()
            omega_meas = J[1:, :] @ self._qd_meas_filt

            ff = self.params.ff_gain
            self._ff_beta_u = float(np.clip(ff * (self.ab_u.v + float(omega_meas[1])), -0.8, 0.8))
            self._ff_beta_v = float(np.clip(ff * (self.ab_v.v - float(omega_meas[0])), -0.6, 0.6))
            self._ff_z_dot = (
                float(np.clip(ff * (-self.params.z_nom_m * self.ab_s.v), -0.25, 0.25))
                if (self.params.distance_keeping and not freeze_scale)
                else 0.0
            )

        ff_active = self.params.ff_gain > 1e-4
        beta_dot_u = self._ff_beta_u if ff_active else 0.0
        beta_dot_v = self._ff_beta_v if ff_active else 0.0
        z_dot = self._ff_z_dot if (ff_active and self.params.distance_keeping and not freeze_scale) else 0.0

        pred = self.params.pred_s
        u_pred = self.ab_u.x + self.ab_u.v * pred
        v_pred = self.ab_v.x + self.ab_v.v * pred
        s_pred = self.ab_s.x + self.ab_s.v * pred

        db_ang = math.tan(math.radians(self.params.deadband_deg))
        eu_ctrl = deadband(u_pred, db_ang)
        ev_ctrl = deadband(v_pred, db_ang)
        es_ctrl = deadband(s_pred, self.params.deadband_scale)

        if self.params.distance_keeping and not freeze_scale:
            v_ax = self.params.k_scale * (-es_ctrl) + z_dot
        else:
            v_ax = 0.0

        task = np.array(
            [
                v_ax,
                -self.params.k_pitch * math.atan(ev_ctrl) - beta_dot_v,
                +self.params.k_yaw * math.atan(eu_ctrl) + beta_dot_u,
            ],
            dtype=np.float64,
        )

        # Gentle nullspace posture centering toward ready_pose (keeps elbow out of singularities)
        q_ready_sub = np.array([self.ready_pose[j] for j in self.servo_joints], dtype=np.float64)
        qdot_null = self.params.nullspace_gain * (q_ready_sub - q_sub)
        qdot_sub = self.kin.dls_solve(J, task, lam=self.params.dls_lambda, qdot_null=qdot_null)

        tau = self.params.cmd_tau_s
        if tau > 1e-5:
            alpha = dt / (tau + dt)
            self._qdot_cmd_filt += (qdot_sub - self._qdot_cmd_filt) * alpha
        else:
            self._qdot_cmd_filt = qdot_sub.copy()

        qdot_full = np.zeros(self.kin.num_joints, dtype=np.float64)
        for idx, j in enumerate(self.servo_joints):
            qdot_full[j] = self._qdot_cmd_filt[idx]

        return IBVSOutput(
            qdot_full=qdot_full,
            e_u=e_u,
            e_v=e_v,
            e_s=e_s,
            task_vec=task,
        )
