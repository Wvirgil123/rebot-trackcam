"""Tests verifying pure-Python URDF kinematics for both B601-DM and B601-RS."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rebot_trackcam.config import load_arm_profiles, resolve_project_root
from rebot_trackcam.kinematics import URDFKinematicChain

ROOT = resolve_project_root()


@pytest.mark.parametrize("profile_id", ["rebot_b601_dm", "rebot_b601_rs"])
def test_ready_pose_faces_forward_horizontally(profile_id: str) -> None:
    profiles = load_arm_profiles(ROOT)
    prof = profiles[profile_id]
    kin = URDFKinematicChain(
        urdf_path=prof.resolve_urdf_path(ROOT),
        base_link=prof.base_link,
        camera_mount_link=prof.camera_mount_link,
        camera_xyz=prof.camera_extrinsic.xyz,
        camera_rpy=prof.camera_extrinsic.rpy,
    )
    assert kin.num_joints == 6

    q_ready = np.array(prof.ready_pose, dtype=np.float64)
    p_cam, R_opt = kin.camera_pose(q_ready)
    # Camera should be lifted above table (z > 0.35m) and positioned away from base axis
    assert p_cam[2] > 0.35
    assert math.hypot(float(p_cam[0]), float(p_cam[1])) > 0.20
    # Optical +z should point outward (allowing moderate upward desktop tilt up to ~45 deg)
    assert math.hypot(float(R_opt[0, 2]), float(R_opt[1, 2])) > 0.70
    # Optical +y (image down) should still align downward (upright horizon)
    assert R_opt[2, 1] < -0.70


@pytest.mark.parametrize("profile_id", ["rebot_b601_dm", "rebot_b601_rs"])
def test_analytic_jacobian_matches_finite_difference(profile_id: str) -> None:
    profiles = load_arm_profiles(ROOT)
    prof = profiles[profile_id]
    kin = URDFKinematicChain(
        urdf_path=prof.resolve_urdf_path(ROOT),
        base_link=prof.base_link,
        camera_mount_link=prof.camera_mount_link,
        camera_xyz=prof.camera_extrinsic.xyz,
        camera_rpy=prof.camera_extrinsic.rpy,
    )
    q0 = np.array(prof.ready_pose, dtype=np.float64) + np.array([0.2, 0.0, 0.0, 0.1, 0.0, 0.0])
    J_ana = kin.geometric_jacobian(q0)
    p0, R0 = kin.camera_pose(q0)

    eps = 1e-6
    J_num = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        qp = q0.copy()
        qm = q0.copy()
        qp[i] += eps
        qm[i] -= eps
        pp, Rp = kin.camera_pose(qp)
        pm, Rm = kin.camera_pose(qm)
        dp_opt = R0.T @ ((pp - pm) / (2 * eps))
        # Rotational velocity in optical frame: skew(omega_opt) = R0^T * (Rp - Rm)/(2*eps)
        S = R0.T @ ((Rp - Rm) / (2 * eps))
        omega_opt = np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=np.float64)
        J_num[:3, i] = dp_opt
        J_num[3:, i] = omega_opt

    assert np.allclose(J_ana, J_num, atol=1e-5)


def test_dm_and_rs_have_opposite_joint_limits_and_compatible_task_jacobian() -> None:
    profiles = load_arm_profiles(ROOT)
    dm = profiles["rebot_b601_dm"]
    rs = profiles["rebot_b601_rs"]
    kin_dm = URDFKinematicChain(
        dm.resolve_urdf_path(ROOT), camera_xyz=dm.camera_extrinsic.xyz, camera_rpy=dm.camera_extrinsic.rpy
    )
    kin_rs = URDFKinematicChain(
        rs.resolve_urdf_path(ROOT), camera_xyz=rs.camera_extrinsic.xyz, camera_rpy=rs.camera_extrinsic.rpy
    )

    assert kin_dm.q_min[1] < -2.0 and kin_dm.q_max[1] == pytest.approx(0.0)
    assert kin_rs.q_min[1] == pytest.approx(0.0) and kin_rs.q_max[1] > 2.0

    # Positive yaw task (+omega_y) at symmetric horizontal poses should produce opposite sign J1 rate
    # on DM vs RS, both turning the camera rightward in world space!
    J_dm = kin_dm.task_jacobian(np.array([0.0, -1.17, -1.20, 0.0, 0.0, 0.0]))
    J_rs = kin_rs.task_jacobian(np.array([0.0, +1.17, +1.20, 0.0, 0.0, 0.0]))
    qd_dm = kin_dm.dls_solve(J_dm, np.array([0.0, 0.0, 0.5]))
    qd_rs = kin_rs.dls_solve(J_rs, np.array([0.0, 0.0, 0.5]))
    assert qd_dm[0] * qd_rs[0] < 0.0
    assert abs(abs(qd_dm[0]) - abs(qd_rs[0])) < 0.05
