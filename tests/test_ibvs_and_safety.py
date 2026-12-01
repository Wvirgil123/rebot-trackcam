"""Tests for IBVS visual servoing, Min-Jerk trajectories, and SafetyGuard."""

from __future__ import annotations

import math

import numpy as np

from rebot_trackcam.config import ControlParams, load_arm_profiles, resolve_project_root
from rebot_trackcam.control import CameraIntrinsics, IBVSController, MinJerkTrajectory, SafetyGuard
from rebot_trackcam.kinematics import URDFKinematicChain

ROOT = resolve_project_root()


def _make_dm_stack():
    prof = load_arm_profiles(ROOT)["rebot_b601_dm"]
    kin = URDFKinematicChain(
        prof.resolve_urdf_path(ROOT),
        camera_xyz=prof.camera_extrinsic.xyz,
        camera_rpy=prof.camera_extrinsic.rpy,
    )
    params = ControlParams()
    ibvs = IBVSController(kin, params, ready_pose=prof.ready_pose)
    safety = SafetyGuard(kin, prof.safety, integrator_leak_hz=params.integrator_leak_hz)
    return prof, kin, ibvs, safety


def test_ibvs_moves_camera_toward_target_and_keeps_distance() -> None:
    prof, kin, ibvs, safety = _make_dm_stack()
    intr = CameraIntrinsics.from_hfov(1280, 720, 78.0)
    q = np.array(prof.ready_pose, dtype=np.float64)

    # Lock reference size = 0.20 height
    ibvs.set_reference_from_norm_box([0.4, 0.4, 0.6, 0.6])
    # Target shifted right (cx=0.7) and smaller (h=0.14 -> further away, arm should move forward)
    out = ibvs.compute([0.62, 0.43, 0.78, 0.57], intr, q, dt=0.01)
    assert out.e_u > 0.0
    assert out.e_s < 0.0
    # Forward task velocity v_ax should be positive (push forward to restore distance)
    assert out.task_vec[0] > 0.0
    # Yaw command should be positive
    assert out.task_vec[2] > 0.0
    # J5 and J6 must stay zero
    assert out.qdot_full[4] == 0.0 and out.qdot_full[5] == 0.0

    # Turning off distance_keeping zeroes axial task velocity
    p2 = ibvs.params.model_copy(update={"distance_keeping": False})
    ibvs.update_params(p2)
    out_nodist = ibvs.compute([0.62, 0.43, 0.78, 0.57], intr, q, dt=0.01)
    assert out_nodist.task_vec[0] == 0.0


def test_safety_anti_lunge_gate_blocks_occlusion_scale_drop() -> None:
    _, _, _, safety = _make_dm_stack()
    blocked, msg = safety.check_measurement([0.40, 0.35, 0.60, 0.65], confidence=0.9, min_confidence=0.35)
    assert not blocked and msg is None

    # Sudden occlusion shrinks height from 0.30 -> 0.15 (|Delta ln h| = 0.69 >> 0.15)
    blocked2, msg2 = safety.check_measurement([0.40, 0.42, 0.60, 0.57], confidence=0.9, min_confidence=0.35)
    assert blocked2
    assert msg2 is not None and "防前冲" in msg2


def test_safety_soft_limits_accel_and_following_error_fault() -> None:
    prof, _, _, safety = _make_dm_stack()
    q_near_j1_max = np.array(prof.ready_pose, dtype=np.float64)
    q_near_j1_max[0] = safety.q_max[0]

    # Commanding further positive J1 velocity at upper soft limit must be blocked
    dec = safety.filter_servo_step(
        q_near_j1_max, q_near_j1_max, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dt=0.01
    )
    assert dec.qd_cmd[0] == 0.0
    assert dec.q_ref[0] <= safety.q_max[0] + 1e-9

    # Persistent following error > max_following_error_rad triggers FAULT
    q_ref = np.array(prof.ready_pose, dtype=np.float64)
    q_stuck = q_ref.copy()
    q_stuck[0] -= 0.35  # 20 deg error
    fault_triggered = False
    for _ in range(40):
        d = safety.filter_servo_step(q_ref, q_stuck, np.zeros(6), dt=0.01)
        if d.fault_reason is not None:
            fault_triggered = True
            break
    assert fault_triggered


def test_safety_holding_does_not_droop_under_gravity_sag() -> None:
    prof, _, _, safety = _make_dm_stack()
    q_ref = np.array(prof.ready_pose, dtype=np.float64)
    # Simulate 2.5 deg static gravity sag on J4 while holding stationary
    q_sagged = q_ref.copy()
    q_sagged[3] += math.radians(2.5)

    q_cur = q_ref.copy()
    for _ in range(200):
        dec = safety.filter_servo_step(
            q_cur, q_sagged, np.zeros(6), dt=0.01, lock_wrist_zero=True, enable_anti_windup=False
        )
        q_cur = dec.q_ref
    assert np.allclose(q_cur[:4], q_ref[:4], atol=1e-9)

    # Even with anti-windup enabled (TRACKING deadband), small 2.5 deg sag must NOT drift q_ref
    q_cur2 = q_ref.copy()
    for _ in range(200):
        dec = safety.filter_servo_step(
            q_cur2, q_sagged, np.zeros(6), dt=0.01, lock_wrist_zero=True, enable_anti_windup=True
        )
        q_cur2 = dec.q_ref
    assert np.allclose(q_cur2[:4], q_ref[:4], atol=1e-9)


def test_speed_scale_limits_velocity_and_ibvs_soft_starts_from_zero() -> None:
    prof, _, ibvs, safety = _make_dm_stack()
    safety.set_speed_scale(0.25)
    assert safety.qdot_max[0] == np.isclose(safety.qdot_max[0], prof.safety.qdot_max[0] * 0.25) or abs(
        safety.qdot_max[0] - prof.safety.qdot_max[0] * 0.25
    ) < 1e-6

    intr = CameraIntrinsics.from_hfov(1280, 720, 78.0)
    q = np.array(prof.ready_pose, dtype=np.float64)
    ibvs.set_reference_from_norm_box([0.4, 0.4, 0.6, 0.6])
    # First tick with large off-center box must ramp smoothly from zero (not jump to full velocity)
    out1 = ibvs.compute([0.75, 0.4, 0.95, 0.6], intr, q, dt=0.01)
    assert abs(out1.qdot_full[0]) < 0.15


def test_min_jerk_trajectory_respects_velocity_and_endpoints() -> None:
    q0 = np.zeros(6)
    q1 = np.array([0.0, -1.17, -1.20, 0.0, 0.0, 0.0])
    traj = MinJerkTrajectory(q0, q1, max_vel=0.45)
    assert traj.duration > 3.0

    max_v = 0.0
    q_cur = q0.copy()
    for _ in range(1000):
        q_cur, qd, done = traj.step(0.01)
        max_v = max(max_v, float(np.max(np.abs(qd))))
        if done:
            break
    assert max_v <= 0.451
    assert np.allclose(q_cur, q1, atol=1e-6)


def test_j5_enabled_yaw_tracking_and_j6_locked() -> None:
    prof = load_arm_profiles(ROOT)["rebot_b601_dm"]
    assert 4 in prof.servo_joint_indices and 5 not in prof.servo_joint_indices
    kin = URDFKinematicChain(
        prof.resolve_urdf_path(ROOT),
        camera_xyz=prof.camera_extrinsic.xyz,
        camera_rpy=prof.camera_extrinsic.rpy,
    )
    params = ControlParams()
    ibvs = IBVSController(
        kin,
        params,
        ready_pose=prof.ready_pose,
        servo_joint_indices=prof.servo_joint_indices,
    )
    safety = SafetyGuard(
        kin,
        prof.safety,
        integrator_leak_hz=params.integrator_leak_hz,
        wrist_hold_pose=(prof.ready_pose[4], prof.ready_pose[5]),
        servo_joint_indices=prof.servo_joint_indices,
    )
    intr = CameraIntrinsics.from_hfov(1280, 720, 78.0)
    q = np.array(prof.ready_pose, dtype=np.float64)
    ibvs.set_reference_from_norm_box([0.4, 0.4, 0.6, 0.6])

    # Target shifted right -> BOTH J1 and J5 should collaborate on yaw while J6 stays locked
    out = ibvs.compute([0.65, 0.4, 0.85, 0.6], intr, q, dt=0.05)
    assert abs(out.qdot_full[0]) > 1e-3
    assert abs(out.qdot_full[4]) > 1e-3
    assert out.qdot_full[5] == 0.0

    dec = safety.filter_servo_step(q, q, out.qdot_full, dt=0.05, lock_wrist_zero=True)
    # J5 moved away from ready_pose[4] (not overwritten back to wrist_hold_pose!), J6 stays locked
    assert abs(dec.q_ref[4] - q[4]) > 1e-4
    assert np.isclose(dec.q_ref[5], prof.ready_pose[5], atol=1e-6)
