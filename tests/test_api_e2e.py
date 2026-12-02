"""End-to-end FastAPI test exercising arm switching, resolution switching, tracking & safety."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from rebot_trackcam.api import create_app
from rebot_trackcam.config import resolve_project_root

ROOT = resolve_project_root()


def test_full_api_workflow_with_mock_hardware() -> None:
    app = create_app(root=ROOT, force_mock_camera=True)
    with TestClient(app) as client:
        # 1. Verify status & available arm profiles (DM and RS)
        r = client.get("/api/arms/profiles")
        assert r.status_code == 200
        profile_ids = {p["id"] for p in r.json()["profiles"]}
        assert {"rebot_b601_dm", "rebot_b601_rs"}.issubset(profile_ids)

        # 2. Switch to RS and back to DM while resting
        r = client.post(
            "/api/arms/select",
            json={"profile_id": "rebot_b601_rs", "transport": "mock", "gripper_enabled": True},
        )
        assert r.status_code == 200
        assert r.json()["arm"]["profile_id"] == "rebot_b601_rs"

        r = client.post(
            "/api/arms/select",
            json={"profile_id": "rebot_b601_dm", "transport": "mock", "gripper_enabled": True},
        )
        assert r.status_code == 200
        assert r.json()["arm"]["profile_id"] == "rebot_b601_dm"

        # 3. Switch camera resolution dynamically 720p -> 480p -> 720p
        r = client.post("/api/camera/config", json={"device": "mock", "width": 640, "height": 480, "fps": 30})
        assert r.status_code == 200
        assert r.json()["active"]["width"] == 640

        r = client.post("/api/camera/config", json={"device": "mock", "width": 1280, "height": 720, "fps": 30})
        assert r.status_code == 200
        assert r.json()["active"]["width"] == 1280

        # 4. Switch tracking algorithm
        r = client.post("/api/trackers/select", json={"tracker_id": "csrt"})
        assert r.status_code == 200
        assert r.json()["active_tracker_id"] == "csrt"

        # 5. Startup arm (stand up) — verify switching arm is blocked while standing!
        # Speed up startup velocity for test speed
        client.post("/api/control/params", json={"k_yaw": 2.5})
        app.state.runtime._control_params.startup_max_vel_rad_s = 4.0
        app.state.runtime._control_params.stop_max_vel_rad_s = 4.0

        r = client.post("/api/arm/startup")
        assert r.status_code == 200
        assert r.json()["state"] == "MOVING_TO_READY"

        # Switching arm mid-air must be rejected
        r_bad = client.post("/api/arms/select", json={"profile_id": "rebot_b601_rs", "transport": "mock"})
        assert r_bad.status_code == 400

        # Wait for READY
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = client.get("/api/status").json()
            if st["state"] == "READY":
                break
            time.sleep(0.05)
        assert client.get("/api/status").json()["state"] == "READY"

        # 6. Draw target box & start tracking -> pause -> stop
        r = client.post("/api/tracking/target", json={"bbox_norm": [0.38, 0.35, 0.62, 0.65]})
        assert r.status_code == 200
        assert r.json()["tracker"]["has_target"] is True

        r = client.post("/api/tracking/start")
        assert r.status_code == 200
        assert r.json()["state"] == "TRACKING"
        time.sleep(0.25)

        # Verify JPEG snapshot renders cleanly
        snap = client.get("/api/video/snapshot.jpg")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert len(snap.content) > 2000

        # Verify WebSocket telemetry stream delivers live snapshot
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["arm"]["profile_id"] == "rebot_b601_dm"
            assert "q_deg" in msg["arm"]

        r = client.post("/api/tracking/pause")
        assert r.status_code == 200
        assert r.json()["state"] == "PAUSED"

        # E-STOP holds and transitions to FAULT, then clear_fault recovers
        r = client.post("/api/arm/estop", json={"force_disable": False})
        assert r.status_code == 200
        assert r.json()["state"] == "FAULT"

        r = client.post("/api/arm/clear_fault")
        assert r.status_code == 200
        assert r.json()["state"] == "READY"

        # Stop arm smoothly back to IDLE_REST
        r = client.post("/api/arm/stop")
        assert r.status_code == 200
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = client.get("/api/status").json()
            if st["state"] == "IDLE_REST":
                break
            time.sleep(0.05)
        assert client.get("/api/status").json()["state"] == "IDLE_REST"


def test_stop_arm_preserves_q_ref_and_soft_disables() -> None:
    """Verify stop_arm starts from active _q_ref (no gravity-sag torque drop) and ramps Kp->0."""
    import numpy as np
    from rebot_trackcam.core.pipeline import TrackCamRuntime
    from rebot_trackcam.core.state_machine import SystemState

    rt = TrackCamRuntime(root=ROOT, force_mock_camera=True)
    try:
        rt.connect_arm()
        rt._arm.enable()
        rt.fsm.transition(SystemState.READY)

        # Simulate static MIT gravity sag: active _q_ref sits 4-5 deg above measured q on J3/J4
        q_ref_hold = np.asarray(rt._arm_profile.ready_pose, dtype=np.float64)
        q_meas_sagged = q_ref_hold.copy()
        q_meas_sagged[2] += 0.07   # ~4.0 deg gravity sag on J3
        q_meas_sagged[3] -= 0.09   # ~5.2 deg gravity sag on J4
        rt._q_ref = q_ref_hold.copy()
        with rt._arm._lock:
            rt._arm._state.q = q_meas_sagged.copy()
            rt._arm._q_cmd = q_ref_hold.copy()

        rt._control_params.stop_max_vel_rad_s = 5.0
        rt.stop_arm()

        # 1. Trajectory must start at active _q_ref (zero step!), NOT sagged q_meas
        assert rt._trajectory is not None
        assert np.allclose(rt._trajectory.q_start, q_ref_hold, atol=1e-6)

        # 2. Step servo loop through trajectory + soft-disable ramp and record kp_scale
        kp_scales: list[float] = []
        orig_set_command = rt._arm.set_command

        def spy_set_command(q_ref, qd_ff=None, gripper_pos=None, kp_scale=1.0):
            kp_scales.append(float(kp_scale))
            return orig_set_command(q_ref, qd_ff=qd_ff, gripper_pos=gripper_pos, kp_scale=kp_scale)

        rt._arm.set_command = spy_set_command  # type: ignore[method-assign]

        # Advance deterministic 10 ms ticks through trajectory + 0.8s soft-disable
        for _ in range(250):
            # Keep simulated pose close to q_ref during trajectory
            with rt._arm._lock:
                rt._arm._state.q = rt._q_ref.copy()
                rt._arm._state.last_rx_monotonic = time.monotonic()
            rt._servo_step(0.01)
            if rt.fsm.state == SystemState.IDLE_REST:
                break

        assert rt.fsm.state == SystemState.IDLE_REST
        assert not rt._arm.get_state().enabled
        # Verify kp_scale stayed 1.0 during motion, then smoothly ramped down to 0.0
        assert kp_scales[0] == 1.0
        assert any(0.1 < k < 0.9 for k in kp_scales), f"expected gradual ramp, got {kp_scales[-10:]}"
        assert kp_scales[-1] == 0.0
    finally:
        rt.shutdown()


def test_clear_fault_disconnects_on_bus_timeout_without_bouncing() -> None:
    """Clearing a CAN/serial timeout fault must disconnect stale handle cleanly to DISCONNECTED."""
    from rebot_trackcam.core.pipeline import TrackCamRuntime
    from rebot_trackcam.core.state_machine import SystemState

    rt = TrackCamRuntime(root=ROOT, force_mock_camera=True)
    try:
        rt.connect_arm()
        rt._arm.enable()
        rt.fsm.transition(SystemState.READY)

        # Simulate dead/wedged serial bus (zero feedback ever received -> 999000ms)
        rt._arm._running = False  # type: ignore[attr-defined]
        if rt._arm._thread is not None:  # type: ignore[attr-defined]
            rt._arm._thread.join(timeout=1.0)  # type: ignore[attr-defined]
        with rt._arm._lock:  # type: ignore[attr-defined]
            rt._arm._state.last_rx_monotonic = 0.0  # type: ignore[attr-defined]
            rt._arm._state.last_error = "dm-serial write failed: Operation timed out"  # type: ignore[attr-defined]

        # Watchdog enters FAULT
        rt._servo_step(0.01)
        assert rt.fsm.state == SystemState.FAULT

        # Clicking clear_fault must tear down stale connection -> DISCONNECTED (not bounce to FAULT!)
        rt.clear_fault()
        assert rt.fsm.state == SystemState.DISCONNECTED
        assert not rt._arm.get_state().connected
        rt._servo_step(0.01)
        assert rt.fsm.state == SystemState.DISCONNECTED
    finally:
        rt.shutdown()
