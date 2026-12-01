"""Simulated robot arm backend for hardware-free testing and Web UI demos.

Supports any ArmProfileConfig (B601-DM, B601-RS, etc.) with realistic first-order
joint actuator dynamics so the complete IBVS + Safety + FSM loop can be verified
before connecting physical motors.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ..config import ArmProfileConfig
from .base import ArmTelemetryState, RobotArmBackend
from .registry import register_robot_backend


@register_robot_backend("mock")
class MockArmBackend(RobotArmBackend):
    """Lightweight kinematic/first-order actuator simulator."""

    def __init__(self, profile: ArmProfileConfig, gripper_enabled: bool | None = None) -> None:
        super().__init__(profile, gripper_enabled=gripper_enabled)
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        rest = np.asarray(profile.rest_pose, dtype=np.float64).reshape(6)
        self._q_cmd = rest.copy()
        self._qd_cmd = np.zeros(6, dtype=np.float64)
        self._gripper_cmd = float(profile.gripper.hold_position)
        self._kp_scale: float = 1.0
        self._state = ArmTelemetryState(
            q=rest.copy(),
            qd=np.zeros(6, dtype=np.float64),
            tau=np.zeros(6, dtype=np.float64),
            gripper_q=float(profile.gripper.hold_position),
            gripper_enabled=self.gripper_enabled,
        )

    def connect(self, transport: str, channel: str) -> None:
        if self._state.connected:
            return
        with self._lock:
            self._state.connected = True
            self._state.enabled = False
            self._state.last_rx_monotonic = time.monotonic()
            self._state.last_error = None
        self._running = True
        self._thread = threading.Thread(
            target=self._sim_loop, name=f"mock-arm-{self.profile.id}", daemon=True
        )
        self._thread.start()

    def disconnect(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._state.connected = False
            self._state.enabled = False
            self._state.bus_hz = 0.0

    def enable(self) -> None:
        with self._lock:
            if not self._state.connected:
                raise RuntimeError("Mock arm is not connected")
            self._q_cmd = self._state.q.copy()
            self._qd_cmd = np.zeros(6, dtype=np.float64)
            self._kp_scale = 1.0
            self._state.enabled = True

    def disable(self) -> None:
        with self._lock:
            self._state.enabled = False
            self._kp_scale = 1.0
            self._state.qd[:] = 0.0

    def set_command(
        self,
        q_ref: np.ndarray,
        qd_ff: np.ndarray | None = None,
        gripper_pos: float | None = None,
        kp_scale: float = 1.0,
    ) -> None:
        with self._lock:
            self._q_cmd = np.asarray(q_ref, dtype=np.float64).reshape(6).copy()
            if qd_ff is not None:
                self._qd_cmd = np.asarray(qd_ff, dtype=np.float64).reshape(6).copy()
            else:
                self._qd_cmd = np.zeros(6, dtype=np.float64)
            if gripper_pos is not None:
                self._gripper_cmd = float(gripper_pos)
            self._kp_scale = float(np.clip(kp_scale, 0.0, 1.0))

    def hold_current_position(self) -> None:
        with self._lock:
            self._q_cmd = self._state.q.copy()
            self._qd_cmd = np.zeros(6, dtype=np.float64)
            self._kp_scale = 1.0

    def get_state(self) -> ArmTelemetryState:
        with self._lock:
            return ArmTelemetryState(
                connected=self._state.connected,
                enabled=self._state.enabled,
                q=self._state.q.copy(),
                qd=self._state.qd.copy(),
                tau=self._state.tau.copy(),
                gripper_q=self._state.gripper_q,
                gripper_enabled=self.gripper_enabled,
                last_rx_monotonic=self._state.last_rx_monotonic,
                bus_hz=self._state.bus_hz,
                last_error=self._state.last_error,
            )

    def _sim_loop(self) -> None:
        rate = 200.0
        dt = 1.0 / rate
        tau_lag = 0.025  # ~25 ms actuator response time constant
        alpha = dt / (tau_lag + dt)
        ticks = 0
        t_hz = time.monotonic()

        while self._running:
            t0 = time.perf_counter()
            now = time.monotonic()
            with self._lock:
                if self._state.enabled:
                    prev_q = self._state.q.copy()
                    # First-order lag toward target position + velocity feedforward
                    q_des = self._q_cmd + self._qd_cmd * dt * 0.5
                    self._state.q += (q_des - self._state.q) * (alpha * self._kp_scale)
                    self._state.qd = (self._state.q - prev_q) / dt
                    self._state.tau = np.clip((self._q_cmd - self._state.q) * 40.0 * self._kp_scale, -15.0, 15.0)
                    self._state.gripper_q += (self._gripper_cmd - self._state.gripper_q) * (alpha * self._kp_scale)
                else:
                    self._state.qd[:] = 0.0
                    self._state.tau[:] = 0.0
                self._state.last_rx_monotonic = now
                ticks += 1
                if now - t_hz >= 1.0:
                    self._state.bus_hz = ticks / (now - t_hz)
                    ticks = 0
                    t_hz = now

            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
