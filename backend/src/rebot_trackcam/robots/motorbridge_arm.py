"""Unified MotorBridge robot arm backend supporting B601-DM, B601-RS, and future CAN arms.

Runs a dedicated single-owner bus thread (250-500 Hz) so CAN/Serial I/O never
races with FastAPI or vision threads. Supports `dm-serial`, `socketcan`, and
`dm-device` transports plus both MIT (with velocity feedforward) and POS_VEL modes.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from ..config import ArmProfileConfig, JointMotorConfig
from .base import ArmTelemetryState, RobotArmBackend
from .registry import register_robot_backend

logger = logging.getLogger(__name__)


@register_robot_backend("motorbridge")
class MotorBridgeArmBackend(RobotArmBackend):
    """Production MotorBridge driver for Damiao, RobStride, MyActuator, HighTorque."""

    def __init__(self, profile: ArmProfileConfig, gripper_enabled: bool | None = None) -> None:
        super().__init__(profile, gripper_enabled=gripper_enabled)
        self._lock = threading.Lock()
        self._running = False
        self._bus_thread: threading.Thread | None = None

        self._transport = profile.default_transport
        self._channel = profile.default_channel

        self._controllers: dict[str, Any] = {}
        self._arm_motors: list[tuple[JointMotorConfig, Any]] = []
        self._gripper_motor: Any | None = None

        self._q_cmd = np.zeros(6, dtype=np.float64)
        self._qd_cmd = np.zeros(6, dtype=np.float64)
        self._gripper_cmd = float(profile.gripper.hold_position)
        self._kp_scale: float = 1.0
        self._state = ArmTelemetryState(gripper_enabled=self.gripper_enabled)

        self._pending_enable: bool | None = None
        self._mode_configured = False

    def _make_controller(self, transport: str, channel: str) -> Any:
        from motorbridge import Controller

        if transport == "dm-serial":
            return Controller.from_dm_serial(channel, int(self.profile.serial_baud))
        if transport == "socketcan":
            return Controller(channel)
        if transport == "socketcanfd":
            return Controller.from_socketcanfd(channel)
        if transport == "dm-device":
            # channel format: "usb2canfd-dual:0" or plain device type
            if ":" in channel:
                dev_type, dm_ch = channel.split(":", 1)
            else:
                dev_type = channel or self.profile.dm_device_type
                dm_ch = self.profile.dm_channel
            return Controller.from_dm_device(dev_type, dm_channel=dm_ch)
        raise ValueError(f"Unsupported motorbridge transport: {transport!r}")

    @staticmethod
    def _add_motor(ctrl: Any, vendor: str, motor_id: int, feedback_id: int, model: str) -> Any:
        v = vendor.lower()
        if v == "damiao":
            return ctrl.add_damiao_motor(motor_id, feedback_id, model)
        if v == "robstride":
            return ctrl.add_robstride_motor(motor_id, feedback_id, model)
        if v == "myactuator":
            return ctrl.add_myactuator_motor(motor_id, feedback_id, model)
        if v == "hightorque":
            return ctrl.add_hightorque_motor(motor_id, feedback_id, model)
        raise ValueError(f"Unsupported motor vendor: {vendor!r}")

    def connect(self, transport: str, channel: str) -> None:
        if self._state.connected:
            return
        try:
            import motorbridge  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("motorbridge Python package is not installed") from exc

        self._transport = transport
        self._channel = channel
        self._controllers.clear()
        self._arm_motors.clear()
        self._gripper_motor = None
        self._mode_configured = False

        try:
            for jc in self.profile.joints:
                v = jc.vendor.lower()
                if v not in self._controllers:
                    self._controllers[v] = self._make_controller(transport, channel)
                mot = self._add_motor(
                    self._controllers[v], v, jc.motor_id, jc.feedback_id, jc.model
                )
                self._arm_motors.append((jc, mot))

            if self.gripper_enabled:
                gc = self.profile.gripper
                gv = gc.vendor.lower()
                if gv not in self._controllers:
                    self._controllers[gv] = self._make_controller(transport, channel)
                self._gripper_motor = self._add_motor(
                    self._controllers[gv], gv, gc.motor_id, gc.feedback_id, gc.model
                )

            # Perform initial feedback read so we know real joint positions before enabling
            q_init, _, _, g_init, got_any = self._read_feedback_once(request=True)
            with self._lock:
                self._q_cmd = q_init.copy()
                self._qd_cmd = np.zeros(6, dtype=np.float64)
                self._gripper_cmd = g_init if got_any else float(self.profile.gripper.hold_position)
                self._state.connected = True
                self._state.enabled = False
                self._state.q = q_init.copy()
                self._state.gripper_q = g_init
                self._state.last_rx_monotonic = time.monotonic() if got_any else 0.0
                self._state.last_error = None

            self._running = True
            self._bus_thread = threading.Thread(
                target=self._bus_loop, name=f"motorbridge-{self.profile.id}", daemon=True
            )
            self._bus_thread.start()
            logger.info(
                "Connected %s via %s (%s), gripper=%s",
                self.profile.id,
                transport,
                channel,
                self.gripper_enabled,
            )
        except Exception as exc:
            self._cleanup_handles()
            with self._lock:
                self._state.connected = False
                self._state.last_error = str(exc)
            raise

    def _cleanup_handles(self) -> None:
        for ctrl in self._controllers.values():
            try:
                ctrl.disable_all()
            except Exception:
                pass
            try:
                ctrl.shutdown()
            except Exception:
                pass
            try:
                ctrl.close()
            except Exception:
                pass
        self._controllers.clear()
        self._arm_motors.clear()
        self._gripper_motor = None

    def disconnect(self) -> None:
        self._running = False
        if self._bus_thread is not None and self._bus_thread.is_alive():
            self._bus_thread.join(timeout=3.0)
        self._bus_thread = None
        self._cleanup_handles()
        with self._lock:
            self._state.connected = False
            self._state.enabled = False
            self._state.bus_hz = 0.0

    def _configure_modes_locked_bus(self) -> None:
        from motorbridge import Mode

        target_mode = Mode.POS_VEL if self.profile.arm_control_mode == "posvel" else Mode.MIT
        all_motors = [(jc.name, jc, mot) for jc, mot in self._arm_motors]
        if self._gripper_motor is not None:
            all_motors.append((self.profile.gripper.name, self.profile.gripper, self._gripper_motor))

        # 1. Clear any latched power-on / brownout / comm-timeout faults first
        for name, _, mot in all_motors:
            try:
                mot.clear_error()
            except Exception as exc:
                logger.debug("clear_error(%s): %s", name, exc)
        time.sleep(0.05)

        # 2. Re-apply control mode on EVERY enable (handles arm power-cycle cleanly!)
        for jc, mot in self._arm_motors:
            if target_mode == Mode.POS_VEL:
                try:
                    if jc.vendor.lower() == "robstride":
                        mot.robstride_write_param_f32(0x7017, jc.vlim)
                        mot.robstride_write_param_f32(0x701F, jc.vel_kp)
                        mot.robstride_write_param_f32(0x7020, jc.vel_ki)
                        mot.robstride_write_param_f32(0x701E, jc.pos_kp)
                    elif jc.vendor.lower() == "damiao":
                        mot.write_register_f32(25, jc.vel_kp)
                        mot.write_register_f32(26, jc.vel_ki)
                        mot.write_register_f32(27, jc.pos_kp)
                        mot.write_register_f32(28, jc.pos_ki)
                except Exception as exc:
                    logger.warning("Failed writing POS_VEL params on %s: %s", jc.name, exc)
            try:
                mot.ensure_mode(target_mode, 1000)
            except Exception as exc:
                logger.warning("ensure_mode(%s) failed on %s: %s", target_mode, jc.name, exc)
            time.sleep(0.025)

        if self._gripper_motor is not None:
            try:
                self._gripper_motor.ensure_mode(Mode.MIT, 1000)
            except Exception as exc:
                logger.warning("ensure_mode(MIT) failed on gripper: %s", exc)
            time.sleep(0.025)
        self._mode_configured = True

    def enable(self) -> None:
        with self._lock:
            if not self._state.connected:
                raise RuntimeError("Arm is not connected")
            # Sync target to latest measured pose BEFORE enabling to prevent sudden jumps
            self._q_cmd = self._state.q.copy()
            self._qd_cmd = np.zeros(6, dtype=np.float64)
            self._gripper_cmd = self._state.gripper_q
            self._kp_scale = 1.0
            self._pending_enable = True

        # Wait for bus thread to finish clear_error + ensure_mode + enable_all
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._state.enabled and self._pending_enable is None:
                    return
            time.sleep(0.02)

    def disable(self) -> None:
        with self._lock:
            if not self._state.connected:
                return
            self._kp_scale = 1.0
            self._pending_enable = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._lock:
                if not self._state.enabled and self._pending_enable is None:
                    return
            time.sleep(0.02)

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

    def _read_feedback_once(
        self, request: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        if request:
            for _, mot in self._arm_motors:
                try:
                    mot.request_feedback()
                except Exception:
                    pass
            if self._gripper_motor is not None:
                try:
                    self._gripper_motor.request_feedback()
                except Exception:
                    pass

        for ctrl in self._controllers.values():
            try:
                ctrl.poll_feedback_once()
            except Exception:
                pass

        q = np.zeros(6, dtype=np.float64)
        qd = np.zeros(6, dtype=np.float64)
        tau = np.zeros(6, dtype=np.float64)
        got_any = False

        for i, (jc, mot) in enumerate(self._arm_motors):
            st = mot.get_state()
            if st is not None:
                q[i] = float(st.pos)
                qd[i] = float(st.vel)
                tau[i] = float(st.torq)
                got_any = True
            elif jc.vendor.lower() == "robstride":
                try:
                    q[i] = float(mot.robstride_get_param_f32(0x7019))
                    got_any = True
                except Exception:
                    pass

        g_q = 0.0
        if self._gripper_motor is not None:
            gst = self._gripper_motor.get_state()
            if gst is not None:
                g_q = float(gst.pos)
                got_any = True

        return q, qd, tau, g_q, got_any

    def _bus_loop(self) -> None:
        rate = max(float(self.profile.control_rate_hz), 50.0)
        dt = 1.0 / rate
        tick_count = 0
        hz_t0 = time.monotonic()
        last_err_log_t = 0.0

        while self._running:
            t0 = time.perf_counter()
            try:
                with self._lock:
                    pending = self._pending_enable
                    enabled = self._state.enabled
                    q_cmd = self._q_cmd.copy()
                    qd_cmd = self._qd_cmd.copy()
                    g_cmd = self._gripper_cmd
                    kp_scale = self._kp_scale

                if pending is True:
                    # Always clear faults & re-apply mode on every enable (handles power-cycle safely)
                    self._configure_modes_locked_bus()
                    # Re-read live pose right before enable to guarantee zero jump
                    q_now, _, _, g_now, got_any = self._read_feedback_once(request=True)
                    if got_any:
                        with self._lock:
                            self._q_cmd = q_now.copy()
                            self._qd_cmd[:] = 0.0
                            self._gripper_cmd = g_now
                            q_cmd = q_now.copy()
                            qd_cmd[:] = 0.0
                            g_cmd = g_now
                    # Enable individually + broadcast enable_all for maximum reliability across power cycles
                    for jc, mot in self._arm_motors:
                        try:
                            mot.enable()
                        except Exception as exc:
                            logger.warning("enable() failed on %s: %s", jc.name, exc)
                        time.sleep(0.01)
                    if self._gripper_motor is not None:
                        try:
                            self._gripper_motor.enable()
                        except Exception as exc:
                            logger.warning("enable() failed on gripper: %s", exc)
                        time.sleep(0.01)
                    for ctrl in self._controllers.values():
                        try:
                            ctrl.enable_all()
                        except Exception as exc:
                            logger.warning("enable_all() error: %s", exc)
                    time.sleep(0.05)
                    self._read_feedback_once(request=True)
                    codes = [
                        f"{jc.name}={getattr(mot.get_state(), 'status_code', '?')}"
                        for jc, mot in self._arm_motors
                    ]
                    logger.info("Motors enabled status_codes: %s", ", ".join(codes))
                    with self._lock:
                        self._state.enabled = True
                        self._pending_enable = None
                    enabled = True
                elif pending is False:
                    self._mode_configured = False
                    for ctrl in self._controllers.values():
                        try:
                            ctrl.disable_all()
                        except Exception as exc:
                            logger.warning("disable_all error: %s", exc)
                    with self._lock:
                        self._state.enabled = False
                        self._pending_enable = None
                    enabled = False

                if enabled:
                    use_posvel = self.profile.arm_control_mode == "posvel"
                    for i, (jc, mot) in enumerate(self._arm_motors):
                        if use_posvel:
                            mot.send_pos_vel(float(q_cmd[i]), float(jc.vlim))
                        else:
                            mot.send_mit(
                                float(q_cmd[i]),
                                float(qd_cmd[i]),
                                float(jc.kp) * kp_scale,
                                float(jc.kd),
                                0.0,
                            )
                    if self._gripper_motor is not None:
                        gc = self.profile.gripper
                        self._gripper_motor.send_mit(
                            float(g_cmd), 0.0, float(gc.kp) * kp_scale, float(gc.kd), 0.0
                        )
                    q, qd, tau, g_q, got_any = self._read_feedback_once(request=False)
                else:
                    # Poll passive feedback at ~25 Hz while disabled
                    do_req = (tick_count % max(1, int(rate / 25.0))) == 0
                    q, qd, tau, g_q, got_any = self._read_feedback_once(request=do_req)

                now_mono = time.monotonic()
                tick_count += 1
                bus_hz = None
                if now_mono - hz_t0 >= 1.0:
                    bus_hz = tick_count / (now_mono - hz_t0)
                    tick_count = 0
                    hz_t0 = now_mono

                with self._lock:
                    if got_any:
                        self._state.q = q
                        self._state.qd = qd
                        self._state.tau = tau
                        self._state.gripper_q = g_q
                        self._state.last_rx_monotonic = now_mono
                    if bus_hz is not None:
                        self._state.bus_hz = bus_hz
                    self._state.last_error = None
            except Exception as exc:
                now_err = time.monotonic()
                if now_err - last_err_log_t >= 2.0:
                    logger.error("MotorBridge bus error: %s", exc)
                    last_err_log_t = now_err
                with self._lock:
                    self._state.last_error = str(exc)
                time.sleep(0.05)

            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
