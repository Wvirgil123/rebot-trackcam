"""Explicit Finite State Machine (FSM) for safe arm and tracking transitions."""

from __future__ import annotations

import threading
import time
from enum import Enum


class SystemState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    IDLE_REST = "IDLE_REST"
    MOVING_TO_READY = "MOVING_TO_READY"
    READY = "READY"
    TRACKING = "TRACKING"
    PAUSED = "PAUSED"
    LOST = "LOST"
    MOVING_TO_REST = "MOVING_TO_REST"
    FAULT = "FAULT"


_ALLOWED_TRANSITIONS: dict[SystemState, set[SystemState]] = {
    SystemState.DISCONNECTED: {
        SystemState.IDLE_REST,
        SystemState.FAULT,
    },
    SystemState.IDLE_REST: {
        SystemState.DISCONNECTED,
        SystemState.MOVING_TO_READY,
        SystemState.READY,
        SystemState.FAULT,
    },
    SystemState.MOVING_TO_READY: {
        SystemState.READY,
        SystemState.MOVING_TO_REST,
        SystemState.FAULT,
    },
    SystemState.READY: {
        SystemState.TRACKING,
        SystemState.MOVING_TO_REST,
        SystemState.FAULT,
    },
    SystemState.TRACKING: {
        SystemState.PAUSED,
        SystemState.LOST,
        SystemState.READY,
        SystemState.MOVING_TO_REST,
        SystemState.FAULT,
    },
    SystemState.PAUSED: {
        SystemState.TRACKING,
        SystemState.READY,
        SystemState.MOVING_TO_REST,
        SystemState.FAULT,
    },
    SystemState.LOST: {
        SystemState.TRACKING,
        SystemState.PAUSED,
        SystemState.MOVING_TO_REST,
        SystemState.FAULT,
    },
    SystemState.MOVING_TO_REST: {
        SystemState.IDLE_REST,
        SystemState.FAULT,
    },
    SystemState.FAULT: {
        SystemState.READY,
        SystemState.MOVING_TO_REST,
        SystemState.IDLE_REST,
        SystemState.DISCONNECTED,
    },
}


class StateMachine:
    """Thread-safe FSM enforcing legal transitions for arm control."""

    def __init__(self, initial: SystemState = SystemState.DISCONNECTED) -> None:
        self._lock = threading.RLock()
        self._state = initial
        self._fault_reason: str | None = None
        self._entered_at = time.monotonic()

    @property
    def state(self) -> SystemState:
        with self._lock:
            return self._state

    @property
    def fault_reason(self) -> str | None:
        with self._lock:
            return self._fault_reason

    @property
    def time_in_state_s(self) -> float:
        with self._lock:
            return max(0.0, time.monotonic() - self._entered_at)

    def can_transition(self, target: SystemState) -> bool:
        with self._lock:
            if target == self._state:
                return True
            return target in _ALLOWED_TRANSITIONS.get(self._state, set())

    def transition(self, target: SystemState, reason: str | None = None) -> SystemState:
        with self._lock:
            if target == self._state:
                if target == SystemState.FAULT and reason:
                    self._fault_reason = reason
                return self._state
            allowed = _ALLOWED_TRANSITIONS.get(self._state, set())
            if target not in allowed:
                raise ValueError(
                    f"Illegal state transition: {self._state.value} -> {target.value}"
                )
            self._state = target
            self._entered_at = time.monotonic()
            if target == SystemState.FAULT:
                self._fault_reason = reason or "未知故障"
            else:
                self._fault_reason = None
            return self._state

    def force_fault(self, reason: str) -> None:
        with self._lock:
            self._state = SystemState.FAULT
            self._fault_reason = reason
            self._entered_at = time.monotonic()

    def capabilities(self, has_target: bool) -> dict[str, bool]:
        """Button enablement flags consumed directly by the Web frontend."""
        s = self.state
        return {
            "can_switch_arm": s in (SystemState.DISCONNECTED, SystemState.IDLE_REST),
            "can_startup": s in (SystemState.DISCONNECTED, SystemState.IDLE_REST),
            "can_stop": s in (
                SystemState.MOVING_TO_READY,
                SystemState.READY,
                SystemState.TRACKING,
                SystemState.PAUSED,
                SystemState.LOST,
                SystemState.FAULT,
            ),
            "can_start_tracking": has_target and s in (SystemState.READY, SystemState.PAUSED, SystemState.LOST),
            "can_pause_tracking": s in (SystemState.TRACKING, SystemState.LOST),
            "can_clear_fault": s == SystemState.FAULT,
            "can_select_target": s != SystemState.MOVING_TO_REST,
        }
