"""Exhaustive state machine transition and safety capability tests."""

from __future__ import annotations

import pytest

from rebot_trackcam.core.state_machine import StateMachine, SystemState


def test_nominal_lifecycle_transitions() -> None:
    fsm = StateMachine()
    assert fsm.state == SystemState.DISCONNECTED
    assert fsm.capabilities(has_target=True)["can_switch_arm"]
    assert not fsm.capabilities(has_target=True)["can_start_tracking"]

    fsm.transition(SystemState.IDLE_REST)
    fsm.transition(SystemState.MOVING_TO_READY)
    assert not fsm.capabilities(has_target=True)["can_switch_arm"]
    fsm.transition(SystemState.READY)
    assert fsm.capabilities(has_target=True)["can_start_tracking"]
    assert not fsm.capabilities(has_target=False)["can_start_tracking"]

    fsm.transition(SystemState.TRACKING)
    assert fsm.capabilities(has_target=True)["can_pause_tracking"]
    fsm.transition(SystemState.LOST)
    fsm.transition(SystemState.TRACKING)
    fsm.transition(SystemState.PAUSED)
    fsm.transition(SystemState.MOVING_TO_REST)
    fsm.transition(SystemState.IDLE_REST)
    assert fsm.capabilities(has_target=False)["can_switch_arm"]


def test_illegal_transitions_rejected_and_fault_always_allowed() -> None:
    fsm = StateMachine(SystemState.IDLE_REST)
    with pytest.raises(ValueError):
        fsm.transition(SystemState.TRACKING)

    fsm.force_fault("test estop")
    assert fsm.state == SystemState.FAULT
    assert fsm.fault_reason == "test estop"
    assert fsm.capabilities(has_target=True)["can_clear_fault"]
    fsm.transition(SystemState.READY)
    assert fsm.fault_reason is None
