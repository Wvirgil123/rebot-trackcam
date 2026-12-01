"""Pluggable robot arm backend abstraction and registry."""

from .base import ArmTelemetryState, BusDeviceInfo, RobotArmBackend, scan_bus_devices
from .mock_arm import MockArmBackend
from .motorbridge_arm import MotorBridgeArmBackend
from .registry import create_arm_backend, list_robot_backends, register_robot_backend

__all__ = [
    "ArmTelemetryState",
    "BusDeviceInfo",
    "MockArmBackend",
    "MotorBridgeArmBackend",
    "RobotArmBackend",
    "create_arm_backend",
    "list_robot_backends",
    "register_robot_backend",
    "scan_bus_devices",
]
