"""Registry for pluggable robot arm hardware backends."""

from __future__ import annotations

from typing import Callable, Type

from ..config import ArmProfileConfig
from .base import RobotArmBackend

_ROBOT_BACKENDS: dict[str, Type[RobotArmBackend]] = {}


def register_robot_backend(name: str) -> Callable[[Type[RobotArmBackend]], Type[RobotArmBackend]]:
    def decorator(cls: Type[RobotArmBackend]) -> Type[RobotArmBackend]:
        _ROBOT_BACKENDS[name] = cls
        return cls

    return decorator


def list_robot_backends() -> list[str]:
    return sorted(_ROBOT_BACKENDS.keys())


def create_arm_backend(
    profile: ArmProfileConfig,
    transport: str,
    gripper_enabled: bool | None = None,
) -> RobotArmBackend:
    """Instantiate the appropriate backend (uses `mock` when transport == 'mock')."""
    backend_name = "mock" if transport == "mock" else profile.backend
    if backend_name not in _ROBOT_BACKENDS:
        raise KeyError(
            f"Unknown robot backend {backend_name!r}; registered: {list_robot_backends()}"
        )
    cls = _ROBOT_BACKENDS[backend_name]
    return cls(profile=profile, gripper_enabled=gripper_enabled)
