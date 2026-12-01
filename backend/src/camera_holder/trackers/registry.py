"""Decorator-based tracker plugin registry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Type

from .base import BaseTracker, TrackerMeta

_TRACKERS: dict[str, Type[BaseTracker]] = {}


def register_tracker(cls: Type[BaseTracker]) -> Type[BaseTracker]:
    if not getattr(cls, "tracker_id", None):
        raise ValueError(f"Tracker {cls.__name__} must define class attribute `tracker_id`")
    _TRACKERS[cls.tracker_id] = cls
    return cls


def list_trackers() -> list[TrackerMeta]:
    return [cls.meta() for cls in _TRACKERS.values()]


def get_tracker_meta(tracker_id: str) -> TrackerMeta:
    if tracker_id not in _TRACKERS:
        raise KeyError(f"Unknown tracker {tracker_id!r}; available: {list(_TRACKERS)}")
    return _TRACKERS[tracker_id].meta()


def create_tracker(
    tracker_id: str,
    models_dir: Path | None = None,
    **kwargs: Any,
) -> BaseTracker:
    if tracker_id not in _TRACKERS:
        raise KeyError(f"Unknown tracker {tracker_id!r}; available: {list(_TRACKERS)}")
    return _TRACKERS[tracker_id](models_dir=models_dir, **kwargs)
