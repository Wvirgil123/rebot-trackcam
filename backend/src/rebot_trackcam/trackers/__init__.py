"""Pluggable single-object & detection-assisted tracking algorithms."""

from . import nanotrack_rknn as _nanotrack_rknn  # noqa: F401
from . import opencv_sot as _opencv_sot  # noqa: F401
from . import yolo_bytetrack as _yolo_bytetrack  # noqa: F401
from .base import BaseTracker, TrackerMeta, TrackerParamSpec, TrackResult
from .registry import create_tracker, get_tracker_meta, list_trackers, register_tracker

__all__ = [
    "BaseTracker",
    "TrackResult",
    "TrackerMeta",
    "TrackerParamSpec",
    "create_tracker",
    "get_tracker_meta",
    "list_trackers",
    "register_tracker",
]
