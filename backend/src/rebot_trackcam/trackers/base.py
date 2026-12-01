"""Abstract tracker interface and dynamic parameter schema for frontend UI."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np


@dataclass
class TrackResult:
    ok: bool
    bbox_xyxy: tuple[float, float, float, float] | None
    confidence: float
    inference_ms: float
    label: str = ""
    backend_active: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrackerParamSpec:
    key: str
    label: str
    param_type: str  # "float" | "int" | "bool"
    default: Any
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None


@dataclass(frozen=True)
class TrackerMeta:
    id: str
    display_name: str
    description: str
    backend_tag: str
    params_schema: list[TrackerParamSpec] = field(default_factory=list)


class BaseTracker(ABC):
    """Plugin interface implemented by every tracking algorithm."""

    tracker_id: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    backend_tag: ClassVar[str]

    def __init__(self, models_dir: Path | None = None, **kwargs: Any) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else Path("models")
        self.active_backend: str = self.backend_tag
        self._initialized: bool = False

    @classmethod
    def meta(cls) -> TrackerMeta:
        return TrackerMeta(
            id=cls.tracker_id,
            display_name=cls.display_name,
            description=cls.description,
            backend_tag=cls.backend_tag,
            params_schema=cls.param_specs(),
        )

    @classmethod
    def param_specs(cls) -> list[TrackerParamSpec]:
        return []

    @abstractmethod
    def init(self, frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> bool:
        """Initialize tracker with an initial bounding box `[x1, y1, x2, y2]` in pixels."""

    @abstractmethod
    def update(self, frame_bgr: np.ndarray) -> TrackResult:
        """Update tracker on a new BGR frame."""

    def reset(self) -> None:
        self._initialized = False

    def close(self) -> None:
        self.reset()

    def get_params(self) -> dict[str, Any]:
        return {}

    def update_params(self, params: dict[str, Any]) -> None:
        pass
