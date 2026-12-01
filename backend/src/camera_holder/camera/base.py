"""Camera abstraction and shared frame data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FramePacket:
    frame_bgr: np.ndarray
    seq: int
    timestamp_monotonic: float
    width: int
    height: int


@dataclass
class ResolutionOption:
    width: int
    height: int
    fps_list: list[int] = field(default_factory=lambda: [30])
    formats: list[str] = field(default_factory=lambda: ["MJPG"])


@dataclass
class CameraDeviceInfo:
    device: str
    name: str
    is_mock: bool = False
    resolutions: list[ResolutionOption] = field(default_factory=list)


class CameraSource(ABC):
    """Unified camera interface supporting live reconfiguration."""

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def configure(self, device: str, width: int, height: int, fps: int = 30) -> tuple[int, int, int]:
        """Switch camera device/resolution; returns actual `(width, height, fps)`."""

    @abstractmethod
    def get_latest_frame(self) -> FramePacket | None: ...

    @abstractmethod
    def get_info(self) -> dict: ...
