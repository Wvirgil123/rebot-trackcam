"""Synthetic moving-target camera source for offline testing and demos.

Renders a textured scene with a distinct, high-contrast target (moves smoothly in
horizontal/vertical Lissajous + scale breathing) at any requested resolution, so
all trackers (NanoTrack, CSRT, KCF, YOLO) and IBVS can be exercised without a
physical USB camera plugged in.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable

import cv2
import numpy as np

from .base import CameraDeviceInfo, CameraSource, FramePacket, ResolutionOption

MOCK_RESOLUTIONS: list[ResolutionOption] = [
    ResolutionOption(640, 480, [30, 60], ["MOCK"]),
    ResolutionOption(1280, 720, [30, 60], ["MOCK"]),
    ResolutionOption(1920, 1080, [30], ["MOCK"]),
]


def mock_device_info() -> CameraDeviceInfo:
    return CameraDeviceInfo(
        device="mock",
        name="虚拟测试摄像头 (Synthetic Target)",
        is_mock=True,
        resolutions=list(MOCK_RESOLUTIONS),
    )


class MockCameraSource(CameraSource):
    """Generates smooth moving-target frames at configurable resolution and FPS."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        arm_offset_fn: Callable[[], tuple[float, float, float]] | None = None,
    ) -> None:
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._arm_offset_fn = arm_offset_fn

        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._seq = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self._measured_fps = 0.0
        self._t_start = time.monotonic()
        self._bg_cache: np.ndarray | None = None
        self._bg_size: tuple[int, int] = (0, 0)

    def _get_background(self, w: int, h: int) -> np.ndarray:
        if self._bg_cache is not None and self._bg_size == (w, h):
            return self._bg_cache.copy()
        bg = np.full((h, w, 3), (28, 34, 38), dtype=np.uint8)
        step = max(40, w // 16)
        for x in range(0, w, step):
            cv2.line(bg, (x, 0), (x, h), (44, 52, 56), 1)
        for y in range(0, h, step):
            cv2.line(bg, (0, y), (w, y), (44, 52, 56), 1)
        cv2.putText(
            bg,
            f"MOCK CAMERA {w}x{h} (No physical UVC detected)",
            (18, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45, w / 1800.0),
            (130, 145, 150),
            1,
            cv2.LINE_AA,
        )
        self._bg_cache = bg
        self._bg_size = (w, h)
        return bg.copy()

    def render_frame_at(self, t: float, w: int, h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Deterministic synthetic frame + target bbox (useful for unit tests)."""
        img = self._get_background(w, h)

        # Optional virtual arm feedback shifts the target in image space!
        du_arm, dv_arm, ds_arm = 0.0, 0.0, 0.0
        if self._arm_offset_fn is not None:
            try:
                du_arm, dv_arm, ds_arm = self._arm_offset_fn()
            except Exception:
                pass

        cx_norm = 0.5 + 0.20 * math.sin(0.55 * t) + du_arm
        cy_norm = 0.5 + 0.12 * math.sin(0.35 * t + 0.7) + dv_arm
        scale = max(0.55, min(1.65, 1.0 + 0.16 * math.sin(0.4 * t) + ds_arm))

        box_h = int(h * 0.24 * scale)
        box_w = int(box_h * 0.78)
        cx = int(np.clip(cx_norm * w, box_w // 2 + 8, w - box_w // 2 - 8))
        cy = int(np.clip(cy_norm * h, box_h // 2 + 8, h - box_h // 2 - 8))
        x1, y1 = cx - box_w // 2, cy - box_h // 2
        x2, y2 = cx + box_w // 2, cy + box_h // 2

        # Draw a rich high-texture target (checkerboard + concentric rings + bright orange frame)
        cv2.rectangle(img, (x1, y1), (x2, y2), (38, 108, 235), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (245, 245, 245), 2)
        inner_pad = max(6, box_w // 10)
        cv2.rectangle(
            img,
            (x1 + inner_pad, y1 + inner_pad),
            (x2 - inner_pad, y2 - inner_pad),
            (32, 48, 72),
            -1,
        )
        # Distinct asymmetric texture so template / NanoTrack / CSRT lock tightly
        cv2.circle(img, (cx, cy - box_h // 6), max(8, box_w // 5), (60, 220, 250), -1)
        cv2.rectangle(
            img,
            (cx - box_w // 4, cy + box_h // 12),
            (cx + box_w // 4, cy + box_h // 3),
            (95, 230, 140),
            -1,
        )
        cv2.line(img, (x1 + inner_pad, cy), (x2 - inner_pad, cy), (255, 255, 255), 2)
        cv2.line(img, (cx, y1 + inner_pad), (cx, y2 - inner_pad), (255, 255, 255), 2)

        return img, (x1, y1, x2, y2)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._t_start = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="mock-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def configure(self, device: str, width: int, height: int, fps: int = 30) -> tuple[int, int, int]:
        with self._lock:
            self._width = int(width)
            self._height = int(height)
            self._fps = max(5, min(60, int(fps)))
            return self._width, self._height, self._fps

    def get_latest_frame(self) -> FramePacket | None:
        with self._frame_lock:
            return self._latest

    def get_info(self) -> dict:
        with self._lock:
            return {
                "device": "mock",
                "is_mock": True,
                "connected": self._running,
                "width": self._width,
                "height": self._height,
                "fps": self._fps,
                "measured_fps": round(self._measured_fps, 1),
                "last_error": None,
            }

    def _loop(self) -> None:
        frames = 0
        t_fps = time.monotonic()
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                w, h, fps = self._width, self._height, self._fps
            now = time.monotonic()
            frame, _ = self.render_frame_at(now - self._t_start, w, h)
            self._seq += 1
            with self._frame_lock:
                self._latest = FramePacket(
                    frame_bgr=frame,
                    seq=self._seq,
                    timestamp_monotonic=now,
                    width=w,
                    height=h,
                )
            frames += 1
            if now - t_fps >= 1.0:
                self._measured_fps = frames / (now - t_fps)
                frames = 0
                t_fps = now

            sleep_s = (1.0 / fps) - (time.perf_counter() - t0)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
