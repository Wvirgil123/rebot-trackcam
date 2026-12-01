"""OpenCV classical CPU SOT trackers (CSRT & KCF) — zero model dependencies."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import BaseTracker, TrackResult
from .registry import register_tracker


class _MultiScaleTemplateFallback:
    """Pure-OpenCV fallback in case a minimal OpenCV wheel lacks CSRT/KCF."""

    def __init__(self) -> None:
        self._box = np.zeros(4, dtype=np.float64)
        self._tmpl: np.ndarray | None = None

    def init(self, frame: np.ndarray, rect: tuple[int, int, int, int]) -> bool:
        x, y, w, h = rect
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
        self._tmpl = gray[y0:y1, x0:x1].copy()
        self._box = np.array([x0, y0, x1 - x0, y1 - y0], dtype=np.float64)
        return self._tmpl.size > 0

    def update(self, frame: np.ndarray) -> tuple[bool, tuple[float, float, float, float]]:
        if self._tmpl is None or self._tmpl.size == 0:
            return False, (0.0, 0.0, 0.0, 0.0)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, w, h = self._box
        cx, cy = x + w * 0.5, y + h * 0.5
        pad = 0.6 * max(w, h)
        sx0 = int(max(0, cx - w * 0.5 - pad))
        sy0 = int(max(0, cy - h * 0.5 - pad))
        sx1 = int(min(gray.shape[1], cx + w * 0.5 + pad))
        sy1 = int(min(gray.shape[0], cy + h * 0.5 + pad))
        search = gray[sy0:sy1, sx0:sx1]
        if search.size == 0:
            return False, tuple(self._box)
        best, best_rect = -1.0, None
        for s in (0.92, 0.96, 1.0, 1.04, 1.08):
            tw, th = int(round(w * s)), int(round(h * s))
            if tw < 8 or th < 8 or tw > search.shape[1] or th > search.shape[0]:
                continue
            tm = cv2.resize(self._tmpl, (tw, th))
            res = cv2.matchTemplate(search, tm, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best:
                best = mx
                best_rect = (float(sx0 + loc[0]), float(sy0 + loc[1]), float(tw), float(th))
        if best_rect is None or best < 0.30:
            return False, tuple(self._box)
        self._box = np.array(best_rect, dtype=np.float64)
        return True, best_rect


def create_cv_sot(kind: str) -> Any:
    """Instantiate CSRT or KCF across OpenCV 4.x / legacy namespaces safely."""
    name = "TrackerCSRT_create" if kind == "csrt" else "TrackerKCF_create"
    if hasattr(cv2, name):
        return getattr(cv2, name)()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, name):
        return getattr(cv2.legacy, name)()
    if kind == "csrt" and hasattr(cv2, "TrackerMIL_create"):
        return cv2.TrackerMIL_create()
    return _MultiScaleTemplateFallback()


class _OpenCVSOTBase(BaseTracker):
    _cv_kind: str = "csrt"
    _max_track_width: int = 640

    def __init__(self, models_dir: Path | None = None, **kwargs: Any) -> None:
        super().__init__(models_dir=models_dir, **kwargs)
        self._tracker: Any = None
        self._last_box: tuple[float, float, float, float] | None = None
        self._scale: float = 1.0

    def _prepare_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        if w > self._max_track_width:
            scale = self._max_track_width / float(w)
            resized = cv2.resize(
                frame_bgr,
                (self._max_track_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_LINEAR,
            )
            return resized, scale
        return frame_bgr, 1.0

    def init(self, frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> bool:
        small, scale = self._prepare_frame(frame_bgr)
        self._scale = scale
        x1, y1, x2, y2 = [float(v) * scale for v in bbox_xyxy]
        w = max(8, int(round(x2 - x1)))
        h = max(8, int(round(y2 - y1)))
        self._tracker = create_cv_sot(self._cv_kind)
        self._tracker.init(small, (int(round(x1)), int(round(y1)), w, h))
        self._last_box = tuple(float(v) for v in bbox_xyxy)
        self._initialized = True
        return True

    def update(self, frame_bgr: np.ndarray) -> TrackResult:
        t0 = time.perf_counter()
        if not self._initialized or self._tracker is None:
            return TrackResult(False, None, 0.0, 0.0, label=self._cv_kind.upper(), backend_active="OpenCV CPU")
        small, scale = self._prepare_frame(frame_bgr)
        ok, rect = self._tracker.update(small)
        ms = (time.perf_counter() - t0) * 1000.0
        if not ok:
            return TrackResult(False, self._last_box, 0.0, ms, label=self._cv_kind.upper(), backend_active="OpenCV CPU")
        inv = 1.0 / max(scale, 1e-6)
        x, y, w, h = [float(v) * inv for v in rect]
        if w < 4.0 or h < 4.0:
            return TrackResult(False, self._last_box, 0.0, ms, label=self._cv_kind.upper(), backend_active="OpenCV CPU")
        self._last_box = (x, y, x + w, y + h)
        return TrackResult(
            ok=True,
            bbox_xyxy=self._last_box,
            confidence=0.85,
            inference_ms=ms,
            label=self._cv_kind.upper(),
            backend_active="OpenCV CPU",
        )


@register_tracker
class CSRTTracker(_OpenCVSOTBase):
    tracker_id = "csrt"
    display_name = "OpenCV CSRT (CPU 高精度)"
    description = "经典判别相关滤波追踪器，尺度自适应好、零模型依赖，适合作为高精度 CPU 基线"
    backend_tag = "OpenCV CPU"
    _cv_kind = "csrt"


@register_tracker
class KCFTracker(_OpenCVSOTBase):
    tracker_id = "kcf"
    display_name = "OpenCV KCF (CPU 高速)"
    description = "高速核相关滤波追踪器，CPU 占用极低、零模型依赖（注：对剧烈尺度变化较弱）"
    backend_tag = "OpenCV CPU"
    _cv_kind = "kcf"
