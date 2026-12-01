"""Tests for pluggable tracker registry and tracking on synthetic moving frames."""

from __future__ import annotations

import pytest

from rebot_trackcam.camera import MockCameraSource
from rebot_trackcam.config import resolve_project_root
from rebot_trackcam.trackers import create_tracker, list_trackers

ROOT = resolve_project_root()


def test_tracker_registry_exposes_all_builtin_algorithms() -> None:
    ids = {m.id for m in list_trackers()}
    assert {"nanotrack_rknn", "yolo_bytetrack_rknn", "csrt", "kcf"}.issubset(ids)


@pytest.mark.parametrize("tracker_id", ["csrt", "kcf", "nanotrack_rknn", "yolo_bytetrack_rknn"])
def test_trackers_follow_synthetic_moving_target(tracker_id: str) -> None:
    cam = MockCameraSource(width=640, height=480, fps=30)
    tracker = create_tracker(tracker_id, models_dir=ROOT / "models")
    try:
        frame0, box0 = cam.render_frame_at(0.0, 640, 480)
        assert tracker.init(frame0, tuple(float(v) for v in box0))

        hits = 0
        for step in range(1, 12):
            frame, gt = cam.render_frame_at(step * 0.05, 640, 480)
            res = tracker.update(frame)
            if res.ok and res.bbox_xyxy is not None:
                # Verify center stays reasonably near ground-truth target
                tcx = 0.5 * (res.bbox_xyxy[0] + res.bbox_xyxy[2])
                tcy = 0.5 * (res.bbox_xyxy[1] + res.bbox_xyxy[3])
                gcx = 0.5 * (gt[0] + gt[2])
                gcy = 0.5 * (gt[1] + gt[3])
                if abs(tcx - gcx) < 80 and abs(tcy - gcy) < 80:
                    hits += 1
        assert hits >= 8
    finally:
        tracker.close()


def test_nanotrack_antidrift_and_global_reid() -> None:
    """NanoTrack must refuse to drift onto empty background and globally Re-ID across full frame."""
    import cv2
    import numpy as np

    W, H = 640, 360
    # Textured neutral room background (dark chair-like shapes + bright wall)
    bg = np.full((H, W, 3), 210, dtype=np.uint8)
    cv2.rectangle(bg, (30, 80), (240, 350), (45, 45, 48), -1)
    cv2.rectangle(bg, (260, 120), (420, 340), (140, 145, 150), -1)
    cv2.line(bg, (0, 60), (W, 60), (90, 90, 95), 4)

    def draw_purple_bottle(img: np.ndarray, cx: int, cy: int) -> tuple[float, float, float, float]:
        out = img.copy()
        w, h = 76, 130
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = x1 + w, y1 + h
        # Purple bottle body + white spray cap + subtle label stripes
        cv2.rectangle(out, (x1 + 8, y1 + 32), (x2 - 8, y2 - 4), (190, 110, 155), -1)
        cv2.rectangle(out, (x1 + 24, y1 + 4), (x2 - 24, y1 + 34), (240, 240, 245), -1)
        for yy in range(y1 + 48, y2 - 14, 14):
            cv2.line(out, (x1 + 16, yy), (x2 - 16, yy), (225, 195, 215), 2)
        return out, (float(x1), float(y1), float(x2), float(y2))

    tracker = create_tracker("nanotrack_rknn", models_dir=ROOT / "models")
    try:
        f_left, box_left = draw_purple_bottle(bg, 120, 180)
        assert tracker.init(f_left, box_left)
        r0 = tracker.update(f_left)
        assert r0.ok and r0.bbox_xyxy is not None

        # 1. Bottle disappears completely: must report LOST (never drift onto dark chair!)
        frozen = tracker._center_pos.copy()  # type: ignore[attr-defined]
        for _ in range(5):
            r_empty = tracker.update(bg)
            assert not r_empty.ok, f"Unexpectedly drifted onto empty background: {r_empty}"
            assert np.allclose(tracker._center_pos, frozen, atol=1e-6)  # type: ignore[attr-defined]

        # 2. Bottle reappears 400 px away on the far right: global Re-ID must re-lock!
        f_right, box_right = draw_purple_bottle(bg, 520, 200)
        reacquired = False
        for _ in range(4):
            r_reid = tracker.update(f_right)
            if r_reid.ok and r_reid.bbox_xyxy is not None:
                cx = 0.5 * (r_reid.bbox_xyxy[0] + r_reid.bbox_xyxy[2])
                cy = 0.5 * (r_reid.bbox_xyxy[1] + r_reid.bbox_xyxy[3])
                if abs(cx - 520.0) < 35.0 and abs(cy - 200.0) < 35.0:
                    reacquired = True
                    break
        assert reacquired, "Global Re-ID failed to re-lock bottle on opposite side of frame"
    finally:
        tracker.close()
