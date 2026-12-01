"""YOLOv8n (RKNN NPU / ONNX CPU) + lightweight ByteTrack target-locking tracker.

Designed for strong occlusion recovery on persons and common COCO objects:
  - User draws a bounding box -> binds to the best-matching YOLO detection's
    track ID, class ID, and HSV appearance histogram.
  - Maintains multi-object ByteTrack associations across frames (high-score +
    low-score two-stage IoU matching with constant-velocity box prediction).
  - If the locked target is temporarily occluded and receives a new ID upon
    reappearance, automatically re-acquires via class + HSV histogram similarity
    + motion gating.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import BaseTracker, TrackerParamSpec, TrackResult
from .registry import register_tracker

logger = logging.getLogger(__name__)

COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def _greedy_match(iou_mat: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    n_a, n_b = iou_mat.shape
    matches: list[tuple[int, int]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    if n_a > 0 and n_b > 0:
        flat_order = np.argsort(-iou_mat, axis=None)
        for flat_idx in flat_order:
            i, j = divmod(int(flat_idx), n_b)
            if iou_mat[i, j] < thresh:
                break
            if i not in used_a and j not in used_b:
                matches.append((i, j))
                used_a.add(i)
                used_b.add(j)
    unmatched_a = [i for i in range(n_a) if i not in used_a]
    unmatched_b = [j for j in range(n_b) if j not in used_b]
    return matches, unmatched_a, unmatched_b


def _compute_hsv_hist(frame_bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    h_img, w_img = frame_bgr.shape[:2]
    x1 = int(max(0, min(w_img - 1, round(float(box[0])))))
    y1 = int(max(0, min(h_img - 1, round(float(box[1])))))
    x2 = int(max(x1 + 1, min(w_img, round(float(box[2])))))
    y2 = int(max(y1 + 1, min(h_img, round(float(box[3])))))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = _iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return keep


@dataclass
class _ByteTrack:
    track_id: int
    box: np.ndarray  # [x1, y1, x2, y2]
    vel: np.ndarray  # [vx1, vy1, vx2, vy2]
    class_id: int
    score: float
    missed: int = 0

    def predict(self) -> np.ndarray:
        self.box = self.box + self.vel * 0.85
        return self.box

    def update(self, new_box: np.ndarray, score: float, class_id: int) -> None:
        self.vel = 0.6 * self.vel + 0.4 * (new_box - self.box)
        self.box = new_box.copy()
        self.score = score
        self.class_id = class_id
        self.missed = 0


class _SimpleByteTracker:
    """Two-stage high/low-confidence ByteTrack association engine."""

    def __init__(self, high_thresh: float = 0.45, low_thresh: float = 0.15, max_missed: int = 25) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: list[_ByteTrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self.tracks.clear()

    def update(self, dets: np.ndarray) -> list[_ByteTrack]:
        """Update with `dets` shaped `(N, 6)` = `[x1, y1, x2, y2, score, class_id]`."""
        for tr in self.tracks:
            tr.predict()

        if len(dets) == 0:
            for tr in self.tracks:
                tr.missed += 1
            self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
            return [t for t in self.tracks if t.missed == 0]

        high_mask = dets[:, 4] >= self.high_thresh
        low_mask = (dets[:, 4] >= self.low_thresh) & (~high_mask)
        high_dets = dets[high_mask]
        low_dets = dets[low_mask]

        # Stage 1: match all tracks with high-confidence detections
        tr_boxes = np.array([t.box for t in self.tracks], dtype=np.float64) if self.tracks else np.zeros((0, 4))
        matches1, unm_tr1, unm_det1 = _greedy_match(_iou_matrix(tr_boxes, high_dets[:, :4]), 0.25)
        for ti, di in matches1:
            self.tracks[ti].update(high_dets[di, :4], float(high_dets[di, 4]), int(high_dets[di, 5]))

        # Stage 2: match remaining tracks with low-confidence detections (ByteTrack signature step)
        rem_tracks = [self.tracks[ti] for ti in unm_tr1]
        rem_boxes = np.array([t.box for t in rem_tracks], dtype=np.float64) if rem_tracks else np.zeros((0, 4))
        matches2, unm_tr2, _ = _greedy_match(_iou_matrix(rem_boxes, low_dets[:, :4]), 0.35)
        for r_idx, di in matches2:
            rem_tracks[r_idx].update(low_dets[di, :4], float(low_dets[di, 4]), int(low_dets[di, 5]))
        for r_idx in unm_tr2:
            rem_tracks[r_idx].missed += 1

        # Spawn new tracks for unmatched high-confidence detections
        for di in unm_det1:
            self.tracks.append(
                _ByteTrack(
                    track_id=self._next_id,
                    box=high_dets[di, :4].copy(),
                    vel=np.zeros(4, dtype=np.float64),
                    class_id=int(high_dets[di, 5]),
                    score=float(high_dets[di, 4]),
                )
            )
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.missed == 0]


@register_tracker
class YoloByteTrackRKNNTracker(BaseTracker):
    """YOLOv8n detection (RKNN NPU / ONNX CPU) + ByteTrack locked-ID tracking & re-ID."""

    tracker_id = "yolo_bytetrack_rknn"
    display_name = "YOLOv8n + ByteTrack (RKNN NPU / ONNX)"
    description = "人/常见物体检测+ID锁定追踪，支持遮挡后外观直方图重捕获"
    backend_tag = "RKNN NPU"

    def __init__(self, models_dir: Path | None = None, **kwargs: Any) -> None:
        super().__init__(models_dir=models_dir, **kwargs)
        self.conf_thresh: float = float(kwargs.get("conf_thresh", 0.30))
        self.iou_thresh: float = float(kwargs.get("iou_thresh", 0.45))
        self.reid_thresh: float = float(kwargs.get("reid_thresh", 0.45))

        self._mode: str = "unloaded"  # rknn | onnx | fallback_cv
        self._rknn: Any = None
        self._ort: Any = None
        self._cv_fallback: Any = None
        self._input_size: int = 320

        self._bt = _SimpleByteTracker(high_thresh=self.conf_thresh, low_thresh=0.12)
        self._locked_id: int | None = None
        self._locked_class: int | None = None
        self._locked_hist: np.ndarray | None = None
        self._last_box: np.ndarray | None = None
        self._fallback_sot: Any = None

        self._load_model()

    @classmethod
    def param_specs(cls) -> list[TrackerParamSpec]:
        return [
            TrackerParamSpec("conf_thresh", "检测置信度阈值", "float", 0.30, 0.10, 0.85, 0.05),
            TrackerParamSpec("iou_thresh", "NMS IoU 阈值", "float", 0.45, 0.20, 0.80, 0.05),
            TrackerParamSpec("reid_thresh", "重捕获外观相似度", "float", 0.45, 0.20, 0.90, 0.05),
        ]

    def get_params(self) -> dict[str, Any]:
        return {
            "conf_thresh": self.conf_thresh,
            "iou_thresh": self.iou_thresh,
            "reid_thresh": self.reid_thresh,
        }

    def update_params(self, params: dict[str, Any]) -> None:
        if "conf_thresh" in params:
            self.conf_thresh = float(params["conf_thresh"])
            self._bt.high_thresh = self.conf_thresh
        if "iou_thresh" in params:
            self.iou_thresh = float(params["iou_thresh"])
        if "reid_thresh" in params:
            self.reid_thresh = float(params["reid_thresh"])

    def _load_model(self) -> None:
        yolo_dir = self.models_dir / "yolo"
        rknn_candidates = sorted(yolo_dir.glob("*.rknn")) if yolo_dir.is_dir() else []
        onnx_candidates = sorted(yolo_dir.glob("*.onnx")) if yolo_dir.is_dir() else []

        if rknn_candidates:
            rknn_path = rknn_candidates[0]
            try:
                from rknnlite.api import RKNNLite
                from .nanotrack_rknn import _restore_std_logging

                rknn = RKNNLite(verbose=False)
                _restore_std_logging()
                assert rknn.load_rknn(str(rknn_path)) == 0
                assert rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) == 0
                _restore_std_logging()
                self._rknn = rknn
                self._input_size = 320 if "320" in rknn_path.name else (480 if "480" in rknn_path.name else 640)
                self._mode = "rknn"
                self.active_backend = f"RKNN NPU ({rknn_path.name})"
                logger.info("YOLO+ByteTrack loaded RKNN %s (input=%d)", rknn_path, self._input_size)
                return
            except Exception as exc:
                from .nanotrack_rknn import _restore_std_logging

                _restore_std_logging()
                logger.warning("YOLO RKNN load failed, trying ONNX fallback: %s", exc)

        if onnx_candidates:
            onnx_path = onnx_candidates[0]
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                sess = ort.InferenceSession(
                    str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                shape = sess.get_inputs()[0].shape
                if len(shape) == 4 and isinstance(shape[2], int):
                    self._input_size = int(shape[2])
                self._ort = sess
                self._mode = "onnx"
                self.active_backend = f"ONNX CPU ({onnx_path.name})"
                logger.info("YOLO+ByteTrack loaded ONNX %s (input=%d)", onnx_path, self._input_size)
                return
            except Exception as exc:
                logger.warning("YOLO ONNX load failed: %s", exc)

        self._mode = "fallback_cv"
        self.active_backend = "OpenCV Fallback (模型待转换)"
        logger.warning("No YOLO model found in %s; falling back to OpenCV SOT.", yolo_dir)

    def close(self) -> None:
        if self._rknn is not None:
            try:
                self._rknn.release()
            except Exception:
                pass
            self._rknn = None
        self._ort = None
        self._fallback_sot = None
        super().close()

    def _letterbox(self, img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
        h, w = img_bgr.shape[:2]
        scale = min(size / w, size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        dw = (size - nw) // 2
        dh = (size - nh) // 2
        canvas[dh : dh + nh, dw : dw + nw] = resized
        return canvas, scale, dw, dh

    def _decode_yolov8_single_tensor(
        self, out: np.ndarray, scale: float, dw: int, dh: int, orig_w: int, orig_h: int
    ) -> np.ndarray:
        """Decode standard Ultralytics YOLOv8 output `(1, 4+C, N)` or `(1, N, 4+C)`."""
        arr = out[0]
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
            arr = arr.T  # -> (N, 4+C)
        if arr.ndim != 2 or arr.shape[1] < 6:
            return np.zeros((0, 6), dtype=np.float64)

        cls_scores = arr[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(arr)), class_ids]
        mask = scores >= min(self.conf_thresh, 0.15)
        if not np.any(mask):
            return np.zeros((0, 6), dtype=np.float64)

        boxes_xywh = arr[mask, :4]
        scores = scores[mask]
        class_ids = class_ids[mask]

        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw * 0.5 - dw) / scale, 0.0, orig_w)
        y1 = np.clip((cy - bh * 0.5 - dh) / scale, 0.0, orig_h)
        x2 = np.clip((cx + bw * 0.5 - dw) / scale, 0.0, orig_w)
        y2 = np.clip((cy + bh * 0.5 - dh) / scale, 0.0, orig_h)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        keep = _nms(boxes, scores, self.iou_thresh)
        if not keep:
            return np.zeros((0, 6), dtype=np.float64)
        return np.column_stack([boxes[keep], scores[keep], class_ids[keep]]).astype(np.float64)

    def _detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        orig_h, orig_w = frame_bgr.shape[:2]
        padded_bgr, scale, dw, dh = self._letterbox(frame_bgr, self._input_size)
        padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)

        if self._mode == "rknn":
            # RKNN converted with mean_values=[[0,0,0]], std_values=[[255,255,255]] expects uint8 NHWC RGB
            inp = np.expand_dims(padded_rgb, axis=0)
            outs = self._rknn.inference(inputs=[inp], data_format="nhwc")
            return self._decode_yolov8_single_tensor(
                np.asarray(outs[0], dtype=np.float32), scale, dw, dh, orig_w, orig_h
            )

        inp = (np.transpose(padded_rgb.astype(np.float32), (2, 0, 1)) / 255.0)[None, ...]
        in_name = self._ort.get_inputs()[0].name
        outs = self._ort.run(None, {in_name: inp})
        return self._decode_yolov8_single_tensor(
            np.asarray(outs[0], dtype=np.float32), scale, dw, dh, orig_w, orig_h
        )

    def init(self, frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]) -> bool:
        from .opencv_sot import CSRTTracker

        box = np.array([float(v) for v in bbox_xyxy], dtype=np.float64)
        self._last_box = box.copy()
        self._locked_hist = _compute_hsv_hist(frame_bgr, box)
        self._bt.reset()
        self._locked_id = None
        self._locked_class = None
        self._fallback_sot = None

        if self._mode == "fallback_cv":
            self._fallback_sot = CSRTTracker()
            self._fallback_sot.init(frame_bgr, tuple(float(v) for v in box))
            self._initialized = True
            return True

        dets = self._detect(frame_bgr)
        active = self._bt.update(dets)
        if active:
            boxes = np.array([t.box for t in active], dtype=np.float64)
            ious = _iou_matrix(box[None, :], boxes)[0]
            best_i = int(np.argmax(ious))
            if ious[best_i] >= 0.15:
                tr = active[best_i]
                self._locked_id = tr.track_id
                self._locked_class = tr.class_id
                self._last_box = tr.box.copy()
                hist = _compute_hsv_hist(frame_bgr, tr.box)
                if hist is not None:
                    self._locked_hist = hist
                self._initialized = True
                return True

        # User boxed a non-COCO object -> assist with downscaled CSRT while keeping YOLO ready
        self._fallback_sot = CSRTTracker()
        self._fallback_sot.init(frame_bgr, tuple(float(v) for v in box))
        self._initialized = True
        return True

    def update(self, frame_bgr: np.ndarray) -> TrackResult:
        t0 = time.perf_counter()
        if not self._initialized:
            return TrackResult(False, None, 0.0, 0.0, label="YOLO+BT", backend_active=self.active_backend)

        if self._mode == "fallback_cv" or (self._locked_id is None and self._fallback_sot is not None):
            res = self._fallback_sot.update(frame_bgr)
            ms = (time.perf_counter() - t0) * 1000.0
            if not res.ok or res.bbox_xyxy is None:
                return TrackResult(False, None, 0.0, ms, label="YOLO-Fallback", backend_active=self.active_backend)
            self._last_box = np.array(res.bbox_xyxy, dtype=np.float64)
            return TrackResult(
                ok=True,
                bbox_xyxy=res.bbox_xyxy,
                confidence=0.75,
                inference_ms=ms,
                label="Object(SOT)",
                backend_active=self.active_backend,
            )

        dets = self._detect(frame_bgr)
        active = self._bt.update(dets)
        ms = (time.perf_counter() - t0) * 1000.0

        # 1. Exact track_id hit
        for tr in active:
            if tr.track_id == self._locked_id:
                self._last_box = tr.box.copy()
                # Slowly refresh appearance histogram
                hist = _compute_hsv_hist(frame_bgr, tr.box)
                if hist is not None and self._locked_hist is not None:
                    self._locked_hist = 0.9 * self._locked_hist + 0.1 * hist
                cls_name = COCO_NAMES[tr.class_id] if 0 <= tr.class_id < len(COCO_NAMES) else f"cls{tr.class_id}"
                return TrackResult(
                    ok=True,
                    bbox_xyxy=tuple(float(v) for v in tr.box),
                    confidence=tr.score,
                    inference_ms=ms,
                    label=f"{cls_name} #{tr.track_id}",
                    backend_active=self.active_backend,
                    extra={"track_id": tr.track_id, "class_id": tr.class_id},
                )

        # 2. Occlusion Re-ID: search active tracks of the same class by HSV histogram + proximity
        best_tr: _ByteTrack | None = None
        best_sim = -1.0
        img_diag = math.hypot(frame_bgr.shape[1], frame_bgr.shape[0])
        for tr in active:
            if self._locked_class is not None and tr.class_id != self._locked_class:
                continue
            hist = _compute_hsv_hist(frame_bgr, tr.box)
            if hist is None or self._locked_hist is None:
                continue
            sim = float(cv2.compareHist(self._locked_hist, hist, cv2.HISTCMP_CORREL))
            if self._last_box is not None:
                c1 = 0.5 * (self._last_box[:2] + self._last_box[2:])
                c2 = 0.5 * (tr.box[:2] + tr.box[2:])
                dist_penalty = float(np.linalg.norm(c2 - c1)) / max(img_diag, 1.0)
                sim -= 0.35 * dist_penalty
            if sim > best_sim:
                best_sim = sim
                best_tr = tr

        if best_tr is not None and best_sim >= self.reid_thresh:
            self._locked_id = best_tr.track_id
            self._last_box = best_tr.box.copy()
            cls_name = (
                COCO_NAMES[best_tr.class_id]
                if 0 <= best_tr.class_id < len(COCO_NAMES)
                else f"cls{best_tr.class_id}"
            )
            return TrackResult(
                ok=True,
                bbox_xyxy=tuple(float(v) for v in best_tr.box),
                confidence=float(max(0.4, min(0.95, best_sim))),
                inference_ms=ms,
                label=f"{cls_name} #{best_tr.track_id} (ReID)",
                backend_active=self.active_backend,
                extra={"track_id": best_tr.track_id, "reacquired": True},
            )

        return TrackResult(
            ok=False,
            bbox_xyxy=tuple(float(v) for v in self._last_box) if self._last_box is not None else None,
            confidence=0.0,
            inference_ms=ms,
            label="YOLO+BT (Lost)",
            backend_active=self.active_backend,
        )
