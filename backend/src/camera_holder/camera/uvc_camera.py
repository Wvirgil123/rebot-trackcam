"""UVC V4L2 camera capture with dynamic resolution switching and RK3588 filtering.

Filters out Rockchip onboard video nodes (rk_hdmirx, rkisp, rkvdec, rkvenc) so
the UI only lists genuine USB UVC cameras, negotiates MJPG for >=720p over USB2,
and drains frames on a dedicated thread with zero queue buildup.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time

import cv2

from .base import CameraDeviceInfo, CameraSource, FramePacket, ResolutionOption

logger = logging.getLogger(__name__)

_EXCLUDED_V4L2_SUBSTRINGS = (
    "rk_hdmirx",
    "hdmirx",
    "rkisp",
    "rkvdec",
    "rkvenc",
    "hantro",
    "vpu",
    "rga",
    "cif",
    "metadata",
)

STANDARD_RESOLUTIONS: list[ResolutionOption] = [
    ResolutionOption(640, 480, [30, 60], ["MJPG", "YUYV"]),
    ResolutionOption(1280, 720, [30, 60], ["MJPG", "YUYV"]),
    ResolutionOption(1920, 1080, [30], ["MJPG"]),
]


def _probe_v4l2_resolutions(device: str) -> list[ResolutionOption]:
    """Parse `v4l2-ctl -d <dev> --list-formats-ext` for real supported modes."""
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "-d", device, "--list-formats-ext"],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return list(STANDARD_RESOLUTIONS)

    modes: dict[tuple[int, int], tuple[set[int], set[str]]] = {}
    cur_fmt = "YUYV"
    cur_res: tuple[int, int] | None = None

    for line in out.splitlines():
        m_fmt = re.search(r"'([A-Z0-9]{4})'", line)
        if m_fmt:
            cur_fmt = m_fmt.group(1)
            cur_res = None
            continue
        m_size = re.search(r"Size:\s+Discrete\s+(\d+)x(\d+)", line)
        if m_size:
            w, h = int(m_size.group(1)), int(m_size.group(2))
            cur_res = (w, h)
            modes.setdefault(cur_res, (set(), set()))[1].add(cur_fmt)
            continue
        m_fps = re.search(r"\((\d+(?:\.\d+)?)\s*fps\)", line)
        if m_fps and cur_res is not None:
            fps = int(round(float(m_fps.group(1))))
            if fps > 0:
                modes[cur_res][0].add(fps)

    if not modes:
        return list(STANDARD_RESOLUTIONS)

    result: list[ResolutionOption] = []
    for (w, h), (fps_set, fmt_set) in sorted(modes.items(), key=lambda kv: (kv[0][0] * kv[0][1], kv[0][0])):
        if w < 320 or h < 240:
            continue
        fps_sorted = sorted(fps_set) if fps_set else [30]
        fmt_sorted = sorted(fmt_set, key=lambda f: 0 if f == "MJPG" else 1)
        result.append(ResolutionOption(width=w, height=h, fps_list=fps_sorted, formats=fmt_sorted))
    return result or list(STANDARD_RESOLUTIONS)


def _is_capture_node(device: str) -> bool:
    """Verify node supports Video Capture (filters out UVC metadata sibling nodes)."""
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "-d", device, "--info"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        )
        # Check Device Caps section specifically (not overall Capabilities)
        idx = out.find("Device Caps")
        section = out[idx:] if idx >= 0 else out
        return "Video Capture" in section and "Metadata Capture" not in section
    except Exception:
        return True


def enumerate_uvc_devices() -> list[CameraDeviceInfo]:
    """Discover real USB UVC video capture nodes on Linux."""
    devices: list[CameraDeviceInfo] = []
    v4l_dir = "/sys/class/video4linux"
    if not os.path.isdir(v4l_dir):
        return devices

    entries = sorted(
        (e for e in os.listdir(v4l_dir) if e.startswith("video")),
        key=lambda s: int(s[5:]) if s[5:].isdigit() else 9999,
    )
    for entry in entries:
        dev_path = f"/dev/{entry}"
        name_path = os.path.join(v4l_dir, entry, "name")
        try:
            name = open(name_path, "r", encoding="utf-8").read().strip()
        except OSError:
            name = entry

        low = name.lower()
        if any(bad in low for bad in _EXCLUDED_V4L2_SUBSTRINGS):
            continue
        if not _is_capture_node(dev_path):
            continue

        res_list = _probe_v4l2_resolutions(dev_path)
        devices.append(
            CameraDeviceInfo(
                device=dev_path,
                name=f"{name} ({dev_path})",
                is_mock=False,
                resolutions=res_list,
            )
        )
    return devices


class UVCCameraSource(CameraSource):
    """Thread-safe V4L2/OpenCV UVC camera grabber with live resolution switching."""

    def __init__(
        self,
        device: str = "/dev/video1",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        pixel_format: str = "MJPG",
    ) -> None:
        self._device = device
        self._req_width = int(width)
        self._req_height = int(height)
        self._req_fps = int(fps)
        self._pixel_format = pixel_format

        self._act_width = int(width)
        self._act_height = int(height)
        self._act_fps = int(fps)
        self._measured_fps = 0.0
        self._connected = False
        self._last_error: str | None = None

        self._cap_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._latest: FramePacket | None = None
        self._seq = 0
        self._running = False
        self._thread: threading.Thread | None = None

    def _open_capture_locked(self) -> tuple[int, int, int]:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        cap = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self._device)
        if not cap.isOpened():
            self._connected = False
            self._last_error = f"无法打开摄像头设备 {self._device}"
            raise RuntimeError(self._last_error)

        # Prefer MJPG for 720p+ so USB2 cameras sustain 30-60 FPS
        if self._pixel_format and len(self._pixel_format) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self._pixel_format))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._req_height)
        cap.set(cv2.CAP_PROP_FPS, self._req_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._act_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self._req_width
        self._act_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self._req_height
        self._act_fps = int(round(cap.get(cv2.CAP_PROP_FPS))) or self._req_fps
        self._cap = cap
        self._connected = True
        self._last_error = None
        logger.info(
            "Opened UVC camera %s at %dx%d @ %dfps",
            self._device,
            self._act_width,
            self._act_height,
            self._act_fps,
        )
        return self._act_width, self._act_height, self._act_fps

    def start(self) -> None:
        if self._running:
            return
        with self._cap_lock:
            self._open_capture_locked()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="uvc-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._connected = False

    def configure(self, device: str, width: int, height: int, fps: int = 30) -> tuple[int, int, int]:
        with self._cap_lock:
            self._device = device
            self._req_width = int(width)
            self._req_height = int(height)
            self._req_fps = int(fps)
            res = self._open_capture_locked()
        with self._frame_lock:
            self._latest = None
        return res

    def get_latest_frame(self) -> FramePacket | None:
        with self._frame_lock:
            return self._latest

    def get_info(self) -> dict:
        return {
            "device": self._device,
            "is_mock": False,
            "connected": self._connected,
            "width": self._act_width,
            "height": self._act_height,
            "fps": self._act_fps,
            "measured_fps": round(self._measured_fps, 1),
            "last_error": self._last_error,
        }

    def _capture_loop(self) -> None:
        frames = 0
        t_fps = time.monotonic()
        consecutive_failures = 0
        last_reopen_try = 0.0

        while self._running:
            with self._cap_lock:
                cap = self._cap
                if cap is None:
                    ok, frame = False, None
                else:
                    ok, frame = cap.read()

            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    self._connected = False
                    self._last_error = f"摄像头 {self._device} 采帧失败，正在尝试自动重连..."
                # Auto-recover from USB camera hot-plug (device re-enumerated on a new /dev/videoX)
                now_fail = time.monotonic()
                if consecutive_failures >= 25 and (now_fail - last_reopen_try) >= 1.5:
                    last_reopen_try = now_fail
                    with self._cap_lock:
                        if self._cap is not None:
                            try:
                                self._cap.release()
                            except Exception:
                                pass
                            self._cap = None
                    # Try current device first; if missing, auto-pick first available UVC camera
                    target = self._device
                    if not os.path.exists(target):
                        uvcs = enumerate_uvc_devices()
                        if uvcs:
                            target = uvcs[0].device
                    if os.path.exists(target):
                        try:
                            with self._cap_lock:
                                self._device = target
                                self._open_capture_locked()
                            consecutive_failures = 0
                            logger.info("Auto-reconnected UVC camera on %s", target)
                            continue
                        except Exception as exc:
                            self._last_error = f"自动重连 {target} 失败: {exc}"
                time.sleep(0.02)
                continue

            consecutive_failures = 0
            self._connected = True
            self._last_error = None
            h, w = frame.shape[:2]
            self._act_width, self._act_height = w, h
            now = time.monotonic()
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
