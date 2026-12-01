#!/usr/bin/env bash
set -euo pipefail

# Helper script on RK3588 to bring up SocketCAN (can0 @ 1Mbps) and inspect USB-CAN / UVC devices.

IFACE="${1:-can0}"
BITRATE="${2:-1000000}"

echo "=== USB Devices ==="
lsusb || true

echo "=== Serial CAN Bridges (/dev/ttyACM*, /dev/ttyUSB*) ==="
ls -l /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || echo "None detected"

echo "=== SocketCAN Interfaces ==="
if ip link show "${IFACE}" >/dev/null 2>&1; then
  ip link set "${IFACE}" down 2>/dev/null || true
  ip link set "${IFACE}" up type can bitrate "${BITRATE}"
  ip link set "${IFACE}" txqueuelen 1000 || true
  ip -details link show "${IFACE}"
else
  echo "Interface ${IFACE} not present (if using Damiao dm-serial /dev/ttyACM0, SocketCAN is not required)."
fi

echo "=== V4L2 Video Devices ==="
v4l2-ctl --list-devices 2>/dev/null || ls -l /dev/video* 2>/dev/null || true
