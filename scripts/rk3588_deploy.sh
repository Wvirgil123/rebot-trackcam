#!/usr/bin/env bash
set -euo pipefail

# One-click deploy script from x86 dev host to reComputer RK3588.
# Syncs backend, prebuilt frontend/dist, configs, URDFs, and converted RKNN/ONNX models
# into /data/camera_holder, sets up uv + Python 3.11 + librknnrt.so, and configures systemd.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RK_HOST="${RK_HOST:-rk3588}"
RK_PASS="${RK_PASS:-123}"
REMOTE_ROOT="/data/camera_holder"

SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=10)
rssh() {
  sshpass -p "${RK_PASS}" ssh "${SSH_OPTS[@]}" "${RK_HOST}" "$@"
}
rrsync() {
  sshpass -p "${RK_PASS}" rsync -avz --delete -e "ssh ${SSH_OPTS[*]}" "$@"
}

echo "=== [1/6] Building React frontend locally ==="
(cd "${REPO_ROOT}/frontend" && npm run build)

echo "=== [2/6] Setting up /data storage on ${RK_HOST} ==="
rssh "bash -s" < "${REPO_ROOT}/scripts/rk3588_setup_storage.sh"

echo "=== [3/6] Syncing project files to ${RK_HOST}:${REMOTE_ROOT} ==="
rssh "mkdir -p ${REMOTE_ROOT}/vendor/reBotArm_control_py/urdf/DM/urdf ${REMOTE_ROOT}/vendor/reBotArm_control_py/urdf/RS/urdf ${REMOTE_ROOT}/frontend/dist ${REMOTE_ROOT}/scripts ${REMOTE_ROOT}/models"

rrsync --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' \
  "${REPO_ROOT}/backend/" "${RK_HOST}:${REMOTE_ROOT}/backend/"
rrsync "${REPO_ROOT}/configs/" "${RK_HOST}:${REMOTE_ROOT}/configs/"
rrsync "${REPO_ROOT}/frontend/dist/" "${RK_HOST}:${REMOTE_ROOT}/frontend/dist/"
rrsync "${REPO_ROOT}/scripts/" "${RK_HOST}:${REMOTE_ROOT}/scripts/"
if [ -d "${REPO_ROOT}/models" ]; then
  rrsync --exclude '*.pt' --exclude '*.onnx' "${REPO_ROOT}/models/" "${RK_HOST}:${REMOTE_ROOT}/models/"
fi
sshpass -p "${RK_PASS}" rsync -avz -e "ssh ${SSH_OPTS[*]}" \
  "${REPO_ROOT}/vendor/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf" \
  "${RK_HOST}:${REMOTE_ROOT}/vendor/reBotArm_control_py/urdf/DM/urdf/"
sshpass -p "${RK_PASS}" rsync -avz -e "ssh ${SSH_OPTS[*]}" \
  "${REPO_ROOT}/vendor/reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf" \
  "${RK_HOST}:${REMOTE_ROOT}/vendor/reBotArm_control_py/urdf/RS/urdf/"

echo "=== [4/6] Installing uv + Python 3.11 + RK3588 runtime deps on ${RK_HOST} ==="
rssh "bash -s" <<'REMOTE_SETUP'
set -euo pipefail
export UV_INSTALL_DIR="/data/camera_holder/bin"
# Put transient uv download cache on /tmp (3.9 GB tmpfs) to preserve rootfs space!
export UV_CACHE_DIR="/tmp/uv-cache"
export UV_PYTHON_INSTALL_DIR="/data/camera_holder/uv-python"
export UV_LINK_MODE=copy
export PATH="/data/camera_holder/bin:${PATH}"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/data/camera_holder/bin" UV_NO_MODIFY_PATH=1 sh
fi

cd /data/camera_holder/backend
uv sync --python 3.11 --extra rk3588
rm -rf /tmp/uv-cache

# Ensure librknnrt.so is installed for RK3588 NPU (rknpu driver v0.9.8)
if [ ! -s /data/camera_holder/lib/librknnrt.so ] || ! head -c 4 /data/camera_holder/lib/librknnrt.so | grep -q $'\x7fELF'; then
  echo "[rknnrt] Downloading official aarch64 librknnrt.so..."
  mkdir -p /data/camera_holder/lib
  curl -LsSf \
    "https://cdn.jsdelivr.net/gh/airockchip/rknn-toolkit2@master/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" \
    -o /data/camera_holder/lib/librknnrt.so || \
  curl -LsSf \
    "https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" \
    -o /data/camera_holder/lib/librknnrt.so
  chmod 755 /data/camera_holder/lib/librknnrt.so
fi
ln -sf /data/camera_holder/lib/librknnrt.so /usr/lib/librknnrt.so
ln -sf /data/camera_holder/lib/librknnrt.so /usr/local/lib/librknnrt.so
ldconfig || true

# Verify imports inside venv
LD_LIBRARY_PATH=/data/camera_holder/lib /data/camera_holder/backend/.venv/bin/python -c "
import cv2, numpy, fastapi, motorbridge, onnxruntime
from rknnlite.api import RKNNLite
print('ALL RK3588 IMPORTS OK:', cv2.__version__, motorbridge.__name__)
"
df -h / /data
REMOTE_SETUP

echo "=== [5/6] Installing systemd service on ${RK_HOST} ==="
rssh "cat >/etc/systemd/system/camera-holder.service" <<'UNIT'
[Unit]
Description=reBot Camera Holder Visual Servo Web Server (RK3588)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/data/camera_holder/backend
Environment=CAMERA_HOLDER_ROOT=/data/camera_holder
Environment=LD_LIBRARY_PATH=/data/camera_holder/lib
ExecStart=/data/camera_holder/backend/.venv/bin/camera-holder --root /data/camera_holder --host 0.0.0.0 --port 8000
TimeoutStopSec=5
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT

rssh "chmod +x ${REMOTE_ROOT}/scripts/*.sh && systemctl daemon-reload && systemctl enable camera-holder.service && systemctl restart camera-holder.service && sleep 2 && systemctl is-active camera-holder.service"

echo "=== [6/6] Deployment complete! ==="
echo "Web UI: http://$(rssh "hostname -I | awk '{print \$1}'"):8000"
