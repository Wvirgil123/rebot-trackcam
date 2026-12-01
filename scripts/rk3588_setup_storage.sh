#!/usr/bin/env bash
set -euo pipefail

# Storage setup for reComputer RK3588.
# Tries to format & mount /dev/mmcblk1p3 (55.7 GB userdata) at /data when unused.
# If Armbian's initramfs overlayroot holds /dev/mmcblk1p3 busy online, safely
# falls back to /data on rootfs (after freeing apt cache) and puts uv caches in /tmp (tmpfs).

PART="/dev/mmcblk1p3"
MOUNT_POINT="/data"

if mountpoint -q "${MOUNT_POINT}"; then
  echo "[storage] ${MOUNT_POINT} is already mounted:"
  df -h "${MOUNT_POINT}"
elif [ -b "${PART}" ] && python3 -c "import os; fd=os.open('${PART}', os.O_RDWR|os.O_EXCL); os.close(fd)" 2>/dev/null; then
  FSTYPE="$(blkid -o value -s TYPE "${PART}" || true)"
  LABEL="$(blkid -o value -s LABEL "${PART}" || true)"
  if [ "${FSTYPE}" != "ext4" ] || [ "${LABEL}" != "rebot_data" ]; then
    echo "[storage] Formatting ${PART} (current fs=${FSTYPE:-none}, label=${LABEL:-none}) as ext4..."
    mkfs.ext4 -F -L rebot_data "${PART}"
  fi
  mkdir -p "${MOUNT_POINT}"
  UUID="$(blkid -o value -s UUID "${PART}")"
  if ! grep -q "${UUID}" /etc/fstab; then
    echo "UUID=${UUID}  ${MOUNT_POINT}  ext4  defaults,noatime,nofail  0  2" >> /etc/fstab
  fi
  mount "${MOUNT_POINT}"
  echo "[storage] Mounted ${PART} (UUID=${UUID}) at ${MOUNT_POINT}"
else
  echo "[storage] NOTE: ${PART} is currently held busy by Armbian initramfs (overlayroot)."
  echo "[storage] Falling back to ${MOUNT_POINT} on rootfs without rebooting; freeing apt cache..."
  apt-get clean 2>/dev/null || rm -rf /var/cache/apt/archives/*.deb /var/cache/apt/*.bin 2>/dev/null || true
  mkdir -p "${MOUNT_POINT}"
fi

mkdir -p /data/rebot_trackcam/{backend,configs,models,logs,lib,uv-python,bin}
df -h / "${MOUNT_POINT}" /tmp
