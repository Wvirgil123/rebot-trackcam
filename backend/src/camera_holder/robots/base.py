"""Abstract robot arm hardware interface and USB-CAN/Serial device scanner."""

from __future__ import annotations

import glob
import os
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..config import ArmProfileConfig


@dataclass
class ArmTelemetryState:
    connected: bool = False
    enabled: bool = False
    q: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    qd: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    gripper_q: float = 0.0
    gripper_enabled: bool = True
    last_rx_monotonic: float = 0.0
    bus_hz: float = 0.0
    last_error: str | None = None

    @property
    def feedback_age_s(self) -> float:
        if self.last_rx_monotonic <= 0.0:
            return 999.0
        return max(0.0, time.monotonic() - self.last_rx_monotonic)


@dataclass
class BusDeviceInfo:
    transport: str
    channel: str
    description: str


def scan_bus_devices() -> list[BusDeviceInfo]:
    """Scan local Linux CAN interfaces and USB serial ports for motorbridge."""
    found: list[BusDeviceInfo] = []

    # 1. SocketCAN interfaces via /sys/class/net
    net_dir = "/sys/class/net"
    if os.path.isdir(net_dir):
        for iface in sorted(os.listdir(net_dir)):
            if iface.startswith(("can", "slcan", "vcan")):
                operstate = "unknown"
                try:
                    with open(f"{net_dir}/{iface}/operstate", "r", encoding="utf-8") as f:
                        operstate = f.read().strip()
                except OSError:
                    pass
                found.append(
                    BusDeviceInfo(
                        transport="socketcan",
                        channel=iface,
                        description=f"SocketCAN interface ({operstate})",
                    )
                )

    # 2. USB serial bridges (Damiao dm-serial / SLCAN adapters) with USB product name
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
        for path in sorted(glob.glob(pattern)):
            tty_name = os.path.basename(path)
            prod = "USB Serial CAN Bridge"
            try:
                sys_dev = os.path.realpath(f"/sys/class/tty/{tty_name}/device")
                for up in (sys_dev, os.path.dirname(sys_dev)):
                    pfile = os.path.join(up, "product")
                    if os.path.isfile(pfile):
                        prod = open(pfile, "r", encoding="utf-8").read().strip() or prod
                        break
            except Exception:
                pass
            found.append(
                BusDeviceInfo(
                    transport="dm-serial",
                    channel=path,
                    description=prod,
                )
            )

    # 3. Check for Damiao USB2CANFD native devices via lsusb (exclude 2e88:4603 HDSC CDC serial bridge)
    try:
        out = subprocess.check_output(["lsusb"], text=True, timeout=1.5, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            low = line.lower()
            if ("2e88:" in low and "2e88:4603" not in low) or "usb2canfd" in low:
                found.append(
                    BusDeviceInfo(
                        transport="dm-device",
                        channel="usb2canfd-dual:0",
                        description="Damiao Native USB2CANFD",
                    )
                )
                break
    except Exception:
        pass

    found.append(
        BusDeviceInfo(
            transport="mock",
            channel="mock://sim",
            description="内置仿真机械臂 (无真机测试模式)",
        )
    )
    return found


class RobotArmBackend(ABC):
    """Unified interface for all robot arm backends (MotorBridge, Mock, custom SDKs)."""

    def __init__(self, profile: ArmProfileConfig, gripper_enabled: bool | None = None) -> None:
        self.profile = profile
        self.gripper_enabled = (
            profile.gripper.enabled if gripper_enabled is None else bool(gripper_enabled)
        )

    @abstractmethod
    def connect(self, transport: str, channel: str) -> None:
        """Open transport, register motors, verify communication (motors remain disabled)."""

    @abstractmethod
    def disconnect(self) -> None:
        """Stop bus thread, disable motors, close hardware resources."""

    @abstractmethod
    def enable(self) -> None:
        """Sync command target to current measured pose, configure mode, and enable motors."""

    @abstractmethod
    def disable(self) -> None:
        """Disable motors safely (should only be called when resting or after explicit confirm)."""

    @abstractmethod
    def set_command(
        self,
        q_ref: np.ndarray,
        qd_ff: np.ndarray | None = None,
        gripper_pos: float | None = None,
        kp_scale: float = 1.0,
    ) -> None:
        """Update target command consumed by the high-frequency bus thread.

        `kp_scale` in `[0.0, 1.0]` scales MIT position stiffness (keeping damping Kd
        active) so rest-pose disable can ramp torque down smoothly without dropping.
        """

    @abstractmethod
    def hold_current_position(self) -> None:
        """Software E-STOP: lock reference immediately at current measured joint pose."""

    @abstractmethod
    def get_state(self) -> ArmTelemetryState:
        """Return an atomic snapshot of current joint state and bus health."""
