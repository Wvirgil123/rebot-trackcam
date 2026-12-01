# reBot TrackCam

**English** | [简体中文](README_zh.md)

A real-time **box-selection visual tracking and relative distance-keeping** visual servoing system built for **reComputer RK3588** + **UVC USB Camera** + **reBot Arm B601 (6+1 DoF)**. It ships with an integrated Web Console and a dual-plugin architecture for hot-swapping both robotic arm models and tracking algorithms.

## Web Console Preview

![Web Console Preview](docs/web_console_preview.jpg)

- **Left**: Low-latency MJPEG live view with mouse/touch drag-to-select target box (zero-phase server-side bounding box overlay) + 20 Hz real-time telemetry (6+1 joint angles, torques, soft-limit bars, tracking errors, camera XYZ, bus rate, and deduplicated event log).
- **Right**: Start (Stand Up) / Stop (Return & Soft-Disable) / Start & Pause Tracking / Top-bar E-STOP (`HOLD` by default), arm profile & bus switcher, UVC dynamic resolution switcher, hot-swappable tracker plugins with auto-generated parameter sliders, and 3-tier speed safety presets (`25% / 55% / 100%`) + real-time speed multiplier.

## Software Architecture

![Software Architecture](docs/software_architecture_preview.png)

> Interactive HTML architecture diagram: [`docs/software_architecture.html`](docs/software_architecture.html) · Detailed design & algorithm reference: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Key Features

- **RK3588 NPU Real-Time Perception (~30 FPS)**
  - Built-in **NanoTrack (RKNN FP16 3-subgraph, ~10 ms)**, **YOLOv8n + ByteTrack (RKNN FP16, ~18 ms)**, and OpenCV **CSRT / KCF**, supporting **hot-switching** and live parameter sliders in the Web UI.
  - NanoTrack integrates **core-region HSV dual-gate anti-drift verification** and **global color-backprojection Re-ID upon loss**, preventing background drift when the target leaves the search window and automatically re-acquiring when it re-enters anywhere in frame.
  - Dynamic UVC resolution switching (auto-rescaling camera intrinsics) and **automatic USB hot-plug reconnection**.
- **3-Channel IBVS Visual Servoing with 5-Axis Coordination (100 Hz)**
  - Pure-Python URDF kinematics engine (no Pinocchio dependency) supporting declarative switching between **reBot Arm B601-DM** (default **J1–J5 5-axis coordination**, J6 locked for level horizon) and **reBot Arm B601-RS**.
  - Frame-synchronized $\alpha\text{-}\beta$ filtering + 3-channel IBVS (yaw, pitch, log-scale distance keeping) + **Damped Least-Squares (DLS) with nullspace posture centering** + zero-velocity soft start.
- **Independent Safety Guard & Smooth Soft-Disable (250 Hz MotorBridge)**
  - Explicit 9-state Finite State Machine (FSM) guarding tiered anti-lunge protection, live `speed_scale` (10%–100%), joint soft limits, 3D cylindrical workspace + table collision fence, gravity-sag-free following-error supervision, and dual watchdogs (camera & CAN/serial).
  - **Brake-free arm safety**: E-STOP defaults to zero-velocity `HOLD` (never dropping the arm mid-air); Stop smoothly returns from active `q_ref` via Min-Jerk trajectory followed by `0.15s settle + 0.65s Kp ramp-down` soft-disable; every enable runs `clear_error → ensure_mode → enable` for robust power-cycle recovery.
- **Hardware-Free Offline Simulation**
  - Built-in `MockCameraSource` and `MockArmBackend` (with closed-loop visual offset feedback) allow full Web UI demos and 22 automated pytest tests on x86_64 without physical hardware.

---

## Repository Layout

```text
rebot-trackcam/
├── backend/                    # Python 3.11 server (FastAPI + RKNN/ONNX + IBVS + Safety + MotorBridge)
│   └── src/rebot_trackcam/
│       ├── api/                # REST API / low-latency MJPEG stream / 20 Hz WebSocket telemetry
│       ├── camera/             # UVC capture (hot-plug auto-reconnect) & Mock camera
│       ├── control/            # 3-ch IBVS / Min-Jerk trajectory / independent SafetyGuard
│       ├── core/               # 9-state FSM / multi-rate runtime pipeline / EventLog
│       ├── kinematics/         # Pure-Python URDF FK / geometric Jacobian / DLS solver
│       ├── robots/             # 250 Hz MotorBridge backend / Mock arm / USB-CAN scanner
│       └── trackers/           # Pluggable trackers (NanoTrack RKNN / YOLOv8n+ByteTrack / CSRT / KCF)
├── frontend/                   # React 19 + TypeScript + Vite single-page control panel
├── configs/
│   ├── app.yaml                # Global defaults (server, camera, safe slow-start IBVS params)
│   └── arms/                   # Declarative arm profiles (rebot_b601_dm.yaml / rebot_b601_rs.yaml)
├── models/                     # Pre-converted RK3588 FP16 .rknn models (NanoTrack + YOLOv8n-320)
├── vendor/
│   └── reBotArm_control_py/    # Git Submodule: upstream Seeed URDF source (no vendored copy)
├── scripts/                    # RKNN model converter, RK3588 one-click deploy & CAN setup
├── docs/                       # Architecture docs, HTML diagram & preview images
└── tests/                      # 22 hardware-free pytest regression tests
```

---

## Quick Start

### 1. Clone Repository (with URDF Submodule)

```bash
git clone --recurse-submodules https://github.com/Wvirgil123/rebot-trackcam.git
cd rebot-trackcam
```

If already cloned without submodules:

```bash
git submodule update --init --recursive
```

### 2. Local Development & Hardware-Free Testing (x86_64)

```bash
# 1) Build React frontend static bundle
cd frontend
npm install
npm run build

# 2) Sync Python 3.11 backend dependencies via uv
cd ../backend
uv sync --python 3.11

# 3) (Optional) Download/export ONNX models for local x86 CPU inference tests
uv run python ../scripts/convert_models_rknn.py --onnx-only

# 4) Run all 22 automated regression tests
uv run pytest ../tests -q

# 5) Launch local mock simulation server
uv run rebot-trackcam --root .. --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

### 3. One-Click Deploy to reComputer RK3588

Pre-converted RK3588 FP16 `.rknn` models (10.2 MB) are included in `models/`. From your x86 dev host with SSH access to RK3588:

```bash
RK_HOST=rk3588 RK_PASS=123 ./scripts/rk3588_deploy.sh
```

The script automatically builds the frontend, syncs code/configs/URDFs/`.rknn` models to `/data/rebot_trackcam`, sets up an isolated `uv` Python 3.11 environment + `librknnrt.so`, and installs `rebot-trackcam.service`.

Common service commands on RK3588:

```bash
ssh rk3588 "systemctl status rebot-trackcam.service"
ssh rk3588 "journalctl -u rebot-trackcam.service -f"
ssh rk3588 "systemctl restart rebot-trackcam.service"
```

> To re-convert `.rknn` models from scratch, run `python scripts/convert_models_rknn.py` on an x86 Python 3.11 environment with `rknn-toolkit2` installed.

---

## Web Console Workflow & Safety Notes

Open `http://<RK3588-IP>:8000`:

1. **Hardware Setup**: While idle (`DISCONNECTED` / `IDLE_REST`), select **`reBot Arm B601-DM (Damiao 6+1)`**, transport **`dm-serial`**, and channel **`/dev/ttyACM0`** (Damiao `HDSC CDC Device` — avoid confusing it with any companion camera virtual serial port such as `/dev/ttyACM1`).
2. **Stand Up**: Verify clear workspace around the arm and click **Start (Stand Up)** to smoothly move via Min-Jerk trajectory to `READY`.
3. **Select Target & Track**:
   - Drag tightly around the target object on the live video canvas;
   - Keep the default **Slow Debug (25%–30%)** speed preset for initial bring-up before stepping up to Standard or Fast;
   - Click **Start Tracking**. If the target disappears, the arm smoothly decelerates and holds posture while NanoTrack runs global Re-ID.
4. **Stop & E-STOP**:
   - Click **Stop (Return to Rest)** to smoothly return to `rest_pose` and soft-disable motor stiffness (`Kp: 1→0`) before cutting torque;
   - In an emergency, click top-bar **E-STOP (`HOLD`)** to lock the arm immediately at zero velocity (preventing drop on brake-free arms); use double-confirmed **Force Disable** only when safely supported.

---

## Extensibility

- **Add a new MotorBridge arm**: Place its `.urdf` and copy `configs/arms/rebot_b601_dm.yaml` to configure joint IDs, poses, `servo_joint_indices`, gains, and camera extrinsics — **zero code changes required**.
- **Add a non-MotorBridge arm SDK**: Subclass `RobotArmBackend` in `backend/src/rebot_trackcam/robots/` and decorate with `@register_robot_backend("your_sdk")`.
- **Add a new tracking algorithm**: Subclass `BaseTracker` in `backend/src/rebot_trackcam/trackers/` with `@register_tracker`; implementing `param_specs()` automatically generates sliders in the Web UI.

For in-depth architecture and algorithm details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
