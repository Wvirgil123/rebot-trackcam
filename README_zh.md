# reBot TrackCam

[English](README.md) | **简体中文**

基于 **reComputer RK3588** + **UVC USB 摄像头** + **reBot Arm B601 (6+1)** 实现的**实时框选追踪与相对距离保持**视觉伺服系统，提供前后端一体化 Web 控制台，支持机械臂型号与视觉追踪算法双插件化扩展。

## 前端控制界面预览

![前端控制界面预览](docs/web_console_preview.jpg)

- **左侧**：低延迟带框 MJPEG 实时画面（支持鼠标/触控拖拽框选目标，服务端 0ms 相位差画框）+ 20 Hz 实时遥测面板（6+1 轴关节角度、力矩、软限位进度条、视觉误差、相机坐标、总线频率与去重事件日志）。
- **右侧**：启动立起 / 停止回位 / 开始·暂停追踪 / 顶栏急停（默认零速锁位 `HOLD`）、机械臂型号与总线切换、UVC 分辨率动态切换、追踪算法热切换与自动生成的参数滑块，以及 3 档安全限速预设（`慢速调试 / 标准平稳 / 快速响应`）与实时限速倍率滑块。

## 软件框架图

![软件框架图](docs/software_architecture_preview.png)

> 交互版 HTML 架构图：[`docs/software_architecture.html`](docs/software_architecture.html) · 详细技术与算法文档：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## 核心特性

- **RK3588 NPU 实时感知（~30 FPS）**
  - 内置 **NanoTrack (RKNN FP16 三子图, ~10 ms)**、**YOLOv8n + ByteTrack (RKNN FP16, ~18 ms)**、OpenCV **CSRT / KCF**，支持 Web 端**算法热切换**与动态参数滑块。
  - NanoTrack 内置**核心区 HSV 双门限防漂移校验**与**丢失后全图颜色反投影重捕获（Re-ID）**，目标离开画面时立即判 `LOST` 冻结搜索窗，杜绝飘向背景。
  - 支持 UVC 摄像头动态切换分辨率（自动重算相机内参）与 **USB 热插拔断流自动重连**。
- **3 通道 IBVS 视觉伺服与五轴协同（100 Hz）**
  - 纯 Python 解析官方 URDF（无需 Pinocchio），支持 **reBot Arm B601-DM**（默认 **J1～J5 五轴协同**，锁死 J6 保持画面水平）与 **B601-RS** 声明式切换。
  - 帧同步 $\alpha\text{-}\beta$ 滤波 + 偏航 / 俯仰 / 对数尺度 3 通道 IBVS + **带零空间稳姿的阻尼最小二乘（DLS）** 逆解 + 零速软起步。
- **独立安全守护层与柔顺启停（250 Hz MotorBridge）**
  - 9 状态显式有限状态机（FSM），串联分级防前冲门、前端 3 档限速预设与 10%–100% 实时限速、关节软限位、3D 圆柱/桌面防撞护栏、无重力下垂跟随超差监控及双看门狗。
  - **无抱闸安全策略**：急停默认零速锁位（`HOLD`），仅在二次确认或平滑回位后失能；点击「停止」从当前指令 `q_ref` 平滑回位并执行 `0.15s 稳停 + 0.65s Kp 软卸力` 再断力；每次使能前自动清错重载模式，支持机械臂断电重开自恢复。
- **无硬件离线仿真闭环**
  - 内置 `MockCameraSource` 与 `MockArmBackend`（带模拟臂视觉反投影闭环），可在 x86 开发机上零硬件运行 Web 控制台与 22 项自动化回归测试。

---

## 目录结构

```text
rebot-trackcam/
├── backend/                    # Python 3.11 后端服务 (FastAPI + RKNN/ONNX + IBVS + Safety + MotorBridge)
│   └── src/rebot_trackcam/
│       ├── api/                # REST API / 低延迟 MJPEG 流 / 20Hz WebSocket 遥测
│       ├── camera/             # UVC 采帧(支持热插拔重连) 与 Mock 虚拟相机
│       ├── control/            # 3 通道 IBVS / Min-Jerk 轨迹 / 独立 SafetyGuard
│       ├── core/               # 9 状态 FSM / 多线程编排器 / 去重事件日志
│       ├── kinematics/         # 纯 Python URDF 正运动学 / 几何雅可比 / DLS 逆解
│       ├── robots/             # MotorBridge 250Hz 驱动 / Mock 臂 / USB-CAN 扫描器
│       └── trackers/           # 可插拔追踪器 (NanoTrack RKNN / YOLOv8n+ByteTrack / CSRT / KCF)
├── frontend/                   # React 19 + TypeScript + Vite 单页控制台
├── configs/
│   ├── app.yaml                # 全局默认参数（Web 端口、相机、安全慢速起步配置）
│   └── arms/                   # 机械臂声明式配置 (rebot_b601_dm.yaml / rebot_b601_rs.yaml)
├── models/                     # RK3588 FP16 .rknn 模型 (NanoTrack 三子图 + YOLOv8n-320)
├── vendor/
│   └── reBotArm_control_py/    # Git Submodule：Seeed 官方 URDF 源 (不拷贝源码)
├── scripts/                    # 模型转换、RK3588 一键部署与 CAN 配置脚本
├── docs/                       # 架构文档、前端预览图与模块化软件框架图
└── tests/                      # 22 项无硬件自动化 pytest 回归测试
```

---

## 快速开始

### 1. 克隆仓库（包含 URDF 子模块）

```bash
git clone --recurse-submodules https://github.com/Wvirgil123/rebot-trackcam.git
cd rebot-trackcam
```

若已克隆主仓库但未拉取子模块：

```bash
git submodule update --init --recursive
```

### 2. 本地开发与无硬件测试（x86_64）

```bash
# 1) 构建前端静态资源
cd frontend
npm install
npm run build

# 2) 安装后端依赖（Python 3.11 + uv）
cd ../backend
uv sync --python 3.11

# 3) （可选）若本地需要 ONNX 模型用于 x86 CPU 推理测试，下载并导出 ONNX：
uv run python ../scripts/convert_models_rknn.py --onnx-only

# 4) 运行全部 22 项自动化测试
uv run pytest ../tests -q

# 5) 本地无硬件仿真启动（默认使用 mock 臂 + 若无 UVC 自动回退 mock 相机）
uv run rebot-trackcam --root .. --host 0.0.0.0 --port 8000
```

浏览器打开 `http://127.0.0.1:8000` 即可体验完整控制界面。

### 3. 一键部署到 reComputer RK3588

仓库已自带编译好的 RK3588 FP16 `.rknn` 模型（`models/` 下共 10.2 MB）。在 x86 开发机配置好 `ssh rk3588` 后执行：

```bash
RK_HOST=rk3588 RK_PASS=123 ./scripts/rk3588_deploy.sh
```

脚本会自动完成：本地构建前端 → 同步代码/配置/URDF/`.rknn` 模型至 `/data/rebot_trackcam` → 在 RK3588 安装独立 `uv` Python 3.11 环境与 `librknnrt.so` → 注册并启动 `rebot-trackcam.service`。

常用板端运维命令：

```bash
# 查看服务状态与实时日志
ssh rk3588 "systemctl status rebot-trackcam.service"
ssh rk3588 "journalctl -u rebot-trackcam.service -f"

# 重启服务
ssh rk3588 "systemctl restart rebot-trackcam.service"
```

> 若需重新转换 `.rknn` 模型，请在装有 `rknn-toolkit2` 的 x86 Python 3.11 环境中运行 `python scripts/convert_models_rknn.py`。

---

## Web 控制台使用流程与安全须知

打开 `http://<RK3588-IP>:8000`：

1. **硬件配置**：在停机态（`DISCONNECTED` / `IDLE_REST`）选择机型 **`reBot Arm B601-DM (Damiao 6+1)`**、传输方式 **`dm-serial`**、通道 **`/dev/ttyACM0`**（达妙 `HDSC CDC Device`，注意区分部分 USB 摄像头自带的虚拟串口 `/dev/ttyACM1`）。
2. **启动立起**：确认机械臂周围无障碍后点击 **「启动 (立起)」**，机械臂将按 Min-Jerk 轨迹平滑立起至就绪位（`READY`）。
3. **框选并开始追踪**：
   - 在视频画面直接拖拽框选目标（尽量贴紧目标主体）；
   - 初次联调建议保持默认 **「慢速调试 (25%–30%)」** 限速档，确认跟手后再按需切至「标准平稳」或「快速响应」；
   - 点击 **「开始追踪」** 启动视觉伺服；若目标丢失，机械臂自动平滑刹停保持姿态并在视野内自动 Re-ID 重捕获。
4. **安全停止与急停**：
   - 正常结束请点击 **「停止 (回默认位)」**，机械臂会平滑返回收纳位并软卸力失能；
   - 紧急情况点击顶栏 **「急停 (HOLD)」** 立即零速锁死当前姿态（不会悬空断力砸机），如需彻底断力请二次确认 **「强制失能」**。

---

## 二次开发扩展

- **接入新机械臂（MotorBridge 支持的电机）**：无需修改代码，放入对应 `.urdf`，复制 `configs/arms/rebot_b601_dm.yaml` 修改关节/姿态/外参配置即可自动出现在前端菜单。
- **接入全新机械臂 SDK**：在 `backend/src/rebot_trackcam/robots/` 继承 `RobotArmBackend` 并添加 `@register_robot_backend("your_sdk")`。
- **新增追踪算法**：在 `backend/src/rebot_trackcam/trackers/` 继承 `BaseTracker` 并添加 `@register_tracker`，实现 `param_specs()` 即可自动在前端生成调参滑块并支持热切换。

更多原理与接口细节请参阅 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。
