# reBot Camera Holder 软件架构设计文档

> **适用平台**：reComputer RK3588 (Armbian / Ubuntu aarch64, RKNPU v0.9.8) · x86_64 开发与测试主机  
> **适用硬件**：UVC 摄像头（动态分辨率 + 热插拔自动重连，默认 720p@30fps）· reBot Arm B601-DM (6+1) · reBot Arm B601-RS (6+1) 及其他串联机械臂  
> **架构定位**：类似 DJI ActiveTrack 的**框选目标 + 相对距离保持**实时视觉伺服系统，前后端一体化 Web 控制台，机械臂与追踪算法双插件化可扩展。  
> **文档更新**：同步涵盖真机实测后的五轴追踪（J1～J5）、NanoTrack 防漂移与全局 Re-ID、防重力下垂、回位软卸力、断电重启自恢复、热插拔摄像头及安全限速预设等全部演进。

---

## 1. 架构总览与设计原则

### 1.1 核心设计原则

1. **配置驱动与硬件无关**：机械臂型号差异（URDF 运动学链、关节轴正负号、连杆尺寸、限位、伺服参与轴集合 `servo_joint_indices`、电机型号/ID、MIT/POS_VEL 增益、相机外参、实机标定立起/收纳姿态）全部收口在 `configs/arms/*.yaml`，换臂型无需改动控制算法代码。
2. **算法与执行双插件化**：追踪算法通过 `@register_tracker` 注册，机械臂驱动通过 `@register_robot_backend` 注册，前端界面选项与可调参数（含阈值滑块）均由后端 Schema 动态下发。
3. **实时链路与 Web 服务彻底解耦**：采帧、视觉推理、视觉伺服控制、CAN/串口总线发送、Web 视频编码各自运行在独立线程/协程中，互不阻塞，始终消费「最新一帧」，将端到端控制延迟压到最低。
4. **安全与控制分离（独立安全守护层）**：底层 `motorbridge` 不具备软件限位与防碰撞保护，所有输出到电机的指令必须强制通过独立的 `SafetyGuard` 过滤器与显式状态机（FSM）。
5. **硬件无关开发与优雅降级**：支持 `MockCameraSource` 与 `MockArmBackend`，且 RKNN 追踪器在无 NPU 环境自动回退至 ONNX CPU / OpenCV，使同一份代码可在 x86 开发机和 RK3588 真机无缝运行和测试。

### 1.2 系统六层分层架构

```mermaid
flowchart TB
    subgraph L1["1. 展示与交互层 (React + TypeScript + Vite 静态托管)"]
        FE_VID["VideoCanvas\nMJPEG 显示 + 鼠标/触控归一化拖拽框选"]
        FE_CTRL["ControlPanel\n启动 / 停止 / 开始追踪 / 暂停追踪 / 急停"]
        FE_HW["HardwarePanel\n机械臂型号与传输层切换 / USB产品名识别 / UVC分辨率切换"]
        FE_ALG["AlgorithmPanel\n追踪算法热切换 / 3档安全限速预设 + 实时倍率 / IBVS与防漂移调参"]
        FE_TEL["TelemetryPanel\n6+1 轴实时角度与软限位 / 误差 / 日志"]
    end

    subgraph L2["2. 服务接口层 (FastAPI + Uvicorn)"]
        API_REST["REST API (/api/*)"]
        API_WS["WebSocket (/ws/telemetry, 20 Hz)"]
        API_MJPEG["MJPEG 视频流 (/api/video/mjpeg)"]
    end

    subgraph L3["3. 运行时编排与状态层 (core/)"]
        FSM["StateMachine\n9 状态显式有限状态机"]
        PIPE["CameraHolderRuntime\n多线程协调器 / 帧叠加 / 软卸力调度 / 遥测快照"]
        LOG["EventLog\n去重事件环形日志"]
    end

    subgraph L4["4. 感知与控制算法层 (camera/ trackers/ kinematics/ control/)"]
        CAM["CameraSource\nUVCCameraSource (支持热插拔自动重连) | MockCameraSource"]
        TRK["TrackerRegistry (BaseTracker)\nNanoTrack RKNN (+HSV防漂移/Re-ID) | YOLOv8n+ByteTrack | CSRT | KCF"]
        KIN["URDFKinematicChain\n纯 Python URDF 解析 / FK / 3×k Jacobian / DLS + 零空间"]
        IBVS["IBVSController + MinJerkTrajectory\n3 通道视觉伺服 / 帧同步 α-β 滤波 / 零速软起步 / 平滑轨迹"]
        SAFE["SafetyGuard\n防前冲门 / 实时限速 / 动态腕锁 / 软限位 / 防撞桌工作空间 / 超差 / 看门狗"]
    end

    subgraph L5["5. 硬件抽象层 (robots/)"]
        REG_ARM["RobotRegistry (RobotArmBackend)"]
        MB["MotorBridgeArmBackend\n单线程 250Hz 总线 / 断电重启自恢复 / kp_scale 软卸力"]
        MOCK_ARM["MockArmBackend\n通用一阶惯性仿真机械臂"]
    end

    subgraph L6["6. 配置与物理硬件层"]
        CFG["configs/app.yaml + configs/arms/*.yaml + URDF"]
        HW_DEV["UVC 摄像头 | RK3588 RKNPU (v0.9.8) | USB-CAN + reBot Arm"]
    end

    L1 <--> L2
    L2 <--> L3
    PIPE --> CAM
    PIPE --> TRK
    PIPE --> IBVS
    PIPE --> SAFE
    IBVS --> KIN
    SAFE --> KIN
    PIPE --> FSM
    PIPE --> LOG
    PIPE --> REG_ARM
    REG_ARM --> MB
    REG_ARM --> MOCK_ARM
    CFG -. 驱动加载 .-> L3
    CFG -. 驱动加载 .-> L4
    CFG -. 驱动加载 .-> L5
    CAM <--> HW_DEV
    TRK <--> HW_DEV
    MB <--> HW_DEV
```

---

## 2. 目录结构与模块职责映射

```text
/data/rebot_ws/camera_holder/
├── configs/
│   ├── app.yaml                              # 全局默认参数（Web端口、相机、安全慢速起步默认参数）
│   └── arms/
│       ├── rebot_b601_dm.yaml                # reBot Arm B601-DM (Damiao 6+1，实机标定姿态，J1~J5五轴追踪)
│       └── rebot_b601_rs.yaml                # reBot Arm B601-RS (RobStride 6+1，J1~J4四轴追踪)
├── docs/
│   └── ARCHITECTURE.md                       # 本文档：软件架构与核心算法设计说明
├── models/
│   ├── nanotrack/                            # backbone_z_127.rknn, backbone_x_255.rknn, head.rknn (+ .onnx)
│   └── yolo/                                 # yolov8n_320.rknn (+ .onnx)
├── vendor/reBotArm_control_py/urdf/          # 官方 DM / RS URDF 源（仅同步 .urdf XML 至 RK3588）
├── backend/
│   ├── pyproject.toml                        # uv 工程配置（Python 3.11-3.12，区分基础依赖与 rk3588 extra）
│   └── src/camera_holder/
│       ├── main.py                           # CLI 与 Uvicorn 入口
│       ├── config.py                         # Pydantic 配置校验模型与 YAML 加载器
│       ├── core/
│       │   ├── state_machine.py              # 9 状态显式 FSM 与按钮权限推导
│       │   ├── pipeline.py                   # 核心运行时 CameraHolderRuntime（视觉线程 + 100Hz 伺服 + 软卸力）
│       │   └── telemetry.py                  # 去重事件日志环形缓冲 EventLog
│       ├── camera/
│       │   ├── base.py                       # CameraSource 抽象基类、FramePacket、设备元信息
│       │   ├── uvc_camera.py                 # V4L2/OpenCV UVC 采帧、rk_hdmirx 过滤、动态切分辨率与热插拔重连
│       │   └── mock_camera.py                # 合成运动目标测试源（带虚拟臂视觉反馈闭环）
│       ├── trackers/
│       │   ├── base.py                       # BaseTracker 抽象基类、TrackResult、前端参数 Schema
│       │   ├── registry.py                   # @register_tracker 插件注册表
│       │   ├── nanotrack_rknn.py             # NanoTrack 三子图 RKNN + 核心区 HSV 防漂移校验 + 全局 Re-ID
│       │   ├── yolo_bytetrack.py             # YOLOv8n (RKNN/ONNX) + ByteTrack 锁定与 HSV 遮挡重捕获
│       │   └── opencv_sot.py                 # OpenCV CSRT / KCF（640px 内部缩放提速）
│       ├── kinematics/
│       │   └── urdf_chain.py                 # 纯 Python URDF 解析、FK、camera_pose、3×k 几何 Jacobian、DLS
│       ├── control/
│       │   ├── ibvs.py                       # 3 通道 IBVS、动态内参、帧同步 α-β 滤波、自运动补偿、零速软起步
│       │   ├── trajectory.py                 # 5 次多项式 Minimum-Jerk 平滑轨迹生成器
│       │   └── safety.py                     # 独立安全守护层（防前冲/动态限速/软限位/工作空间/无下垂超差）
│       ├── robots/
│       │   ├── base.py                       # RobotArmBackend 抽象基类（支持 kp_scale）、USB 产品名扫描器
│       │   ├── registry.py                   # @register_robot_backend 后端注册表
│       │   ├── motorbridge_arm.py            # MotorBridge 250Hz 单线程总线（断电自恢复、MIT kp_scale 软卸力）
│       │   └── mock_arm.py                   # 通用模拟机械臂（支持任意 URDF Profile 与 kp_scale）
│       └── api/
│           ├── routes.py                     # FastAPI REST 路由与前端静态文件托管
│           ├── stream.py                     # 低延迟 MJPEG 视频流（优雅退出）与单帧 JPEG 快照
│           └── ws.py                         # 20 Hz WebSocket 实时遥测推送（优雅退出）
├── frontend/                                 # React 19 + TypeScript + Vite 单页控制后台
│   └── src/
│       ├── App.tsx                           # 主框架、顶栏急停、全局状态与 Toast
│       ├── api/client.ts                     # 强类型 REST 与自动重连 WebSocket 客户端
│       └── components/                       # VideoCanvas / ControlPanel / HardwarePanel / AlgorithmPanel / TelemetryPanel
├── scripts/
│   ├── convert_models_rknn.py                # x86 主机 ONNX -> RK3588 FP16 RKNN 编译工具
│   ├── rk3588_setup_storage.sh               # RK3588 /data 存储与 overlayroot 检测脚本
│   ├── rk3588_deploy.sh                      # 前端打包、代码与模型同步、uv/RKNN 安装、systemd 一键部署
│   └── setup_can.sh                          # RK3588 SocketCAN 1Mbps 拉起与设备巡检脚本
└── tests/                                    # 22 项自动化 pytest 用例（覆盖全模块、安全回归与端到端 API）
```

---

## 3. 多线程实时并发架构

为了保证 720p/1080p 视频推流、WebSocket 连接和视觉推理抖动**绝对不会阻塞**底层机械臂控制与 CAN 总线通信，运行时采用 **1 个异步主线程 + 4 个专用实时工作线程**的解耦架构。

### 3.1 五线程职责与频率

| 线程名称                      | 所在类/文件                                 | 目标频率                    | 核心职责                                                                                        | 数据交换方式                                                                      |
| ------------------------- | -------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| **Main Asyncio**          | `uvicorn` / `api/`                     | 事件驱动 (WS 20Hz)          | HTTP REST 请求处理、WebSocket 广播遥测、MJPEG 异步推送、托管 React 静态页；服务停止时检测 `_running` 快速断开长连接            | 只读原子快照；通过线程安全方法下发控制指令                                                       |
| **Thread 1: Camera**      | `UVCCameraSource` / `MockCameraSource` | 30–60 Hz                | V4L2 `CAP_PROP_BUFFERSIZE=1` 连续抓帧，丢弃旧帧永不排队；连续断流时自动释放失效句柄并重新扫描热插拔 UVC 节点                     | 单槽原子覆写 `_latest: FramePacket`（带单调时间戳与递增 `seq`）                              |
| **Thread 2: Vision**      | `CameraHolderRuntime._vision_loop`     | 跟随相机 (实测 ~30 Hz)        | 检测新帧 `seq` → 执行目标初始化或 `tracker.update()`（含防漂移校验与丢失 Re-ID）→ 按 `mjpeg_fps` 限频绘制帧精确目标框并编码 JPEG | 写入 `_track: _TrackSnapshot`；通过 `Condition` 通知 MJPEG 流新帧就绪                   |
| **Thread 3: Servo & FSM** | `CameraHolderRuntime._servo_loop`      | **100 Hz** (10 ms)      | 状态机调度：Min-Jerk 启停轨迹与轨迹期超差监控、回位软卸力渐变、双看门狗、持久防前冲门控、帧同步 IBVS 计算、SafetyGuard 安全裁剪               | 读 `_track` 与 `arm.get_state()`；调用 `arm.set_command(q_ref, qd_ff, kp_scale)` |
| **Thread 4: Motor Bus**   | `MotorBridgeArmBackend._bus_loop`      | **250 Hz** (实测 ~235 Hz) | **唯一持有** `motorbridge.Controller` 句柄的线程，严格顺序收发 6+1 轴 MIT/POS_VEL 帧与反馈轮询；负责每次使能前的清错与模式重载     | 双缓冲锁交换 `_q_cmd/_qd_cmd/_kp_scale` 与 `_state: ArmTelemetryState`             |

### 3.2 一帧图像到电机执行的实时数据流

```mermaid
sequenceDiagram
    participant CAM as Thread 1: UVC Camera
    participant VIS as Thread 2: Vision/RKNN
    participant SRV as Thread 3: 100Hz Servo+Safety
    participant BUS as Thread 4: 250Hz MotorBridge
    participant WEB as Main: FastAPI + Browser

    CAM->>VIS: FramePacket(bgr, seq, t_mono) [零排队最新槽 / 热插拔自重连]
    VIS->>VIS: NanoTrack RKNN (~8.5-11ms) + HSV 核心外观校验 (+ LOST 全局 Re-ID)
    VIS->>SRV: _TrackSnapshot(bbox_norm, ok, conf, seq, t_mono)
    VIS->>WEB: 帧精确叠加目标框 -> JPEG -> MJPEG Stream

    loop 每 10 ms (100 Hz)
        BUS-->>SRV: ArmTelemetryState(q_meas, qd, tau, rx_age)
        SRV->>SRV: Watchdog + 持久化防前冲门控 (尺度冻结 vs 中心跳变LOST)
        SRV->>SRV: 帧同步 α-β 滤波 + URDF 3×k Jacobian + IBVS + DLS/零空间 -> qdot
        SRV->>SRV: SafetyGuard (speed_scale限速 / 软限位 / 仅锁非伺服腕轴 / 防撞桌 / 超差)
        SRV->>BUS: set_command(q_ref, qd_ff, kp_scale)
    end

    loop 每 4 ms (250 Hz)
        BUS->>BUS: send_mit(q_ref, qd_ff, kp*kp_scale, kd) + gripper hold + poll_feedback
    end

    WEB->>SRV: REST 控制命令 (启动/停止/开始追踪/暂停/框选/限速/急停)
    SRV-->>WEB: 20 Hz WebSocket 遥测快照
```

### 3.3 锁顺序与防死锁约定

系统严格维护锁的粒度与层级：
- `_cap_lock`（相机重配置/热插拔重连）与 `_frame_lock`（最新帧读写）分离，保证读帧不阻塞切分辨率。
- `_tracker_lock` 仅包裹追踪器切换、参数更新与 `_TrackSnapshot` 读写，**永不嵌套获取 `_lock`**。
- `_lock`（`RLock`）保护 FSM 状态转移、轨迹、软卸力计时与控制参数；`_servo_step` 内部仅以极短临界区拷贝 `_tracker_lock` 快照，且软卸力采用非阻塞 10 ms 步进（绝不在持锁状态 `sleep`），随时可被急停毫秒级抢占。
- `_jpeg_cond` 独立通知多路并发 MJPEG 浏览器客户端，避免多个浏览器标签页拖慢视觉推理。

---

## 4. 核心子系统详解

### 4.1 有限状态机（FSM）与按钮能力驱动

位于 `core/state_machine.py`，系统任何时刻处于以下 9 个显式状态之一，禁止非法跳变（例如未立起时拒绝开始追踪、运行中禁止切换机械臂型号）：

```mermaid
stateDiagram-v2
    [*] --> DISCONNECTED
    DISCONNECTED --> IDLE_REST : connect() 连接总线\n(读取实测角，电机未使能)
    IDLE_REST --> MOVING_TO_READY : [启动] 清错+重设模式+使能\nMin-Jerk 平滑立起(含轨迹超差监控)
    MOVING_TO_READY --> READY : 到达 ready_pose (冻结q_ref无下垂)
    READY --> TRACKING : [开始追踪] (零速软起步，需已框选目标)
    TRACKING --> PAUSED : [暂停追踪] (指数平滑刹停锁位)
    PAUSED --> TRACKING : [开始追踪] (恢复伺服)
    TRACKING --> LOST : 外观校验失败 / 置信度低 / 中心跳变\n(指数减速原地保持 + 清空防前冲历史)
    LOST --> TRACKING : 局部或全局 Re-ID 重捕获恢复
    LOST --> PAUSED : 丢失超时 (默认 5s)
    MOVING_TO_READY --> MOVING_TO_REST : [停止]
    READY --> MOVING_TO_REST : [停止] (从当前 q_ref 起步无下沉)
    TRACKING --> MOVING_TO_REST : [停止]
    PAUSED --> MOVING_TO_REST : [停止]
    LOST --> MOVING_TO_REST : [停止]
    MOVING_TO_REST --> IDLE_REST : 到达 rest_pose -> 0.15s稳停\n-> 0.65s Kp软卸力至0 -> disable_all
    IDLE_REST --> DISCONNECTED : 切换臂型/断开连接
    MOVING_TO_READY --> FAULT : 急停 / 总线超时 / 轨迹超差(0.6s)
    MOVING_TO_REST --> FAULT : 急停 / 总线超时 / 轨迹超差(0.6s)
    READY --> FAULT : 急停 / 总线超时 / 跟随超差(0.25s)
    TRACKING --> FAULT : 急停 / 总线超时 / 跟随超差(0.25s)
    PAUSED --> FAULT : 急停 / 总线超时 / 跟随超差(0.25s)
    FAULT --> READY : [清除故障]
    FAULT --> MOVING_TO_REST : [停止] 安全回位
    FAULT --> IDLE_REST : [强制失能] (二次确认)
```

`StateMachine.capabilities(has_target)` 会在每次遥测快照中直接输出布尔权限集合（`can_switch_arm`、`can_startup`、`can_stop`、`can_start_tracking`、`can_pause_tracking`、`can_clear_fault`、`can_select_target`），前端直接据此控制按钮灰置与交互提示，保证前后端状态机规则**单一事实来源**。

---

### 4.2 摄像头采集、动态分辨率与热插拔自恢复

位于 `camera/uvc_camera.py` 与 `camera/mock_camera.py`：

1. **RK3588 设备智能过滤**：扫描 `/sys/class/video4linux/video*`，通过设备名自动排除板载非 UVC 节点（`rk_hdmirx`、`rkisp`、`rkvdec`、`rkvenc`、`rga` 等），并通过 `v4l2-ctl --info` 的 `Device Caps` 段排除 UVC 伴生 `Metadata Capture` 节点，确保列表只展示真实的视频采集节点（如当前 RK3588 上 `1080P USB Camera` 对应的 `/dev/video2`）。
2. **真实能力探测与 MJPG 协商**：解析 `v4l2-ctl --list-formats-ext` 得到该摄像头真实支持的分辨率、像素格式与帧率，默认优先协商 `MJPG` FourCC（实测 `1080P USB Camera` 在 1280×720 下稳定达到 **29.8–30.1 FPS**）。
3. **USB 热插拔自动重连**：当用户拔掉旧摄像头、换插新摄像头导致内核分配新 `/dev/video*` 节点时，采集循环在连续读帧失败达到阈值后，会自动释放失效 V4L2 句柄、重新枚举可用 UVC 设备并按当前分辨率重新打开推流，无需重启后台服务。
4. **动态分辨率与坐标系无关性**：
   - 前后端所有选框与追踪框全部采用**归一化坐标 `[x1, y1, x2, y2] ∈ [0, 1]`**，前端 `VideoCanvas` 自动剔除 `object-contain` 黑边后再归一化。
   - 切换分辨率时，`CameraIntrinsics.from_hfov(width, height, hfov_deg)` 自动重算 `(fx, fy, cx, cy)`，使 IBVS 角度误差与分辨率解耦；同时自动暂停追踪并重置像素级追踪器状态。

---

### 4.3 可插拔追踪算法体系（含 NanoTrack 防漂移与全局 Re-ID）

位于 `trackers/`，所有算法统一继承 `BaseTracker` 并通过 `@register_tracker` 注册到全局注册表：

```python
class BaseTracker(ABC):
    tracker_id: ClassVar[str]        # 唯一标识，如 "nanotrack_rknn"
    display_name: ClassVar[str]      # 前端下拉展示名
    description: ClassVar[str]       # 前端说明文案
    backend_tag: ClassVar[str]       # "RKNN NPU" | "ONNX CPU" | "OpenCV CPU"

    def init(self, frame_bgr, bbox_xyxy) -> bool: ...
    def update(self, frame_bgr) -> TrackResult: ...
    @classmethod
    def param_specs(cls) -> list[TrackerParamSpec]: ...  # 驱动前端自动渲染参数滑块
```

内置 4 种算法，支持 Web 后台**热切换**（仅在真正切换不同算法时自动用当前框重初始化新算法；拖动当前算法的参数滑块时**绝不覆盖**已锚定的初始目标模板）：

| 算法 ID | 执行后端与降级链 | 特点与适用场景 | RK3588 实测耗时 |
|---|---|---|---|
| `nanotrack_rknn` | **RKNN NPU (FP16 三子图)** → ONNX CPU → OpenCV Nano → CSRT | **默认推荐**：通用任意物体单目标追踪 + **核心区 HSV 双门限防漂移** + **丢失后全图颜色反投影/粗网格 Re-ID 重捕获** | **8.5–11 ms** (~100 FPS) |
| `yolo_bytetrack_rknn` | **RKNN NPU (YOLOv8n-320 FP16)** → ONNX CPU → 640px CSRT | **常见物体强抗遮挡**：每帧全图检测（COCO 80 类，含人/瓶子/水杯/手机等）+ 两阶段 ByteTrack 关联 + 同类别 HSV Re-ID；非 COCO 目标自动切换至加速版 CSRT | **17.8 ms** (56.3 FPS) |
| `csrt` | OpenCV CPU（>640px 自动内部缩放） | 经典高精度相关滤波 SOT，尺度变化稳定，零模型文件依赖 | **36.7 ms** (720p) |
| `kcf` | OpenCV CPU（>640px 自动内部缩放） | 经典轻量相关滤波 SOT，零模型依赖，适合低算力基线对比 | **47.3 ms** (720p) |

#### NanoTrack 防漂移与全局 Re-ID 机制（`trackers/nanotrack_rknn.py`）
真机实测发现纯 Siamese 追踪器在目标离开画面后，仍会对椅背/墙面等背景报出 `0.75–0.98` 的假高分导致搜索窗永久漂移。为此在 NanoTrack 中引入两层增强：
1. **双门限核心外观校验**：
   - `init()` 时裁剪初始框内缩 14% 的核心区域（排除边缘手指与背景），计算 L1 归一化 HSV 2D 色调-饱和度直方图（18×8）和 1D 亮度直方图（16-bin），永久锚定为初始目标指纹；
   - `update()` 实时计算候选框核心区与初始指纹的 **Bhattacharyya 相似度**（彩色目标按 `0.80·HS + 0.20·V` 加权，黑白/低饱和目标自动按 `0.35·HS + 0.65·V` 加权）；
   - 同时要求 `raw_score >= score_thresh`（默认 `0.60`）且 `app_sim >= appearance_thresh`（默认 `0.55`，前端「外观防漂移阈值」滑块实时可调，设 `0.0` 可关闭）；任一不通过即判 `NanoTrack (LOST)` 并**冻结搜索中心**，绝不漂移锁错背景。
2. **丢失后全图重捕获（Global Re-ID）**：
   - `init()` 时同时对比核心区与外围背景环构建前景/背景对比 HS 查找表（强化目标独有颜色、抑制背景颜色）；
   - 进入 `LOST` 后每 2 帧将画面缩至 320px 做颜色反投影 + 目标尺寸盒滤波提取 Top-2 峰值（辅以 3×2 粗网格轮巡覆盖无色物体），送入 RKNN NPU NanoTrack + 严格双门限（得分 ≥ `0.72`、外观 ≥ `0.62`、尺寸畸变过滤）双重复核，实测目标跨 860 px 重现后 1 帧精准锁回（中心误差 `5.3 px`）。

> **RK3588 NPU 专项工程优化**：
> - **三子图拆分与零拷贝**：将 Backbone 拆为 `backbone_z_127.rknn`（初始化 1 次）与 `backbone_x_255.rknn`（每帧 1 次），配置 `mean=0, std=1` 直接接收 `uint8 NHWC` 图像；`head.rknn` 显式输入 `NHWC` 特征图消除格式转换告警。
> - **`rknnlite` 全局日志污染修复**：在 `RKNNLite` 加载与初始化后调用 `_restore_std_logging()`，修复其篡改 Python `logging._nameToLevel` 导致的 Uvicorn 崩溃。

---

### 4.4 纯 Python URDF 运动学引擎

位于 `kinematics/urdf_chain.py`。官方 URDF 中 **reBot Arm B601-DM 与 B601-RS 全部 6 个关节旋转轴符号相反、连杆长度不同、J2/J3 限位相反**（DM 为 `[-3.14, 0]`，RS 为 `[0, 3.14]`）。

`URDFKinematicChain` 直接使用 Python 标准库 `xml.etree.ElementTree` 解析当前 Profile 指定的 URDF 文件，无需在 ARM 板端编译 Pinocchio：
- 从 `base_link` 回溯到 `camera_mount_link`（`link6`），提取各关节 `origin (xyz, rpy)`、任意 3D `axis` 与 `limit (lower, upper)`。
- 用罗德里格斯公式构造正运动学变换，叠加腕部相机外参 `T_cam_mount`（`xyz: [0, 0, 0.18]`, `rpy: [0, 0, π/2]`），精确计算 OpenCV 光学坐标系 `(p_cam, R_opt)`（`+x` 右、`+y` 下、`+z` 光轴朝前）。
- 解析计算光学系下的 `6×k` 几何雅可比（$J_v = \mathbf{z}_i \times (\mathbf{p}_{\text{cam}} - \mathbf{p}_i)$，$J_\omega = \mathbf{z}_i$），并按 `servo_joint_indices` 动态提取 **`3×k` 任务雅可比 $J_{\text{task}}$**（对应 $[v_z, \omega_x, \omega_y]^T$），与数值差分雅可比一致性误差 `< 1e-6`。

---

### 4.5 3 通道 IBVS 视觉伺服、五轴协同与平滑轨迹

位于 `control/ibvs.py` 与 `control/trajectory.py`：

1. **可配置伺服关节分工（B601-DM 五轴 J1～J5 协同 / B601-RS 四轴 J1～J4）**：
   - **reBot Arm B601-DM** 当前配置 `servo_joint_indices: [0, 1, 2, 3, 4]`：
     - **J1（底座偏航）+ J5（腕部偏航）**：在立起位 J5 产生纯相机偏航（`w_y = +1.000, w_z = 0.000` 零滚转），与 J1 约 50/50 协同完成平滑灵敏的水平追踪；
     - **J2～J4**：在同一竖直平面内协同完成上下俯仰与沿光轴前后跟距；
     - **J6**：严格锁定在立起位（`0.7°`），保持画面地平线水平不歪斜；
     - **2 维零空间冗余（5 关节控 3 维任务）**：在不影响镜头瞄准和距离的前提下，同时将肘部（J2～J4）与腕部偏航（J5）柔和拉回舒适的 `ready_pose`。
   - **reBot Arm B601-RS** 默认配置 `servo_joint_indices: [0, 1, 2, 3]`（锁定 J5/J6），均可直接在对应 YAML 随时切换。
2. **单周期控制律（100 Hz，帧同步更新）**：
   - **归一化误差**：$e_u = (u_c - u_{\text{ref}}) / f_x$，$e_v = (v_c - v_{\text{ref}}) / f_y$，$e_s = \ln(h / h_{\text{ref}})$。
   - **帧同步 $\alpha\text{-}\beta$ 滤波（稳态一维匀速卡尔曼特例）**：仅在收到**新视觉帧**时按真实帧间隔 `m_dt` 更新三路 `AlphaBetaFilter` 与关节实测差分 $\dot{q}_{\text{frame}}$，彻底避免 30 Hz 视觉与 100 Hz 伺服异步时在帧间反复差分注入正反馈震荡。
   - **死区 + 3 通道任务速度 + DLS 逆解 + 零空间稳姿**：
     $$\mathbf{v}_{\text{task}} = \begin{bmatrix} -k_{\text{scale}}\,e_s \\ -k_{\text{pitch}}\arctan(e_v) \\ +k_{\text{yaw}}\arctan(e_u) \end{bmatrix}, \quad J^{\#} = J^T(JJ^T + \lambda^2 I)^{-1}$$
     $$\dot{\mathbf{q}}_{\text{sub}} = J^{\#} \mathbf{v}_{\text{task}} + (I - J^{\#} J)\cdot k_{\text{null}}(\mathbf{q}_{\text{ready}} - \mathbf{q}_{\text{sub}})$$
   - **零速软起步 + 指令低通**：每次进入追踪/恢复追踪前将速度滤波状态归零，再经一阶低通（`cmd_tau_s`，默认 `0.14 s`）平滑加速；暂停或 `LOST` 时按同一时间常数指数平稳刹停。
   - **真机安全起步默认参数（`configs/app.yaml`）**：`speed_scale: 0.30`（30% 限速），`k_yaw: 0.90`, `k_pitch: 0.90`, `k_scale: 0.45`, `ff_gain: 0.0`, `pred_s: 0.0`, `deadband_deg: 1.0`, `deadband_scale: 0.04`, `cmd_tau_s: 0.14`；前端提供 **慢速调试 (25%) / 标准平稳 (55%) / 快速响应 (100%)** 三档一键切换与 `10%–100%` 实时滑块。
3. **B601-DM 实机标定姿态与 Minimum-Jerk 无下沉启停**：
   - **实机标定姿态（`configs/arms/rebot_b601_dm.yaml`）**：
     - 收纳位 `rest_pose`：`[88.8°, 3.8°, 0.3°, -0.6°, -0.2°, -4.9°]`
     - 立起位 `ready_pose`：`[88.6°, -28.4°, -59.2°, 26.9°, -2.0°, 0.7°]`（末端相机约 `(0.00, 0.25, 0.45) m`，光轴几乎水平朝前、仰角 `+3.9°`）
     - 夹爪保持位 `gripper.hold_position`：`53.1°`（`0.9268 rad`）
   - **Minimum-Jerk 平滑轨迹**：5 次多项式 $q(s) = q_0 + \Delta q (10s^3 - 15s^4 + 6s^5)$，默认最大速度 `0.35 rad/s`，起止速度与加速度严格为零。
   - **消除停止瞬间下沉**：点击「停止」时，在电机正常使能状态下轨迹起点取**当前持续下发指令 `self._q_ref`**（而非受重力静差下垂的实测角 `arm_st.q`），保证 MIT 托举力矩完全连续、零阶跃跌落；到达 `rest_pose` 后执行 `0.15s` 稳停 + `0.65s` 刚度软卸力（`kp_scale: 1.0 → 0.0`，保留阻尼 `Kd` 缓降）再失能。

---

### 4.6 独立安全守护层（SafetyGuard）

位于 `control/safety.py`，针对真机关键风险设立 6 道硬保护：

| 保护机制 | 触发条件 / 约束参数 | 执行动作 |
|---|---|---|
| **1. 分级防前冲门控 (Anti-Lunge)** | 置信度 `< min_confidence`、单帧 $\|\Delta \ln h\| > 0.15$、或框中心跳变 $> 0.5\times$ 对角线；门控决策在 100 Hz 周期内持久化至下一视觉帧 | 仅尺度突变（`Δln h`）时**只冻结前后推拉通道**（允许继续左右/俯仰跟随，防高频震荡）；中心跳变/低置信度转 `LOST` 并减速保持；进入 `LOST` 自动清空旧历史框，确保 Re-ID 跨屏找回不卡死 |
| **2. 实时限速与加速度限幅** | `qdot_max`（B601-DM：`[1.2, 0.7, 0.7, 0.8, 0.8, 0.5] rad/s`）、`qddot_max` 实时乘以 `speed_scale` (`0.05–1.0`) | 每周期硬截断每轴最大速度与加速度，前端拖动限速滑块立即生效 |
| **3. 软限位、J1 防绕线与动态腕锁** | URDF 硬限位内缩 `5°`（`0.087 rad`）；B601-DM `J1` 软限位 `±152°`（围绕 `88.6°` 留出 `±63°` 转角）；J5 软限位 `±85°` | 触界屏蔽向外速度、允许向内回退；自动按 `servo_joint_indices` 仅锁定未参与伺服的腕部轴（DM 仅锁 J6，放行 J5） |
| **4. 圆柱工作空间与防撞桌** | 通过 FK 预判下一步相机坐标：$r \in [0.15, 0.65]\text{ m}$，$z \ge 0.14\text{ m}$ | 越界时冻结平面推拉 `J2–J4`（保留 J1 偏航）；若启用 J5 且 J5 摆动仍导致越界则一并冻结 J5 |
| **5. 无下垂跟随超差监控** | 取消 `READY/PAUSED/LOST` 下的无条件积分泄漏；`TRACKING` 仅做死区防饱和；超差 $> 0.18\text{ rad}$ (`10.3°`) 持续 `0.25 s`（轨迹期容差 `0.36 rad` 持续 `0.6 s`） | 彻底消除纯 PD 重力静差导致的夹爪缓慢下垂；真堵转或电机未上电快速触发 `FAULT` 锁位报警 |
| **6. 无抱闸安全急停 & 双看门狗** | CAN/串口超时 `> 200 ms` 或视频超时 `> 600 ms`；或点击 Web 急停 | **急停默认零速锁死当前位置 (`HOLD`)** 防止无抱闸砸机；仅在软卸力回 `rest_pose` 后自动失能，或由用户二次确认强制失能 |

---

### 4.7 机械臂硬件抽象与 MotorBridge 驱动

位于 `robots/base.py`、`robots/motorbridge_arm.py` 与 `robots/mock_arm.py`：

- **统一多传输层支持**：一个后端无缝切换 `dm-serial`（实机达妙串口桥 `/dev/ttyACM0` @ 921600）、`socketcan`（`can0`）、`dm-device`（达妙原生 CANFD）和 `mock`（离线仿真）。
- **智能串口扫描防混淆**：`scan_bus_devices()` 读取 `/sys/class/tty/*/device/product` 展示真实 USB 设备名（区分达妙 `HDSC CDC Device` 与新摄像头自带的虚拟串口 `/dev/ttyACM1`），并排除 `2e88:4603` 对 `dm-device` 的误识别。
- **断电重启鲁棒使能**：每次 `enable()` 都在总线线程内顺序执行 `clear_error() → ensure_mode() → 实时回读并同步 q_cmd=q_meas → 逐轴 enable() → enable_all()`，彻底解决机械臂单独断电重开后未切回 MIT 模式导致不动与超差的问题。
- **MIT 增益与软卸力接口**：
  - B601-DM 实机调优 MIT 参数：`J1=80/6`、`J2=120/8`、`J3=120/8`、`J4=35/2.5`、`J5=24/2`、`J6=24/2`、`J7=8/1`。
  - `set_command(q_ref, qd_ff, gripper_pos, kp_scale=1.0)` 支持实时缩放各轴（含夹爪）的 MIT 位置刚度 $K_p \cdot k_{\text{scale}}$ 而保持阻尼 $K_d$ 不变，实现回位后的平稳软着陆失能。
- **Mock 视觉闭环**：在 `mock` 臂 + `mock` 相机组合下，`_mock_arm_visual_offset()` 将模拟机械臂运动反投影回虚拟画面，离线即可完整演示闭环跟踪收敛。

---

## 5. 前后端通信协议与 Web 控制台

### 5.1 REST API 接口清单

| 分类 | 方法与路径 | 说明 |
|---|---|---|
| 系统状态 | `GET /api/status` | 获取完整系统快照（FSM、权限、关节、相机、追踪器、误差、日志） |
| 机械臂管理 | `GET /api/arms/profiles` | 列出所有 YAML 臂型 Profile 与带 USB 设备名的本机 CAN/串口扫描结果 |
| 机械臂切换 | `POST /api/arms/select` | 切换臂型（DM/RS）、传输层、通道、控制模式、6+1 夹爪开关（仅限停机态） |
| 机械臂动作 | `POST /api/arm/startup` | **启动**：连接 + 清错重设模式使能 + 平滑立起至 `ready_pose` |
| 机械臂动作 | `POST /api/arm/stop` | **停止**：从当前 `q_ref` 平滑回 `rest_pose` + 稳停软卸力失能（幂等） |
| 安全控制 | `POST /api/arm/estop` | **急停**：默认零速锁位 `HOLD`（瞬间抢占软卸力）；`force_disable=true` 强制断力 |
| 安全控制 | `POST /api/arm/clear_fault` | 清除故障状态 |
| 摄像头管理 | `GET /api/camera/devices` | 列出过滤后的 UVC 摄像头及 V4L2 真实支持分辨率列表 |
| 分辨率切换 | `POST /api/camera/config` | 实时切换设备与分辨率/帧率（自动缩放内参） |
| 追踪器管理 | `GET /api/trackers` | 列出所有已注册追踪器插件及其动态参数 Schema（含外观防漂移阈值） |
| 算法切换 | `POST /api/trackers/select` | 热切换追踪算法，或在线微调当前算法参数（调参不破坏现有目标模板） |
| 目标框选 | `POST /api/tracking/target` / `DELETE` | 提交归一化选框 `[x1,y1,x2,y2]` 初始化追踪器 / 清除目标框 |
| 追踪启停 | `POST /api/tracking/start` / `pause` | **开始追踪** / **暂停追踪** |
| 在线调参 | `POST /api/control/params` | 实时修改 `speed_scale` 限速倍率、距离保持开关、IBVS 增益、死区、滤波时间常数与启停速度 |
| 视频流 | `GET /api/video/mjpeg` & `/snapshot.jpg` | 低延迟带框 MJPEG 实时流与单帧 JPEG 抓拍 |
| 实时遥测 | `WS /ws/telemetry` | 20 Hz JSON 持续推送完整状态快照 |

### 5.2 前端交互与零相位延迟显示机制

- **服务端帧精确画框 + 客户端透明交互层**：追踪目标框（含角标、中心点、状态配色、标签、置信度与推理耗时）在 Vision 线程中**直接绘制在当前帧上再编码为 MJPEG**，确保视频与目标框 **0 ms 相位差**；前端 `VideoCanvas` 仅负责鼠标/触控拖拽预览虚线框，松手后提交归一化坐标。
- **零 Node.js 板端部署**：前端在开发机执行 `npm run build` 编译为纯静态文件 `frontend/dist/`（gzip 后 ~79 KB），由 RK3588 上的 FastAPI 直接托管，板端无需安装 Node.js。

---

## 6. 二次开发与扩展指南

### 6.1 接入一款新型机械臂

**场景 A：基于 MotorBridge 支持的电机（Damiao / RobStride / MyActuator / HighTorque）**  
**无需修改任何 Python 或前端代码**，只需：
1. 将新机械臂的 `.urdf` 放入目录；
2. 复制 `configs/arms/rebot_b601_dm.yaml` 为 `configs/arms/<new_arm>.yaml`，修改 `id`、`display_name`、`urdf_path`、`ready_pose`、`rest_pose`、`servo_joint_indices`、`camera_extrinsic`、`joints` 与 `safety` 参数；
3. 重启服务，前端「机械臂型号」下拉菜单自动出现新机型，URDF 运动学与安全护栏全部自动生效。

**场景 B：非 MotorBridge 的全新驱动 SDK（如 ROS2 / CANopen / 自定义协议）**
1. 在 `backend/src/camera_holder/robots/` 新建驱动文件，继承 `RobotArmBackend` 实现 `connect / disconnect / enable / disable / set_command(..., kp_scale=1.0) / hold_current_position / get_state`；
2. 用 `@register_robot_backend("my_sdk")` 装饰该类并在 `robots/__init__.py` 导入；
3. 在对应机械臂 YAML 中设置 `backend: my_sdk` 即可。

### 6.2 新增一种视觉追踪算法

1. 在 `backend/src/camera_holder/trackers/` 新建文件（如 `vittrack_rknn.py`），继承 `BaseTracker` 并加上 `@register_tracker`：
   ```python
   @register_tracker
   class MyCustomTracker(BaseTracker):
       tracker_id = "my_custom"
       display_name = "My Custom Tracker (RKNN)"
       description = "自定义追踪器描述"
       backend_tag = "RKNN NPU"

       @classmethod
       def param_specs(cls) -> list[TrackerParamSpec]:
           return [TrackerParamSpec("thresh", "置信度阈值", "float", 0.6, 0.1, 0.95, 0.05)]

       def init(self, frame_bgr, bbox_xyxy) -> bool: ...
       def update(self, frame_bgr) -> TrackResult: ...
   ```
2. 在 `trackers/__init__.py` 导入该模块；
3. 重启后，Web 后台「追踪算法」下拉菜单与对应参数滑块将自动生成并支持热切换。

---

## 7. RK3588 部署与验证架构

```mermaid
flowchart LR
    subgraph Dev["x86_64 开发主机"]
        CODE["backend/ + frontend/ + configs/"]
        FE_B["npm run build\n-> frontend/dist/"]
        CONV["scripts/convert_models_rknn.py\nrknn-toolkit2 2.5.0 -> FP16 .rknn"]
        TEST["uv run pytest ../tests\n(22 项自动化测试)"]
    end

    subgraph RK["reComputer RK3588 (192.168.8.129)"]
        DIR["/data/camera_holder/\n├── backend/.venv (uv Python 3.11)\n├── frontend/dist/\n├── configs/ + urdf/\n├── models/ (*.rknn, 10.2 MB)\n└── lib/librknnrt.so (v2.5.0)"]
        SVC["systemd: camera-holder.service\n监听 0.0.0.0:8000 (TimeoutStopSec=5)"]
        NPU["RKNPU v0.9.8\nNanoTrack ~9ms | YOLOv8n ~18ms"]
    end

    CODE --> FE_B
    CODE --> TEST
    FE_B -- "scripts/rk3588_deploy.sh (rsync)" --> DIR
    CONV -- "仅同步 .rknn" --> DIR
    DIR --> SVC
    SVC <--> NPU
```

- **环境隔离与存储策略**：RK3588 Armbian 默认 Python 为 `3.14.4`，部署脚本通过 `uv` 在 `/data/camera_holder/uv-python` 与 `.venv` 内建立独立的 **Python 3.11** 运行环境（满足 `motorbridge 0.6.1`、`rknn-toolkit-lite2 2.5.0`、`opencv-contrib 4.14.0`、`onnxruntime 1.32.0` 的 aarch64 兼容交集），通过软链 `/usr/lib/librknnrt.so` 提供 NPU 动态库，并将下载缓存定向至 `/tmp` 内存盘，不污染根分区。
- **质量保障**：`tests/` 提供 5 组 **22 项无硬件自动化测试**（URDF 正逆运动学与数值雅可比、IBVS 闭环与安全护栏、重力静差无下垂、限速与零速软起步、J5 启用与 J6 锁死、停止回位连续性与软卸力、4 种追踪器运动跟踪 + NanoTrack 防漂移与全局 Re-ID、状态机迁移、FastAPI 全链路端到端），本地 3.6 秒即可跑完回归测试。

---

## 8. 真机联调关键问题与演进记录

为便于后续维护与二次调优，以下汇总在 RK3588 + reBot Arm B601-DM 实机联调中发现并固化的关键工程修复：

| 现象 | 根因定位 | 架构级修复 |
|---|---|---|
| 立起后夹爪缓慢朝下垂 | 无条件 `integrator_leak_hz` 不断追逐纯 PD 重力静差，导致 `q_ref` 每 10 ms 向下蠕动 | `READY/PAUSED/LOST` 冻结 `q_ref`；仅在 `TRACKING` 启用死区防饱和；上调 DM 臂 J2～J6 MIT 刚度阻尼 |
| 初始追踪机械臂剧烈晃动 | 低帧率视觉与 100 Hz 伺服异步前馈注入正反馈 + 尺度防前冲门未跨周期持久化导致 15 Hz `TRACKING↔LOST` 抖动 + 仿真高增益 | 帧同步 `m_dt` 更新 $\alpha\text{-}\beta$ 与自运动差分 + 持久化门控决策（尺度突变仅冻前后轴）+ 零速软起步 + 前端 3 档安全限速预设（默认 30%） |
| 机械臂断电重开后报跟随超差 `76.9°` | 缓存 `_mode_configured=True` 跳过重新 `ensure_mode`，重上电电机默认退出 MIT 模式 | 每次 `enable()` 完整执行 `clear_error → ensure_mode → 逐轴 enable → enable_all` + 轨迹期超差快速检测 |
| 热插拔换 USB 摄像头后前端黑屏 | 新摄像头分配到新节点 `/dev/video2`，采集线程未释放已失效的旧 `/dev/video1` 句柄 | `UVCCameraSource` 连续读帧失败自动释放句柄并重新枚举可用 UVC 节点 |
| 点击「停止」时夹爪段突然下沉 | 回位轨迹起点误取受重力静差下垂的实测角 `arm_st.q`（瞬间力矩归零）+ 到位瞬间硬 `disable_all` | 起点改为当前持续指令 `self._q_ref`（零力矩阶跃）+ 到位后 `0.15s` 稳停 + `0.65s` `kp_scale: 1→0` 软卸力着陆 |
| NanoTrack 丢目标后改追背景物体 | Siamese 局部搜索在空背景仍给 `0.83–0.98` 假高分 + `score_thresh=0.35` 过低 + 无全图找回 | 核心区 HSV 双门限防漂移校验（冻结搜索窗不漂移）+ 前景/背景反投影全局 Re-ID + 调参不覆盖初始模板 + 丢失清空防前冲历史 |
| 追踪仅用 J1～J4，需要腕部协同偏航 | `servo_joint_indices` 固定 4 轴且 `SafetyGuard` 硬编码锁定 J5/J6 | B601-DM 启用 `servo_joint_indices: [0,1,2,3,4]`，`SafetyGuard` 动态仅锁非伺服腕轴（保留 J6 水平锁位） |
