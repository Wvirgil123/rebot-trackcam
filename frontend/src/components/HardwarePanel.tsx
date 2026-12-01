import React, { useEffect, useState } from "react";
import { Camera, Cpu, RefreshCw } from "lucide-react";
import { ArmProfilesPayload, CameraDevicesPayload, StatusSnapshot } from "../api/client";

interface Props {
  status: StatusSnapshot | null;
  armPayload: ArmProfilesPayload | null;
  camPayload: CameraDevicesPayload | null;
  busy: boolean;
  onApplyArm: (cfg: {
    profile_id: string;
    transport: string;
    channel: string;
    gripper_enabled: boolean;
    arm_control_mode: string;
  }) => void;
  onRefreshHardware: () => void;
  onApplyCamera: (cfg: { device: string; width: number; height: number; fps: number }) => void;
}

export const HardwarePanel: React.FC<Props> = React.memo(({
  status,
  armPayload,
  camPayload,
  busy,
  onApplyArm,
  onRefreshHardware,
  onApplyCamera,
}) => {
  const [profileId, setProfileId] = useState("rebot_b601_dm");
  const [transport, setTransport] = useState("mock");
  const [channel, setChannel] = useState("/dev/ttyACM0");
  const [gripperEnabled, setGripperEnabled] = useState(true);
  const [controlMode, setControlMode] = useState("mit");

  const [camDev, setCamDev] = useState("mock");
  const [resKey, setResKey] = useState("1280x720");

  useEffect(() => {
    if (!armPayload) return;
    setProfileId(armPayload.active_profile_id);
    setTransport(armPayload.active_transport);
    setChannel(armPayload.active_channel);
    setGripperEnabled(armPayload.gripper_enabled);
    setControlMode(armPayload.arm_control_mode);
  }, [armPayload]);

  useEffect(() => {
    if (!camPayload?.active) return;
    if (camPayload.active.device) setCamDev(camPayload.active.device);
    if (camPayload.active.width && camPayload.active.height) {
      setResKey(`${camPayload.active.width}x${camPayload.active.height}`);
    }
  }, [camPayload]);

  const canSwitchArm = status?.capabilities.can_switch_arm ?? true;
  const selectedProfile = armPayload?.profiles.find((p) => p.id === profileId);
  const selectedCam = camPayload?.devices.find((d) => d.device === camDev) ?? camPayload?.devices[0];

  const handleProfileChange = (newId: string) => {
    setProfileId(newId);
    const p = armPayload?.profiles.find((x) => x.id === newId);
    if (p) {
      if (transport !== "mock") {
        setTransport(p.default_transport);
        setChannel(p.default_channel);
      }
      setControlMode(p.arm_control_mode);
      setGripperEnabled(p.has_gripper);
    }
  };

  const handleResolutionChange = (newResKey: string) => {
    setResKey(newResKey);
    const [w, h] = newResKey.split("x").map(Number);
    if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return;
    const opt = selectedCam?.resolutions.find((r) => r.width === w && r.height === h);
    const fps = opt?.fps_list?.includes(30) ? 30 : opt?.fps_list?.[0] ?? 30;
    onApplyCamera({ device: camDev, width: w, height: h, fps });
  };

  const handleCamDevChange = (newDev: string) => {
    setCamDev(newDev);
    const dev = camPayload?.devices.find((d) => d.device === newDev);
    const preferred =
      dev?.resolutions.find((r) => r.width === 1280 && r.height === 720) ?? dev?.resolutions[0];
    const w = preferred?.width ?? 1280;
    const h = preferred?.height ?? 720;
    const fps = preferred?.fps_list?.includes(30) ? 30 : preferred?.fps_list?.[0] ?? 30;
    setResKey(`${w}x${h}`);
    onApplyCamera({ device: newDev, width: w, height: h, fps });
  };

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Cpu size={15} />
            机械臂硬件配置
          </div>
          <button className="btn btn-sm" onClick={onRefreshHardware} title="重新扫描 USB-CAN 与摄像头">
            <RefreshCw size={12} />
            扫描设备
          </button>
        </div>

        <div className="field">
          <label className="field-label">
            <span>机械臂型号</span>
            {!canSwitchArm && <span style={{ color: "var(--amber)" }}>请先停止再切换</span>}
          </label>
          <select
            value={profileId}
            disabled={!canSwitchArm || busy}
            onChange={(e) => handleProfileChange(e.target.value)}
          >
            {(armPayload?.profiles ?? []).map((p) => (
              <option key={p.id} value={p.id}>
                {p.display_name}
              </option>
            ))}
          </select>
        </div>

        <div className="field-row">
          <div className="field">
            <label className="field-label">总线传输方式</label>
            <select
              value={transport}
              disabled={!canSwitchArm || busy}
              onChange={(e) => {
                const t = e.target.value;
                setTransport(t);
                if (t === "mock") setChannel("mock://sim");
                else if (t === "socketcan") setChannel("can0");
                else if (t === "dm-serial") setChannel("/dev/ttyACM0");
                else if (t === "dm-device") setChannel("usb2canfd-dual:0");
              }}
            >
              {(selectedProfile?.supported_transports ?? ["dm-serial", "socketcan", "dm-device", "mock"]).map(
                (t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                )
              )}
            </select>
          </div>

          <div className="field">
            <label className="field-label">控制模式</label>
            <select
              value={controlMode}
              disabled={!canSwitchArm || busy}
              onChange={(e) => setControlMode(e.target.value)}
            >
              <option value="mit">MIT (推荐·带速度前馈)</option>
              <option value="posvel">POS_VEL</option>
            </select>
          </div>
        </div>

        <div className="field">
          <label className="field-label">通道 / 设备节点</label>
          <input
            type="text"
            value={channel}
            disabled={!canSwitchArm || busy || transport === "mock"}
            onChange={(e) => setChannel(e.target.value)}
            placeholder="/dev/ttyACM0 或 can0"
          />
          {canSwitchArm && armPayload && armPayload.detected_devices.length > 0 && (
            <div className="chip-list">
              {armPayload.detected_devices.map((d) => (
                <button
                  key={`${d.transport}:${d.channel}`}
                  className="chip-btn"
                  title={d.description}
                  onClick={() => {
                    setTransport(d.transport);
                    setChannel(d.channel);
                  }}
                >
                  {d.transport}: {d.channel}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="toggle-row">
          <span>启用第 7 轴夹爪 (6+1 轴)</span>
          <input
            type="checkbox"
            checked={gripperEnabled}
            disabled={!canSwitchArm || busy}
            onChange={(e) => setGripperEnabled(e.target.checked)}
          />
        </div>

        <button
          className="btn btn-sm"
          style={{ width: "100%" }}
          disabled={!canSwitchArm || busy}
          onClick={() =>
            onApplyArm({
              profile_id: profileId,
              transport,
              channel,
              gripper_enabled: gripperEnabled,
              arm_control_mode: controlMode,
            })
          }
        >
          应用机械臂配置
        </button>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Camera size={15} />
            UVC 摄像头与分辨率
          </div>
        </div>

        <div className="field">
          <label className="field-label">摄像头设备</label>
          <select value={camDev} disabled={busy} onChange={(e) => handleCamDevChange(e.target.value)}>
            {(camPayload?.devices ?? []).map((d) => (
              <option key={d.device} value={d.device}>
                {d.name}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label className="field-label">
            <span>分辨率 (实时切换)</span>
            <span className="mono">{status?.camera.measured_fps ?? 0} fps</span>
          </label>
          <select value={resKey} disabled={busy} onChange={(e) => handleResolutionChange(e.target.value)}>
            {(selectedCam?.resolutions ?? []).map((r) => {
              const key = `${r.width}x${r.height}`;
              const maxFps = r.fps_list && r.fps_list.length > 0 ? Math.max(...r.fps_list) : 30;
              return (
                <option key={key} value={key}>
                  {r.width} × {r.height} ({r.formats.join("/")}, max {maxFps}fps)
                </option>
              );
            })}
          </select>
        </div>
      </div>
    </>
  );
});
