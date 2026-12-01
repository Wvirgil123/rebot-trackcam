import React, { useCallback, useEffect, useRef, useState } from "react";
import { OctagonAlert, Radio } from "lucide-react";
import {
  api,
  ArmProfilesPayload,
  CameraDevicesPayload,
  connectTelemetryWS,
  StatusSnapshot,
  TrackersPayload,
} from "./api/client";
import { AlgorithmPanel } from "./components/AlgorithmPanel";
import { ControlPanel } from "./components/ControlPanel";
import { HardwarePanel } from "./components/HardwarePanel";
import { TelemetryPanel } from "./components/TelemetryPanel";
import { VideoCanvas } from "./components/VideoCanvas";

function stateBadgeClass(state: string): string {
  if (state === "TRACKING") return "badge badge-green";
  if (state === "READY" || state === "MOVING_TO_READY") return "badge badge-accent";
  if (state === "PAUSED" || state === "LOST" || state === "MOVING_TO_REST") return "badge badge-amber";
  if (state === "FAULT") return "badge badge-red";
  return "badge";
}

export default function App() {
  const [status, setStatus] = useState<StatusSnapshot | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [armPayload, setArmPayload] = useState<ArmProfilesPayload | null>(null);
  const [camPayload, setCamPayload] = useState<CameraDevicesPayload | null>(null);
  const [trackersPayload, setTrackersPayload] = useState<TrackersPayload | null>(null);
  const [busy, setBusy] = useState(false);
  const [streamNonce, setStreamNonce] = useState(1);
  const [toast, setToast] = useState<{ msg: string; error?: boolean } | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const hadConnectedOnceRef = useRef(false);

  const showToast = useCallback((msg: string, error = false) => {
    setToast({ msg, error });
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => {
      toastTimerRef.current = null;
      setToast(null);
    }, 3600);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    };
  }, []);

  const refreshMetadata = useCallback(async () => {
    try {
      const [arms, cams, trs] = await Promise.all([
        api.getArmProfiles(),
        api.getCameraDevices(),
        api.getTrackers(),
      ]);
      setArmPayload(arms);
      setCamPayload(cams);
      setTrackersPayload(trs);
    } catch (err) {
      showToast((err as Error).message, true);
    }
  }, [showToast]);

  useEffect(() => {
    refreshMetadata();
    api.getStatus().then(setStatus).catch(() => {});
    const unsub = connectTelemetryWS(setStatus, (connected) => {
      setWsConnected(connected);
      if (connected) {
        if (hadConnectedOnceRef.current) {
          // Backend recovered after restart: auto-refresh metadata & reconnect MJPEG stream
          refreshMetadata();
          setStreamNonce((n) => n + 1);
        }
        hadConnectedOnceRef.current = true;
      }
    });
    return unsub;
  }, [refreshMetadata]);

  const runAction = useCallback(
    async (fn: () => Promise<unknown>, okMsg?: string) => {
      setBusy(true);
      try {
        await fn();
        if (okMsg) showToast(okMsg);
      } catch (err) {
        showToast((err as Error).message, true);
      } finally {
        setBusy(false);
      }
    },
    [showToast]
  );

  const runSilent = useCallback(
    async (fn: () => Promise<unknown>) => {
      try {
        await fn();
      } catch (err) {
        showToast((err as Error).message, true);
      }
    },
    [showToast]
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div>
            <div className="brand-title">reBot TrackCam · RK3588</div>
            <div className="brand-sub">
              {status?.arm.display_name ?? "加载中..."} · {status?.arm.transport ?? "--"} (
              {status?.arm.channel ?? "--"})
            </div>
          </div>
        </div>

        <div className="topbar-right">
          <span className={stateBadgeClass(status?.state ?? "DISCONNECTED")}>
            <span className="dot" />
            {status?.state ?? "OFFLINE"}
          </span>

          <span className={`badge ${wsConnected ? "badge-green" : "badge-red"}`}>
            <Radio size={12} />
            {wsConnected ? "实时链路在线" : "重连中"}
          </span>

          <button
            className="btn btn-danger"
            onClick={() => runAction(() => api.estop(false), "已触发软件急停 (锁死当前姿态 HOLD)")}
          >
            <OctagonAlert size={16} />
            急停 (HOLD)
          </button>
        </div>
      </header>

      <main className="workspace">
        <div className="left-col">
          <VideoCanvas
            status={status}
            streamNonce={streamNonce}
            onSelectBox={(bbox) =>
              runAction(() => api.setTargetBox(bbox), "已锁定目标框，点击[开始追踪]启动机械臂跟随")
            }
            onClearBox={() => runAction(() => api.clearTargetBox(), "已清除目标框")}
          />

          <TelemetryPanel status={status} />
        </div>

        <aside className="right-col">
          <ControlPanel
            status={status}
            busy={busy}
            onStartup={() => runAction(() => api.startupArm(), "机械臂正在平滑立起...")}
            onStop={() => runAction(() => api.stopArm(), "机械臂正在平滑返回默认位...")}
            onStartTrack={() => runAction(() => api.startTracking(), "已开始视觉伺服追踪")}
            onPauseTrack={() => runAction(() => api.pauseTracking(), "已暂停追踪")}
            onClearFault={() => runAction(() => api.clearFault(), "故障状态已清除")}
            onForceDisable={() => runAction(() => api.estop(true), "已强制切断电机使能")}
          />

          <HardwarePanel
            status={status}
            armPayload={armPayload}
            camPayload={camPayload}
            busy={busy}
            onRefreshHardware={() => runAction(refreshMetadata, "已刷新硬件与设备列表")}
            onApplyArm={(cfg) =>
              runAction(async () => {
                const snap = await api.selectArm(cfg);
                setStatus(snap);
                await refreshMetadata();
              }, `已切换至 ${cfg.profile_id} (${cfg.transport})`)
            }
            onApplyCamera={(cfg) =>
              runAction(async () => {
                const res = await api.configureCamera(cfg);
                setCamPayload(res);
                setStreamNonce((n) => n + 1);
              }, `摄像头已切换至 ${cfg.width}×${cfg.height}`)
            }
          />

          <AlgorithmPanel
            status={status}
            trackersPayload={trackersPayload}
            busy={busy}
            onSelectTracker={(trackerId, params, silent) => {
              const exec = async () => {
                const res = await api.selectTracker(trackerId, params);
                setTrackersPayload(res);
              };
              if (silent) runSilent(exec);
              else runAction(exec);
            }}
            onUpdateControl={(patch, silent) => {
              const exec = () => api.updateControlParams(patch);
              if (silent) runSilent(exec);
              else runAction(exec);
            }}
          />
        </aside>
      </main>

      {toast && <div className={`toast ${toast.error ? "error" : ""}`}>{toast.msg}</div>}
    </div>
  );
}
