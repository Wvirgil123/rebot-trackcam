import React from "react";
import { Pause, Play, Power, RotateCcw, Square, ShieldAlert } from "lucide-react";
import { StatusSnapshot } from "../api/client";

interface Props {
  status: StatusSnapshot | null;
  busy: boolean;
  onStartup: () => void;
  onStop: () => void;
  onStartTrack: () => void;
  onPauseTrack: () => void;
  onClearFault: () => void;
  onForceDisable: () => void;
}

export const ControlPanel: React.FC<Props> = React.memo(({
  status,
  busy,
  onStartup,
  onStop,
  onStartTrack,
  onPauseTrack,
  onClearFault,
  onForceDisable,
}) => {
  const caps = status?.capabilities;
  const state = status?.state ?? "DISCONNECTED";
  const isMoving = state === "MOVING_TO_READY" || state === "MOVING_TO_REST";

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <Power size={15} />
          机械臂与追踪控制
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
          {state}
        </span>
      </div>

      {status?.fault_reason && (
        <div className="alert-banner alert-error">
          <div>
            <strong>故障 / 急停：</strong> {status.fault_reason}
          </div>
        </div>
      )}

      {status?.control.warnings && status.control.warnings.length > 0 && (
        <div className="alert-banner alert-warn">
          <div>{status.control.warnings.join(" · ")}</div>
        </div>
      )}

      <div className="btn-grid">
        <button
          className="btn btn-green"
          disabled={busy || !caps?.can_startup}
          onClick={onStartup}
        >
          <Power size={16} />
          启动 (立起)
        </button>

        <button
          className="btn btn-amber"
          disabled={busy || !caps?.can_stop}
          onClick={onStop}
        >
          <Square size={15} />
          停止 (回默认位)
        </button>

        <button
          className="btn btn-primary"
          disabled={busy || !caps?.can_start_tracking}
          onClick={onStartTrack}
          title={!status?.tracker.has_target ? "请先在画面中画框选择目标" : undefined}
        >
          <Play size={16} />
          开始追踪
        </button>

        <button
          className="btn"
          disabled={busy || !caps?.can_pause_tracking}
          onClick={onPauseTrack}
        >
          <Pause size={16} />
          暂停追踪
        </button>
      </div>

      {isMoving && (
        <div style={{ marginTop: 10 }}>
          <div
            className="mono"
            style={{ fontSize: 11, color: "var(--muted)", display: "flex", justifyContent: "space-between" }}
          >
            <span>{state === "MOVING_TO_READY" ? "正在平滑立起..." : "正在平滑回默认位..."}</span>
            <span>{Math.round((status?.trajectory_progress ?? 0) * 100)}%</span>
          </div>
          <div className="progress-bar">
            <div style={{ width: `${Math.round((status?.trajectory_progress ?? 0) * 100)}%` }} />
          </div>
        </div>
      )}

      {caps?.can_clear_fault && (
        <div className="btn-grid" style={{ marginTop: 10 }}>
          <button className="btn btn-sm" disabled={busy} onClick={onClearFault}>
            <RotateCcw size={14} />
            清除故障并恢复就绪
          </button>
          <button
            className="btn btn-sm btn-danger"
            disabled={busy}
            onClick={() => {
              if (window.confirm("警告：reBot 机械臂无机械抱闸，强制失能后机械臂会受重力下落！确认已扶稳机械臂？")) {
                onForceDisable();
              }
            }}
          >
            <ShieldAlert size={14} />
            强制失能 (断力)
          </button>
        </div>
      )}
    </div>
  );
});
