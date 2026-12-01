import React from "react";
import { Activity } from "lucide-react";
import { StatusSnapshot } from "../api/client";

interface Props {
  status: StatusSnapshot | null;
}

function formatTimeHMS(tsSec: number): string {
  const d = new Date(tsSec * 1000);
  const h = d.getHours();
  const m = d.getMinutes();
  const s = d.getSeconds();
  return `${h < 10 ? "0" : ""}${h}:${m < 10 ? "0" : ""}${m}:${s < 10 ? "0" : ""}${s}`;
}

export const TelemetryPanel: React.FC<Props> = React.memo(({ status }) => {
  const arm = status?.arm;
  const ctrl = status?.control;

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <Activity size={15} />
          实时遥测 · 关节状态与日志
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>
          总线 {arm?.bus_hz ?? 0} Hz · 反馈延迟 {arm?.feedback_age_ms ?? 0} ms
        </span>
      </div>

      <div className="metrics-strip">
        <div className="metric-box">
          <div className="k">偏航误差 e_u</div>
          <div className="v">{ctrl ? `${ctrl.error_u_deg.toFixed(2)}°` : "--"}</div>
        </div>
        <div className="metric-box">
          <div className="k">俯仰误差 e_v</div>
          <div className="v">{ctrl ? `${ctrl.error_v_deg.toFixed(2)}°` : "--"}</div>
        </div>
        <div className="metric-box">
          <div className="k">尺度误差 e_s</div>
          <div className="v">{ctrl ? `${ctrl.error_scale_pct.toFixed(1)}%` : "--"}</div>
        </div>
        <div className="metric-box">
          <div className="k">相机坐标 (m)</div>
          <div className="v">
            {arm ? arm.camera_xyz_m.map((v) => v.toFixed(2)).join(", ") : "--"}
          </div>
        </div>
        <div className="metric-box">
          <div className="k">追踪帧率</div>
          <div className="v">{status ? `${status.tracker.vision_fps} fps` : "--"}</div>
        </div>
      </div>

      <div className="joint-grid" style={{ marginBottom: 10 }}>
        {(arm?.q_deg ?? [0, 0, 0, 0, 0, 0]).map((deg, idx) => {
          const lo = arm?.q_min_deg?.[idx] ?? -180;
          const hi = arm?.q_max_deg?.[idx] ?? 180;
          const pct = Math.max(0, Math.min(100, ((deg - lo) / Math.max(hi - lo, 1)) * 100));
          const nearEdge = pct < 5 || pct > 95;
          return (
            <div className="joint-cell" key={idx}>
              <div className="joint-head">
                <span>J{idx + 1}</span>
                <span>{arm?.tau_nm?.[idx]?.toFixed(1) ?? "0.0"} N·m</span>
              </div>
              <div className="joint-val">{deg.toFixed(1)}°</div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${pct}%`,
                    background: nearEdge ? "var(--amber)" : "var(--accent)",
                  }}
                />
              </div>
            </div>
          );
        })}

        {arm?.gripper_enabled && (
          <div className="joint-cell">
            <div className="joint-head">
              <span>J7 夹爪</span>
              <span>HOLD</span>
            </div>
            <div className="joint-val">{arm.gripper_q_deg.toFixed(1)}°</div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: "50%", background: "var(--green)" }} />
            </div>
          </div>
        )}
      </div>

      <div className="log-list">
        {(status?.events ?? [])
          .slice()
          .reverse()
          .map((ev) => (
            <div className={`log-item ${ev.level}`} key={ev.id}>
              [{formatTimeHMS(ev.ts)}] {ev.message}
            </div>
          ))}
      </div>
    </div>
  );
});
