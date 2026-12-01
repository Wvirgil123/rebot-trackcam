import React, { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Sliders } from "lucide-react";
import { StatusSnapshot, TrackersPayload } from "../api/client";

interface Props {
  status: StatusSnapshot | null;
  trackersPayload: TrackersPayload | null;
  busy: boolean;
  onSelectTracker: (trackerId: string, params?: Record<string, unknown>, silent?: boolean) => void;
  onUpdateControl: (patch: Record<string, unknown>, silent?: boolean) => void;
}

export const AlgorithmPanel: React.FC<Props> = React.memo(({
  status,
  trackersPayload,
  busy,
  onSelectTracker,
  onUpdateControl,
}) => {
  const [showAdv, setShowAdv] = useState(false);

  // Local slider draft values + 120ms debounce prevent HTTP/1.1 connection pool flooding
  const [draftTracker, setDraftTracker] = useState<Record<string, number>>({});
  const [draftCtrl, setDraftCtrl] = useState<Record<string, number>>({});
  const trackerPendingRef = useRef<Record<string, number>>({});
  const trackerTimerRef = useRef<number | null>(null);
  const ctrlPendingRef = useRef<Record<string, number>>({});
  const ctrlTimerRef = useRef<number | null>(null);

  const activeId = trackersPayload?.active_tracker_id ?? status?.tracker.id ?? "nanotrack_rknn";
  const activeMeta = trackersPayload?.trackers.find((t) => t.id === activeId);
  const ctrl = status?.control.params;

  useEffect(() => {
    setDraftTracker({});
    trackerPendingRef.current = {};
    if (trackerTimerRef.current !== null) {
      window.clearTimeout(trackerTimerRef.current);
      trackerTimerRef.current = null;
    }
  }, [activeId]);

  useEffect(() => {
    if (trackerTimerRef.current === null) {
      setDraftTracker({});
    }
  }, [trackersPayload?.active_params]);

  useEffect(() => {
    if (ctrlTimerRef.current === null) {
      setDraftCtrl({});
    }
  }, [ctrl]);

  useEffect(() => {
    return () => {
      if (trackerTimerRef.current !== null) window.clearTimeout(trackerTimerRef.current);
      if (ctrlTimerRef.current !== null) window.clearTimeout(ctrlTimerRef.current);
    };
  }, []);

  const scheduleTrackerParam = (key: string, val: number) => {
    setDraftTracker((prev) => ({ ...prev, [key]: val }));
    trackerPendingRef.current[key] = val;
    if (trackerTimerRef.current !== null) window.clearTimeout(trackerTimerRef.current);
    trackerTimerRef.current = window.setTimeout(() => {
      trackerTimerRef.current = null;
      const patch = { ...trackerPendingRef.current };
      trackerPendingRef.current = {};
      if (Object.keys(patch).length > 0) {
        onSelectTracker(activeId, patch, true);
      }
    }, 120);
  };

  const scheduleControlPatch = (patch: Record<string, number>) => {
    setDraftCtrl((prev) => ({ ...prev, ...patch }));
    Object.assign(ctrlPendingRef.current, patch);
    if (ctrlTimerRef.current !== null) window.clearTimeout(ctrlTimerRef.current);
    ctrlTimerRef.current = window.setTimeout(() => {
      ctrlTimerRef.current = null;
      const merged = { ...ctrlPendingRef.current };
      ctrlPendingRef.current = {};
      if (Object.keys(merged).length > 0) {
        onUpdateControl(merged, true);
      }
    }, 120);
  };

  const applyControlImmediate = (patch: Record<string, unknown>) => {
    if (ctrlTimerRef.current !== null) {
      window.clearTimeout(ctrlTimerRef.current);
      ctrlTimerRef.current = null;
    }
    ctrlPendingRef.current = {};
    setDraftCtrl({});
    onUpdateControl(patch, false);
  };

  const ctrlVal = <K extends keyof NonNullable<typeof ctrl>>(key: K, fallback: number): number => {
    if (key in draftCtrl) return draftCtrl[key as string];
    const v = ctrl?.[key];
    return typeof v === "number" ? v : fallback;
  };

  return (
    <div className="card">
      <div className="card-header">
        <div className="card-title">
          <Sliders size={15} />
          追踪算法与视觉伺服
        </div>
        <span className="badge badge-accent" style={{ fontSize: 10 }}>
          {status?.tracker.backend_active ?? trackersPayload?.active_backend ?? "--"}
        </span>
      </div>

      <div className="field">
        <label className="field-label">追踪算法 (热切换)</label>
        <select
          value={activeId}
          disabled={busy}
          onChange={(e) => onSelectTracker(e.target.value)}
        >
          {(trackersPayload?.trackers ?? []).map((t) => (
            <option key={t.id} value={t.id}>
              {t.display_name}
            </option>
          ))}
        </select>
        {activeMeta?.description && (
          <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 3 }}>
            {activeMeta.description}
          </div>
        )}
      </div>

      {activeMeta && activeMeta.params_schema.length > 0 && (
        <div style={{ marginBottom: 10 }}>
          {activeMeta.params_schema.map((p) => {
            const val =
              p.key in draftTracker
                ? draftTracker[p.key]
                : Number(trackersPayload?.active_params?.[p.key] ?? p.default);
            return (
              <div className="field" key={p.key}>
                <label className="field-label">
                  <span>{p.label}</span>
                  <span className="mono">{val.toFixed(2)}</span>
                </label>
                <input
                  type="range"
                  min={p.min ?? 0}
                  max={p.max ?? 1}
                  step={p.step ?? 0.05}
                  value={val}
                  onChange={(e) => scheduleTrackerParam(p.key, parseFloat(e.target.value))}
                />
              </div>
            );
          })}
        </div>
      )}

      <div className="field">
        <label className="field-label">
          <span>安全调试速度档位</span>
          <span className="mono">{Math.round(ctrlVal("speed_scale", 0.3) * 100)}% 限速</span>
        </label>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6, marginBottom: 8 }}>
          <button
            className={`btn btn-sm ${ctrlVal("speed_scale", 0.3) <= 0.35 ? "btn-green" : ""}`}
            onClick={() =>
              applyControlImmediate({
                speed_scale: 0.25,
                k_yaw: 0.7,
                k_pitch: 0.7,
                k_scale: 0.35,
                ff_gain: 0.0,
                pred_s: 0.0,
                cmd_tau_s: 0.16,
                deadband_deg: 1.2,
                startup_max_vel_rad_s: 0.3,
                stop_max_vel_rad_s: 0.3,
              })
            }
          >
            慢速调试
          </button>
          <button
            className={`btn btn-sm ${
              ctrlVal("speed_scale", 0.3) > 0.35 && ctrlVal("speed_scale", 0.3) <= 0.7 ? "btn-primary" : ""
            }`}
            onClick={() =>
              applyControlImmediate({
                speed_scale: 0.55,
                k_yaw: 1.3,
                k_pitch: 1.3,
                k_scale: 0.65,
                ff_gain: 0.2,
                pred_s: 0.01,
                cmd_tau_s: 0.1,
                deadband_deg: 0.8,
                startup_max_vel_rad_s: 0.45,
                stop_max_vel_rad_s: 0.45,
              })
            }
          >
            标准平稳
          </button>
          <button
            className={`btn btn-sm ${ctrlVal("speed_scale", 0.3) > 0.7 ? "btn-amber" : ""}`}
            onClick={() =>
              applyControlImmediate({
                speed_scale: 1.0,
                k_yaw: 2.0,
                k_pitch: 2.0,
                k_scale: 0.9,
                ff_gain: 0.45,
                pred_s: 0.02,
                cmd_tau_s: 0.07,
                deadband_deg: 0.5,
                startup_max_vel_rad_s: 0.6,
                stop_max_vel_rad_s: 0.6,
              })
            }
          >
            快速响应
          </button>
        </div>

        <label className="field-label">
          <span>追踪最大速度倍率 (实时生效)</span>
          <span className="mono">{Math.round(ctrlVal("speed_scale", 0.3) * 100)}%</span>
        </label>
        <input
          type="range"
          min={0.1}
          max={1.0}
          step={0.05}
          value={ctrlVal("speed_scale", 0.3)}
          onChange={(e) => scheduleControlPatch({ speed_scale: parseFloat(e.target.value) })}
        />
      </div>

      <div className="toggle-row">
        <span>距离保持追踪 (轴向前后跟距)</span>
        <input
          type="checkbox"
          checked={ctrl?.distance_keeping ?? true}
          onChange={(e) => applyControlImmediate({ distance_keeping: e.target.checked })}
        />
      </div>

      <button
        className="btn btn-sm"
        style={{ width: "100%", justifyContent: "space-between" }}
        onClick={() => setShowAdv((v) => !v)}
      >
        <span>IBVS 伺服增益高级调参</span>
        {showAdv ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </button>

      {showAdv && ctrl && (
        <div style={{ marginTop: 10 }}>
          <div className="field">
            <label className="field-label">
              <span>启停平滑速度 (rad/s)</span>
              <span className="mono">{ctrlVal("startup_max_vel_rad_s", ctrl.startup_max_vel_rad_s).toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.15}
              max={0.8}
              step={0.05}
              value={ctrlVal("startup_max_vel_rad_s", ctrl.startup_max_vel_rad_s)}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                scheduleControlPatch({ startup_max_vel_rad_s: v, stop_max_vel_rad_s: v });
              }}
            />
          </div>

          <div className="field">
            <label className="field-label">
              <span>平滑低通滤波 τ (越大越柔顺)</span>
              <span className="mono">{ctrlVal("cmd_tau_s", ctrl.cmd_tau_s).toFixed(2)} s</span>
            </label>
            <input
              type="range"
              min={0.04}
              max={0.3}
              step={0.01}
              value={ctrlVal("cmd_tau_s", ctrl.cmd_tau_s)}
              onChange={(e) => scheduleControlPatch({ cmd_tau_s: parseFloat(e.target.value) })}
            />
          </div>

          <div className="field">
            <label className="field-label">
              <span>偏航增益 K_yaw</span>
              <span className="mono">{ctrlVal("k_yaw", ctrl.k_yaw).toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.3}
              max={4.0}
              step={0.1}
              value={ctrlVal("k_yaw", ctrl.k_yaw)}
              onChange={(e) => scheduleControlPatch({ k_yaw: parseFloat(e.target.value) })}
            />
          </div>

          <div className="field">
            <label className="field-label">
              <span>俯仰增益 K_pitch</span>
              <span className="mono">{ctrlVal("k_pitch", ctrl.k_pitch).toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.3}
              max={4.0}
              step={0.1}
              value={ctrlVal("k_pitch", ctrl.k_pitch)}
              onChange={(e) => scheduleControlPatch({ k_pitch: parseFloat(e.target.value) })}
            />
          </div>

          <div className="field">
            <label className="field-label">
              <span>距离保持增益 K_scale</span>
              <span className="mono">{ctrlVal("k_scale", ctrl.k_scale).toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.0}
              max={2.0}
              step={0.05}
              value={ctrlVal("k_scale", ctrl.k_scale)}
              onChange={(e) => scheduleControlPatch({ k_scale: parseFloat(e.target.value) })}
            />
          </div>

          <div className="field">
            <label className="field-label">
              <span>前馈系数 ff_gain (调试建议 0)</span>
              <span className="mono">{ctrlVal("ff_gain", ctrl.ff_gain).toFixed(2)}</span>
            </label>
            <input
              type="range"
              min={0.0}
              max={0.8}
              step={0.05}
              value={ctrlVal("ff_gain", ctrl.ff_gain)}
              onChange={(e) => scheduleControlPatch({ ff_gain: parseFloat(e.target.value) })}
            />
          </div>

          <div className="field">
            <label className="field-label">
              <span>指向死区 (deg)</span>
              <span className="mono">{ctrlVal("deadband_deg", ctrl.deadband_deg).toFixed(2)}°</span>
            </label>
            <input
              type="range"
              min={0.2}
              max={3.0}
              step={0.1}
              value={ctrlVal("deadband_deg", ctrl.deadband_deg)}
              onChange={(e) => scheduleControlPatch({ deadband_deg: parseFloat(e.target.value) })}
            />
          </div>
        </div>
      )}
    </div>
  );
});
