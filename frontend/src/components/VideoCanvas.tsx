import React, { useEffect, useRef, useState } from "react";
import { Crosshair, Trash2 } from "lucide-react";
import { StatusSnapshot } from "../api/client";

interface Props {
  status: StatusSnapshot | null;
  streamNonce: number;
  onSelectBox: (bboxNorm: [number, number, number, number]) => void;
  onClearBox: () => void;
}

interface DragRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export const VideoCanvas: React.FC<Props> = React.memo(({
  status,
  streamNonce,
  onSelectBox,
  onClearBox,
}) => {
  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const retryTimerRef = useRef<number | null>(null);
  const [drag, setDrag] = useState<DragRect | null>(null);
  const [pageHidden, setPageHidden] = useState<boolean>(() =>
    typeof document !== "undefined" ? document.hidden : false
  );
  const [localNonce, setLocalNonce] = useState(0);

  // Release MJPEG HTTP stream while tab is backgrounded to prevent Chromium memory growth
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        setPageHidden(true);
        if (imgRef.current) imgRef.current.src = "";
      } else {
        setPageHidden(false);
        setLocalNonce((n) => n + 1);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      if (retryTimerRef.current !== null) window.clearTimeout(retryTimerRef.current);
      if (imgRef.current) imgRef.current.src = "";
    };
  }, []);

  const handleImgError = () => {
    if (document.hidden || retryTimerRef.current !== null) return;
    retryTimerRef.current = window.setTimeout(() => {
      retryTimerRef.current = null;
      if (!document.hidden) setLocalNonce((n) => n + 1);
    }, 1500);
  };

  const canSelect = status?.capabilities.can_select_target ?? true;

  /** Compute actual rendered video rect inside object-contain <img> element */
  const getVideoRect = () => {
    const stage = stageRef.current;
    const img = imgRef.current;
    if (!stage) return null;
    const stageRect = stage.getBoundingClientRect();
    const natW = img?.naturalWidth || status?.camera.width || 1280;
    const natH = img?.naturalHeight || status?.camera.height || 720;
    const stageAspect = stageRect.width / stageRect.height;
    const videoAspect = natW / natH;

    let vw = stageRect.width;
    let vh = stageRect.height;
    let ox = 0;
    let oy = 0;

    if (videoAspect > stageAspect) {
      vh = stageRect.width / videoAspect;
      oy = (stageRect.height - vh) * 0.5;
    } else {
      vw = stageRect.height * videoAspect;
      ox = (stageRect.width - vw) * 0.5;
    }
    return { stageRect, ox, oy, vw, vh };
  };

  const clientToLocal = (clientX: number, clientY: number) => {
    const rect = getVideoRect();
    if (!rect) return null;
    const lx = Math.max(rect.ox, Math.min(rect.ox + rect.vw, clientX - rect.stageRect.left));
    const ly = Math.max(rect.oy, Math.min(rect.oy + rect.vh, clientY - rect.stageRect.top));
    return { lx, ly, rect };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!canSelect || e.button !== 0) return;
    const pt = clientToLocal(e.clientX, e.clientY);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDrag({ x0: pt.lx, y0: pt.ly, x1: pt.lx, y1: pt.ly });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!drag) return;
    const pt = clientToLocal(e.clientX, e.clientY);
    if (!pt) return;
    setDrag((prev) => (prev ? { ...prev, x1: pt.lx, y1: pt.ly } : null));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!drag) return;
    const pt = clientToLocal(e.clientX, e.clientY);
    const cur = drag;
    setDrag(null);
    if (!pt) return;

    const { ox, oy, vw, vh } = pt.rect;
    const rx1 = (Math.min(cur.x0, pt.lx) - ox) / vw;
    const ry1 = (Math.min(cur.y0, pt.ly) - oy) / vh;
    const rx2 = (Math.max(cur.x0, pt.lx) - ox) / vw;
    const ry2 = (Math.max(cur.y0, pt.ly) - oy) / vh;

    if (rx2 - rx1 < 0.02 || ry2 - ry1 < 0.02) return;
    onSelectBox([
      Math.max(0, Math.min(1, rx1)),
      Math.max(0, Math.min(1, ry1)),
      Math.max(0, Math.min(1, rx2)),
      Math.max(0, Math.min(1, ry2)),
    ]);
  };

  const cam = status?.camera;
  const tr = status?.tracker;

  return (
    <div className="card video-card">
      <div className="card-header" style={{ marginBottom: 8 }}>
        <div className="card-title">
          <Crosshair size={15} />
          实时画面 · 拖拽框选目标
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {tr?.has_target && (
            <button className="btn btn-sm" onClick={onClearBox} title="清除当前目标框">
              <Trash2 size={13} />
              清除选框
            </button>
          )}
        </div>
      </div>

      <div
        ref={stageRef}
        className="video-stage"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={() => setDrag(null)}
        onLostPointerCapture={() => setDrag(null)}
      >
        <img
          ref={imgRef}
          className="video-img"
          src={pageHidden ? undefined : `/api/video/mjpeg?v=${streamNonce}-${localNonce}`}
          onError={handleImgError}
          alt="Live Camera Stream"
        />

        {drag && (
          <div
            className="drag-box"
            style={{
              left: Math.min(drag.x0, drag.x1),
              top: Math.min(drag.y0, drag.y1),
              width: Math.abs(drag.x1 - drag.x0),
              height: Math.abs(drag.y1 - drag.y0),
            }}
          />
        )}

        <div className="video-hud-top">
          <div className="hud-pill">
            {cam?.width ?? "--"}×{cam?.height ?? "--"} · {cam?.measured_fps ?? 0} FPS
            {cam?.is_mock ? " (MOCK)" : ` (${cam?.device ?? ""})`}
          </div>
          <div className="hud-pill">
            {tr?.id ?? "--"} [{tr?.backend_active ?? "--"}] ·{" "}
            {tr?.inference_ms ? `${tr.inference_ms.toFixed(1)} ms` : "--"}
          </div>
        </div>

        <div className="video-hud-bottom">
          <div className="hud-pill">
            {tr?.has_target
              ? tr.ok
                ? `目标已锁定: ${tr.label} (${(tr.confidence * 100).toFixed(0)}%)`
                : "目标丢失 · 等待重新进入视野或重新框选"
              : "在画面上按住鼠标 / 手指拖拽画框选中追踪目标"}
          </div>
          {status?.control.params.distance_keeping ? (
            <div className="hud-pill" style={{ borderColor: "#22c55e" }}>
              距离保持: ON
            </div>
          ) : (
            <div className="hud-pill">距离保持: OFF (仅偏航/俯仰)</div>
          )}
        </div>
      </div>
    </div>
  );
});
