"""WebSocket real-time telemetry publisher (20 Hz)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect


def build_ws_router() -> APIRouter:
    router = APIRouter(tags=["telemetry"])

    @router.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        runtime = websocket.app.state.runtime
        interval = 1.0 / max(float(runtime.app_cfg.server.telemetry_hz), 2.0)
        try:
            while runtime._running:
                payload = runtime.get_status_snapshot()
                await websocket.send_json(payload)
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return router
