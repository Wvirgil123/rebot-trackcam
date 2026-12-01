"""Low-latency MJPEG video stream and snapshot endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse


def build_stream_router() -> APIRouter:
    router = APIRouter(prefix="/api/video", tags=["video"])

    @router.get("/mjpeg")
    async def mjpeg_stream(request: Request) -> StreamingResponse:
        runtime = request.app.state.runtime

        async def _gen():
            last_seq = -1
            while runtime._running:
                if await request.is_disconnected():
                    break
                jpeg, seq = await asyncio.to_thread(runtime.get_latest_jpeg, last_seq, 0.25)
                if jpeg is None or seq == last_seq:
                    await asyncio.sleep(0.01)
                    continue
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n".encode("ascii")
                    + b"Cache-Control: no-cache\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )

        return StreamingResponse(
            _gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @router.get("/snapshot.jpg")
    async def snapshot(request: Request) -> Response:
        runtime = request.app.state.runtime
        jpeg, _ = await asyncio.to_thread(runtime.get_latest_jpeg, -1, 0.5)
        if jpeg is None:
            return Response(status_code=503, content=b"No frame available")
        return Response(content=jpeg, media_type="image/jpeg")

    return router
