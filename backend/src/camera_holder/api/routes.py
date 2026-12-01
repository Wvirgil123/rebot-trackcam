"""FastAPI application factory and REST API routes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..core.pipeline import CameraHolderRuntime
from .stream import build_stream_router
from .ws import build_ws_router


class SelectArmRequest(BaseModel):
    profile_id: str
    transport: str | None = None
    channel: str | None = None
    gripper_enabled: bool | None = None
    arm_control_mode: str | None = None


class EstopRequest(BaseModel):
    force_disable: bool = False


class CameraConfigRequest(BaseModel):
    device: str | None = None
    width: int = Field(default=1280, ge=320, le=3840)
    height: int = Field(default=720, ge=240, le=2160)
    fps: int = Field(default=30, ge=5, le=120)
    hfov_deg: float | None = Field(default=None, ge=25.0, le=140.0)


class SelectTrackerRequest(BaseModel):
    tracker_id: str
    params: dict[str, Any] | None = None


class TargetBoxRequest(BaseModel):
    bbox_norm: list[float] = Field(..., min_length=4, max_length=4)


class ControlParamsPatch(BaseModel):
    speed_scale: float | None = None
    distance_keeping: bool | None = None
    target_anchor: str | None = None
    k_yaw: float | None = None
    k_pitch: float | None = None
    k_scale: float | None = None
    pred_s: float | None = None
    ff_gain: float | None = None
    deadband_deg: float | None = None
    deadband_scale: float | None = None
    cmd_tau_s: float | None = None
    startup_max_vel_rad_s: float | None = None
    stop_max_vel_rad_s: float | None = None


def create_app(
    runtime: CameraHolderRuntime | None = None,
    root: Path | None = None,
    force_mock_camera: bool = False,
) -> FastAPI:
    rt = runtime or CameraHolderRuntime(root=root, force_mock_camera=force_mock_camera)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt.start()
        try:
            yield
        finally:
            rt.shutdown()

    app = FastAPI(
        title="reBot TrackCam RK3588 Control Server",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.runtime = rt

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Status ───────────────────────────────────────────────────────────
    @app.get("/api/status")
    def get_status(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.get_status_snapshot()

    # ── Arm Profiles & Actions ───────────────────────────────────────────
    @app.get("/api/arms/profiles")
    def list_arms(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.list_arm_profiles_payload()

    @app.post("/api/arms/select")
    def select_arm(body: SelectArmRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.select_arm(
                profile_id=body.profile_id,
                transport=body.transport,
                channel=body.channel,
                gripper_enabled=body.gripper_enabled,
                arm_control_mode=body.arm_control_mode,
            )
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arm/startup")
    def arm_startup(request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.startup_arm()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arm/stop")
    def arm_stop(request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.stop_arm()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arm/estop")
    def arm_estop(body: EstopRequest, request: Request) -> dict[str, Any]:
        return request.app.state.runtime.estop(force_disable=body.force_disable)

    @app.post("/api/arm/clear_fault")
    def arm_clear_fault(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.clear_fault()

    # ── Camera Endpoints ─────────────────────────────────────────────────
    @app.get("/api/camera/devices")
    def camera_devices(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.list_camera_devices_payload()

    @app.post("/api/camera/config")
    def camera_config(body: CameraConfigRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.configure_camera(
                device=body.device,
                width=body.width,
                height=body.height,
                fps=body.fps,
                hfov_deg=body.hfov_deg,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Tracker & Tracking Endpoints ─────────────────────────────────────
    @app.get("/api/trackers")
    def get_trackers(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.list_trackers_payload()

    @app.post("/api/trackers/select")
    def select_tracker(body: SelectTrackerRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.select_tracker(body.tracker_id, body.params)
        except (KeyError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tracking/target")
    def set_target(body: TargetBoxRequest, request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.select_target(body.bbox_norm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/tracking/target")
    def clear_target(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.clear_target()

    @app.post("/api/tracking/start")
    def tracking_start(request: Request) -> dict[str, Any]:
        try:
            return request.app.state.runtime.start_tracking()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tracking/pause")
    def tracking_pause(request: Request) -> dict[str, Any]:
        return request.app.state.runtime.pause_tracking()

    @app.post("/api/control/params")
    def update_control_params(body: ControlParamsPatch, request: Request) -> dict[str, Any]:
        patch = {k: v for k, v in body.model_dump().items() if v is not None}
        try:
            return request.app.state.runtime.update_control_params(patch)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    app.include_router(build_stream_router())
    app.include_router(build_ws_router())

    # Serve pre-built React frontend from `<root>/frontend/dist` when present
    dist_dir = rt.root / "frontend" / "dist"
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app
