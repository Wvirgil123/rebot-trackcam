"""CLI entrypoint for running the reBot TrackCam server."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from .api.routes import create_app
from .config import load_app_config, resolve_project_root


def cli() -> None:
    parser = argparse.ArgumentParser(description="reBot TrackCam RK3588 visual servo server")
    parser.add_argument("--root", type=str, default=None, help="Project root containing configs/")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default from app.yaml)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default from app.yaml)")
    parser.add_argument("--mock-camera", action="store_true", help="Force synthetic mock camera")
    parser.add_argument("--log-level", type=str, default="info")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    root = Path(args.root).resolve() if args.root else resolve_project_root()
    cfg = load_app_config(root)
    host = args.host or cfg.server.host
    port = args.port or cfg.server.port

    app = create_app(root=root, force_mock_camera=args.mock_camera)
    uvicorn.run(app, host=host, port=port, log_level=args.log_level)


if __name__ == "__main__":
    cli()
