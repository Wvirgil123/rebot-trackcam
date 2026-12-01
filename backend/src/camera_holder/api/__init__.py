"""FastAPI REST, MJPEG streaming, and WebSocket telemetry endpoints."""

from .routes import create_app

__all__ = ["create_app"]
