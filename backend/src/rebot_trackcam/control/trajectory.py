"""Minimum-jerk joint-space trajectory generator for safe startup and rest motions."""

from __future__ import annotations

import numpy as np


class MinJerkTrajectory:
    """Fifth-order minimum-jerk trajectory between two joint configurations.

    Position:  q(s) = q0 + dq * (10s^3 - 15s^4 + 6s^5),  s = t / T in [0, 1]
    Velocity: qd(s) = (dq / T) * (30s^2 - 60s^3 + 30s^4), zero at s=0 and s=1
    Peak velocity is 1.875 * |dq| / T, so choosing T >= 1.875 * max(|dq|) / max_vel
    guarantees every joint stays within `max_vel`.
    """

    def __init__(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        max_vel: float = 0.45,
        min_duration: float = 0.6,
    ) -> None:
        self.q_start = np.asarray(q_start, dtype=np.float64).copy()
        self.q_goal = np.asarray(q_goal, dtype=np.float64).copy()
        self.dq = self.q_goal - self.q_start
        max_err = float(np.max(np.abs(self.dq))) if self.dq.size else 0.0
        if max_err < 1e-4:
            self.duration = 0.0
        else:
            self.duration = max(min_duration, 1.875 * max_err / max(max_vel, 0.05))
        self.elapsed = 0.0

    @property
    def is_finished(self) -> bool:
        return self.duration <= 0.0 or self.elapsed >= self.duration

    @property
    def progress(self) -> float:
        if self.duration <= 0.0:
            return 1.0
        return float(np.clip(self.elapsed / self.duration, 0.0, 1.0))

    def step(self, dt: float) -> tuple[np.ndarray, np.ndarray, bool]:
        """Advance trajectory by `dt` seconds and return `(q_ref, qd_ref, finished)`."""
        if self.duration <= 0.0:
            return self.q_goal.copy(), np.zeros_like(self.q_goal), True
        self.elapsed = min(self.duration, self.elapsed + max(dt, 0.0))
        s = self.elapsed / self.duration
        s2 = s * s
        s3 = s2 * s
        s4 = s3 * s
        s5 = s4 * s
        pos_scale = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
        vel_scale = (30.0 * s2 - 60.0 * s3 + 30.0 * s4) / self.duration
        q_ref = self.q_start + self.dq * pos_scale
        qd_ref = self.dq * vel_scale
        finished = self.elapsed >= self.duration
        if finished:
            qd_ref = np.zeros_like(self.q_goal)
        return q_ref, qd_ref, finished
