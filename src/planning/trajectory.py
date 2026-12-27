"""Cartesian minimum-jerk + SLERP trajectory generation for Phase 1 tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from controllers.math_utils import (
    quat_error_rotvec,
    quat_normalize,
    quat_slerp,
)


@dataclass(frozen=True)
class Waypoint:
    """A target Cartesian TCP pose with optional travel duration and dwell time."""

    pos: np.ndarray  # (3,) target position [m]
    quat: np.ndarray | None = None  # (4,) (w, x, y, z); None keeps previous orientation
    duration: float | None = None  # [s] travel time from previous pose; None = auto
    hold_time: float = 0.0  # [s] dwell pause after reaching this waypoint

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos", np.asarray(self.pos, dtype=np.float64).reshape(3))
        if self.quat is not None:
            object.__setattr__(
                self,
                "quat",
                quat_normalize(np.asarray(self.quat, dtype=np.float64).reshape(4)),
            )


@dataclass(frozen=True)
class TrajectorySample:
    """Reference pose and spatial twist sampled at time ``t``."""

    pos: np.ndarray  # (3,) reference position [m]
    quat: np.ndarray  # (4,) reference orientation (w, x, y, z)
    vel: np.ndarray  # (6,) reference spatial twist [vx, vy, vz, wx, wy, wz]
    segment_idx: int
    finished: bool


def min_jerk_profile(u: float) -> tuple[float, float]:
    """5th-order minimum-jerk scalar profile ``(s, ds/du)`` on ``u in [0, 1]``."""
    u = float(np.clip(u, 0.0, 1.0))
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    s = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    ds_du = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    return s, ds_du


@dataclass(frozen=True)
class _Segment:
    p0: np.ndarray
    q0: np.ndarray
    p1: np.ndarray
    q1: np.ndarray
    rotvec_delta: np.ndarray  # world-frame shortest rotation vector from q0 to q1
    t_start: float
    move_duration: float
    hold_time: float

    @property
    def t_move_end(self) -> float:
        return self.t_start + self.move_duration

    @property
    def t_end(self) -> float:
        return self.t_start + self.move_duration + self.hold_time


class MultiWaypointTrajectory:
    """Piecewise minimum-jerk (5th-order polynomial) + SLERP trajectory across waypoints."""

    def __init__(
        self,
        start_pos: np.ndarray,
        start_quat: np.ndarray,
        waypoints: list[Waypoint],
        max_lin_vel: float = 0.18,  # [m/s] peak speed when duration is auto-computed
        max_ang_vel: float = 0.9,  # [rad/s]
        min_segment_duration: float = 0.3,  # [s]
    ) -> None:
        if not waypoints:
            raise ValueError("waypoints must contain at least one Waypoint.")

        self._segments: list[_Segment] = []
        p_curr = np.asarray(start_pos, dtype=np.float64).reshape(3).copy()
        q_curr = quat_normalize(np.asarray(start_quat, dtype=np.float64).reshape(4))
        t_curr = 0.0

        for wp in waypoints:
            p_next = wp.pos.copy()
            q_next = q_curr.copy() if wp.quat is None else wp.quat.copy()
            rotvec_delta = quat_error_rotvec(q_next, q_curr)

            if wp.duration is not None:
                if wp.duration <= 0.0:
                    raise ValueError(f"Waypoint duration must be > 0, got {wp.duration}.")
                move_dur = float(wp.duration)
            else:
                # Peak of ds/du for min-jerk is 1.875 at u = 0.5.
                dist_pos = float(np.linalg.norm(p_next - p_curr))
                dist_rot = float(np.linalg.norm(rotvec_delta))
                t_lin = 1.875 * dist_pos / max(max_lin_vel, 1e-6)
                t_rot = 1.875 * dist_rot / max(max_ang_vel, 1e-6)
                move_dur = max(t_lin, t_rot, min_segment_duration)

            seg = _Segment(
                p0=p_curr,
                q0=q_curr,
                p1=p_next,
                q1=q_next,
                rotvec_delta=rotvec_delta,
                t_start=t_curr,
                move_duration=move_dur,
                hold_time=max(0.0, float(wp.hold_time)),
            )
            self._segments.append(seg)
            p_curr = p_next
            q_curr = q_next
            t_curr = seg.t_end

    @property
    def total_duration(self) -> float:
        return self._segments[-1].t_end

    @property
    def num_segments(self) -> int:
        return len(self._segments)

    def segment_timing(self, segment_idx: int) -> tuple[float, float, float]:
        """Return ``(t_start, t_move_end, t_end)`` [s] for segment ``segment_idx``."""
        seg = self._segments[segment_idx]
        return (seg.t_start, seg.t_move_end, seg.t_end)

    def sample(self, t: float) -> TrajectorySample:
        """Sample reference ``(pos, quat, vel)`` at time ``t`` [s]."""
        if t <= 0.0:
            s0 = self._segments[0]
            return TrajectorySample(
                pos=s0.p0.copy(),
                quat=s0.q0.copy(),
                vel=np.zeros(6, dtype=np.float64),
                segment_idx=0,
                finished=False,
            )

        for idx, seg in enumerate(self._segments):
            if t <= seg.t_end or idx == len(self._segments) - 1:
                finished = t >= self.total_duration
                if t >= seg.t_move_end:
                    return TrajectorySample(
                        pos=seg.p1.copy(),
                        quat=seg.q1.copy(),
                        vel=np.zeros(6, dtype=np.float64),
                        segment_idx=idx,
                        finished=finished,
                    )
                u = (t - seg.t_start) / seg.move_duration
                s, ds_du = min_jerk_profile(u)
                ds_dt = ds_du / seg.move_duration

                pos = seg.p0 + s * (seg.p1 - seg.p0)
                quat = quat_slerp(seg.q0, seg.q1, s)
                lin_vel = ds_dt * (seg.p1 - seg.p0)
                ang_vel = ds_dt * seg.rotvec_delta
                return TrajectorySample(
                    pos=pos,
                    quat=quat,
                    vel=np.concatenate([lin_vel, ang_vel]),
                    segment_idx=idx,
                    finished=False,
                )

        # Unreachable, kept for static type safety.
        last = self._segments[-1]
        return TrajectorySample(
            pos=last.p1.copy(),
            quat=last.q1.copy(),
            vel=np.zeros(6, dtype=np.float64),
            segment_idx=len(self._segments) - 1,
            finished=True,
        )
