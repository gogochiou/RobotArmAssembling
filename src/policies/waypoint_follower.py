"""Phase 1 policy tracking a multi-waypoint Cartesian minimum-jerk trajectory."""

from __future__ import annotations

from controllers.base import ActionCommand
from envs.base_arm_env import Observation
from planning.trajectory import MultiWaypointTrajectory, TrajectorySample, Waypoint
from policies.base import BasePolicy


class WaypointFollowerPolicy(BasePolicy):
    """Samples a :class:`MultiWaypointTrajectory` and emits ``ActionCommand(mode="pose")``.

    Decoupled from the low-level actuation mode: pairs seamlessly with either
    :class:`TaskSpaceImpedanceController` (torque mode) or :class:`DiffIKController`
    (position mode).
    """

    def __init__(
        self,
        waypoints: list[Waypoint],
        max_lin_vel: float = 0.18,
        max_ang_vel: float = 0.9,
        min_segment_duration: float = 0.3,
        use_velocity_feedforward: bool = True,
    ) -> None:
        self._waypoints = list(waypoints)
        self._max_lin_vel = max_lin_vel
        self._max_ang_vel = max_ang_vel
        self._min_segment_duration = min_segment_duration
        self._use_vel_ff = use_velocity_feedforward
        self._traj: MultiWaypointTrajectory | None = None
        self._t0: float = 0.0
        self._last_sample: TrajectorySample | None = None

    @property
    def trajectory(self) -> MultiWaypointTrajectory:
        if self._traj is None:
            raise RuntimeError("Call policy.reset(obs) before accessing trajectory.")
        return self._traj

    @property
    def last_sample(self) -> TrajectorySample | None:
        return self._last_sample

    @property
    def finished(self) -> bool:
        return bool(self._last_sample is not None and self._last_sample.finished)

    def reset(self, obs: Observation) -> None:
        self._t0 = obs.time
        self._traj = MultiWaypointTrajectory(
            start_pos=obs.tcp_pos,
            start_quat=obs.tcp_quat,
            waypoints=self._waypoints,
            max_lin_vel=self._max_lin_vel,
            max_ang_vel=self._max_ang_vel,
            min_segment_duration=self._min_segment_duration,
        )
        self._last_sample = self._traj.sample(0.0)

    def act(self, obs: Observation) -> ActionCommand:
        if self._traj is None:
            self.reset(obs)
        assert self._traj is not None
        sample = self._traj.sample(obs.time - self._t0)
        self._last_sample = sample
        return ActionCommand(
            mode="pose",
            pos=sample.pos,
            quat=sample.quat,
            vel=sample.vel if self._use_vel_ff else None,
        )
