"""Evaluation metrics, summary aggregation, table formatting, and CSV export.

Provides standardized data structures for multi-algorithm, multi-scenario
benchmarking of blind force-feedback assembly policies across both torque
and position actuation modes.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = [
    "EpisodeRecord",
    "EpisodeTrace",
    "ScenarioSummary",
    "compute_summary",
    "export_episodes_csv",
    "export_summary_csv",
    "format_markdown_table",
    "format_summary_table",
]


@dataclass
class EpisodeTrace:
    """Full 50 Hz time-series recording of a single representative episode."""

    times: np.ndarray  # (N,) simulation timestamps [s]
    xy_rel_mm: np.ndarray  # (N, 2) peg tip tangent-plane (u, v) relative to nominal mouth [mm]
    depths_mm: np.ndarray  # (N,) ground-truth insertion depth [mm]
    wrench_ft: np.ndarray  # (N, 6) wrist 6D F/T sensor reading [N, N*m]
    wrench_jac: np.ndarray  # (N, 6) Jacobian-estimated 6D wrench [N, N*m]
    step_peak_500hz: np.ndarray  # (N,) per-step 500 Hz true contact force peak [N]
    states: list[str]  # (N,) policy FSM state labels
    nominal_hole_quat: np.ndarray | None = None  # (4,) nominal task-frame orientation (w, x, y, z)
    wrench_task: np.ndarray | None = None  # (N, 6) selected wrench rotated into nominal Task Frame
    stiffness: np.ndarray | None = None  # (N, 4) active 4D stiffness [k_uv, k_n, k_tilt, k_yaw]


@dataclass
class EpisodeRecord:
    """Scalar outcome and contact-force metrics for a single benchmark episode."""

    scenario: str
    policy: str
    controller: str
    actuation_mode: str
    wrench_source: str
    episode_idx: int
    seed: int
    offset_dx_mm: float
    offset_dy_mm: float
    offset_dyaw_deg: float
    success: bool
    timed_out: bool
    docking_time_s: float
    final_depth_mm: float
    final_lateral_err_mm: float
    final_yaw_err_deg: float
    final_state: str
    peak_force_50hz_n: float
    rms_force_50hz_n: float
    steady_force_50hz_n: float
    peak_force_500hz_n: float
    peak_torque_50hz_nm: float
    offset_dz_mm: float = 0.0
    offset_droll_deg: float = 0.0
    offset_dpitch_deg: float = 0.0
    final_tilt_err_deg: float = 0.0
    illegal_collisions: int = 0
    rl_dock_time_s: float | None = None  # pure RL_DOCK duration [s] excluding APPROACH/tare & hold


@dataclass
class ScenarioSummary:
    """Aggregated statistics for one ``(scenario, policy, controller)`` cell."""

    scenario: str
    policy: str
    controller: str
    wrench_source: str
    num_episodes: int
    num_success: int
    success_rate: float  # fraction in [0.0, 1.0]
    mean_time_s: float
    std_time_s: float
    median_time_s: float
    mean_peak_50hz_n: float
    max_peak_50hz_n: float
    mean_rms_50hz_n: float
    mean_steady_50hz_n: float
    mean_peak_500hz_n: float
    max_peak_500hz_n: float
    mean_final_depth_mm: float
    mean_final_lat_err_mm: float


def compute_summary(
    records: Sequence[EpisodeRecord],
    *,
    scenario: str = "",
    policy: str = "",
    controller: str = "",
    wrench_source: str = "",
) -> ScenarioSummary:
    """Aggregate episode records into a :class:`ScenarioSummary`.

    Gracefully handles edge cases:
    - Empty ``records``: returns ``num_episodes=0``, ``success_rate=0.0``, and
      ``NaN`` for all continuous statistics.
    - Zero successes: sets ``mean_time_s``, ``std_time_s``, ``median_time_s``,
      and ``mean_steady_50hz_n`` to ``NaN`` while still reporting force, depth,
      and lateral error statistics across all attempted episodes.
    """
    nan = float("nan")
    if not records:
        return ScenarioSummary(
            scenario=scenario,
            policy=policy,
            controller=controller,
            wrench_source=wrench_source,
            num_episodes=0,
            num_success=0,
            success_rate=0.0,
            mean_time_s=nan,
            std_time_s=nan,
            median_time_s=nan,
            mean_peak_50hz_n=nan,
            max_peak_50hz_n=nan,
            mean_rms_50hz_n=nan,
            mean_steady_50hz_n=nan,
            mean_peak_500hz_n=nan,
            max_peak_500hz_n=nan,
            mean_final_depth_mm=nan,
            mean_final_lat_err_mm=nan,
        )

    first = records[0]
    n = len(records)
    succ = [r for r in records if r.success]
    n_succ = len(succ)
    success_rate = float(n_succ / n)

    if succ:
        succ_times = np.array([r.docking_time_s for r in succ], dtype=np.float64)
        mean_time_s = float(np.mean(succ_times))
        std_time_s = float(np.std(succ_times, ddof=0))
        median_time_s = float(np.median(succ_times))
        mean_steady_50hz_n = float(np.mean([r.steady_force_50hz_n for r in succ]))
    else:
        mean_time_s = nan
        std_time_s = nan
        median_time_s = nan
        mean_steady_50hz_n = nan

    peak_50 = np.array([r.peak_force_50hz_n for r in records], dtype=np.float64)
    rms_50 = np.array([r.rms_force_50hz_n for r in records], dtype=np.float64)
    peak_500 = np.array([r.peak_force_500hz_n for r in records], dtype=np.float64)
    depths = np.array([r.final_depth_mm for r in records], dtype=np.float64)
    lat_errs = np.array([r.final_lateral_err_mm for r in records], dtype=np.float64)

    return ScenarioSummary(
        scenario=scenario or first.scenario,
        policy=policy or first.policy,
        controller=controller or first.controller,
        wrench_source=wrench_source or first.wrench_source,
        num_episodes=n,
        num_success=n_succ,
        success_rate=success_rate,
        mean_time_s=mean_time_s,
        std_time_s=std_time_s,
        median_time_s=median_time_s,
        mean_peak_50hz_n=float(np.mean(peak_50)),
        max_peak_50hz_n=float(np.max(peak_50)),
        mean_rms_50hz_n=float(np.mean(rms_50)),
        mean_steady_50hz_n=mean_steady_50hz_n,
        mean_peak_500hz_n=float(np.mean(peak_500)),
        max_peak_500hz_n=float(np.max(peak_500)),
        mean_final_depth_mm=float(np.mean(depths)),
        mean_final_lat_err_mm=float(np.mean(lat_errs)),
    )


def _fmt_float(val: float, width: int, prec: int = 2, suffix: str = "") -> str:
    if not math.isfinite(val):
        return f"{'N/A':>{width}s}"
    text = f"{val:.{prec}f}{suffix}"
    return f"{text:>{width}s}"


def format_summary_table(summaries: Sequence[ScenarioSummary]) -> str:
    """Format a fixed-width monospace comparison table grouped by ``scenario``."""
    if not summaries:
        return "(no benchmark summaries)"

    grouped: dict[str, list[ScenarioSummary]] = {}
    for s in summaries:
        grouped.setdefault(s.scenario, []).append(s)

    header = (
        f"{'Policy / Controller':24s} | {'Wr':3s} | {'Success':12s} | "
        f"{'Time (mean±std)':16s} | {'50Hz Pk(avg/max)':16s} | "
        f"{'RMS F':7s} | {'500Hz Pk(avg/max)':17s} | {'Depth':8s} | {'LatErr':7s}"
    )
    rule = "=" * len(header)
    thin = "-" * len(header)

    lines: list[str] = [rule, header, rule]
    for idx, (scenario_name, rows) in enumerate(grouped.items()):
        if idx > 0:
            lines.append(thin)
        lines.append(f"[Scenario: {scenario_name}]")
        for s in rows:
            combo = f"{s.policy} / {s.controller}"
            if len(combo) > 24:
                combo = combo[:23] + "…"
            pct = 100.0 * s.success_rate if s.num_episodes > 0 else 0.0
            succ_str = f"{s.num_success:2d}/{s.num_episodes:<2d} ({pct:3.0f}%)"

            if math.isfinite(s.mean_time_s):
                std_part = f"±{s.std_time_s:4.1f}" if math.isfinite(s.std_time_s) else "    "
                time_str = f"{s.mean_time_s:6.2f}{std_part} s"
            else:
                time_str = f"{'N/A':>16s}"

            if math.isfinite(s.mean_peak_50hz_n) and math.isfinite(s.max_peak_50hz_n):
                p50_str = f"{s.mean_peak_50hz_n:5.2f}/{s.max_peak_50hz_n:5.2f} N"
            else:
                p50_str = f"{'N/A':>16s}"

            rms_str = _fmt_float(s.mean_rms_50hz_n, 7, prec=2, suffix="N")

            if math.isfinite(s.mean_peak_500hz_n) and math.isfinite(s.max_peak_500hz_n):
                p500_str = f"{s.mean_peak_500hz_n:6.2f}/{s.max_peak_500hz_n:6.2f} N"
            else:
                p500_str = f"{'N/A':>17s}"

            depth_str = _fmt_float(s.mean_final_depth_mm, 8, prec=2, suffix="mm")
            lat_str = _fmt_float(s.mean_final_lat_err_mm, 7, prec=2, suffix="mm")

            lines.append(
                f"{combo:24s} | {s.wrench_source:3s} | {succ_str:12s} | "
                f"{time_str:16s} | {p50_str:16s} | {rms_str:7s} | "
                f"{p500_str:17s} | {depth_str:8s} | {lat_str:7s}"
            )
    lines.append(rule)
    return "\n".join(lines)


def format_markdown_table(summaries: Sequence[ScenarioSummary]) -> str:
    """Format a GitHub-Flavored Markdown comparison table grouped by ``scenario``."""
    if not summaries:
        return "_(no benchmark summaries)_"

    lines: list[str] = [
        "| Scenario | Policy / Controller | Wrench | Success | Time (mean ± std) | 50 Hz Pk (avg/max) | RMS F | 500 Hz Pk (avg/max) | Depth | Lat Err |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        pct = 100.0 * s.success_rate if s.num_episodes > 0 else 0.0
        succ_str = f"{s.num_success}/{s.num_episodes} ({pct:.0f}%)"

        if math.isfinite(s.mean_time_s):
            if math.isfinite(s.std_time_s):
                time_str = f"{s.mean_time_s:.2f} ± {s.std_time_s:.1f} s"
            else:
                time_str = f"{s.mean_time_s:.2f} s"
        else:
            time_str = "N/A"

        if math.isfinite(s.mean_peak_50hz_n) and math.isfinite(s.max_peak_50hz_n):
            p50_str = f"{s.mean_peak_50hz_n:.2f} / {s.max_peak_50hz_n:.2f} N"
        else:
            p50_str = "N/A"

        rms_str = f"{s.mean_rms_50hz_n:.2f} N" if math.isfinite(s.mean_rms_50hz_n) else "N/A"

        if math.isfinite(s.mean_peak_500hz_n) and math.isfinite(s.max_peak_500hz_n):
            p500_str = f"{s.mean_peak_500hz_n:.2f} / {s.max_peak_500hz_n:.2f} N"
        else:
            p500_str = "N/A"

        depth_str = (
            f"{s.mean_final_depth_mm:.2f} mm" if math.isfinite(s.mean_final_depth_mm) else "N/A"
        )
        lat_str = (
            f"{s.mean_final_lat_err_mm:.2f} mm"
            if math.isfinite(s.mean_final_lat_err_mm)
            else "N/A"
        )

        lines.append(
            f"| `{s.scenario}` | `{s.policy} / {s.controller}` | `{s.wrench_source}` | "
            f"{succ_str} | {time_str} | {p50_str} | {rms_str} | {p500_str} | {depth_str} | {lat_str} |"
        )
    return "\n".join(lines)


def _write_dataclass_csv(
    items: Sequence[object],
    dc_type: type,
    path: Path,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [f.name for f in fields(dc_type)]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow(asdict(item))
    return out


def export_episodes_csv(records: Sequence[EpisodeRecord], path: Path) -> Path:
    """Write per-episode :class:`EpisodeRecord` rows to a CSV file."""
    return _write_dataclass_csv(records, EpisodeRecord, path)


def export_summary_csv(summaries: Sequence[ScenarioSummary], path: Path) -> Path:
    """Write aggregated :class:`ScenarioSummary` rows to a CSV file."""
    return _write_dataclass_csv(summaries, ScenarioSummary, path)
