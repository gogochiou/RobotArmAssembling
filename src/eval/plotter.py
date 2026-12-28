"""Publication-grade plotting utilities for Phase 4 multi-scenario benchmarks.

Provides:
- :func:`plot_difficulty_ladder`: 3-row multi-scenario comparison of Success
  Rate, Mean Docking Time (with N/A markers), and 500 Hz Peak Contact Force
  (mean bars + max red diamonds + 15 N ceiling).
- :func:`plot_6d_ft_trace`: 2x2 diagnostic view for a representative eccentric
  trial showing XY search trajectory (with true circle/rect hole contour),
  insertion depth vs. time, 3D contact force ``(Fx, Fy, Fz)``, and 3D contact
  torque ``(Tx, Ty, Tz)`` in ``mN·m``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

from eval.metrics import EpisodeTrace, ScenarioSummary
from eval.runner import BenchmarkReport, ScenarioConfig

__all__ = ["plot_6d_ft_trace", "plot_difficulty_ladder", "plot_rl_stiffness_trace"]

_KNOWN_COMBO_STYLES: dict[str, tuple[str, str]] = {
    "Spiral · Impedance": ("#dc2626", "--"),
    "Spiral · ImpedanceSE3": ("#b91c1c", "-"),
    "Spiral · DiffIK": ("#f97316", "-."),
    "Admittance · Impedance": ("#1d4ed8", "-"),
    "Admittance · ImpedanceSE3": ("#2563eb", "-"),
    "Admittance · DiffIK": ("#15803d", "-"),
    "TiltAlign · Impedance": ("#7c3aed", "--"),
    "TiltAlign · ImpedanceSE3": ("#6d28d9", "-"),
    "TiltAlign · DiffIK": ("#0891b2", "-."),
    "RLResidual · ImpedanceSE3": ("#be185d", "-"),
    "RLResidual · Impedance": ("#db2777", "--"),
    "RL-VICES10D · ImpedanceSE3": ("#be185d", "-"),
    "RL-Pose6D · ImpedanceSE3": ("#ea580c", "--"),
    "RL-Generalist · ImpedanceSE3": ("#0f766e", "-"),
    "RL-Axial · ImpedanceSE3": ("#475569", "-."),
}

_FALLBACK_COLORS: tuple[str, ...] = (
    "#7c3aed",
    "#0891b2",
    "#be185d",
    "#4d7c0f",
    "#b45309",
    "#334155",
)

_FALLBACK_LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")

_SCENARIO_SHORT_LABELS: dict[str, str] = {
    "rod_standard": "rod_standard\n(0.51mm, chamf)",
    "rod_tight_02mm": "rod_tight_02mm\n(0.20mm, chamf)",
    "rod_tight_01mm": "rod_tight_01mm\n(0.10mm, chamf)",
    "rod_no_chamfer": "rod_no_chamfer\n(0.51mm, 0/0)",
    "rod_noisy_ft": "rod_noisy_ft\n(LPF+noise+bias)",
    "rod_jac_wrench": "rod_jac_wrench\n(wrench_jac)",
    "rect_peg_aligned": "rect_peg_aligned\n(12x8mm rect)",
    "horizontal_rod": "horizontal_rod\n(-X, ±5mm uv)",
    "tilted_30deg_rod": "tilted_30deg_rod\n(30°, ±5uv ±2w)",
    "rod_tilt_3deg": "rod_tilt_3deg\n(±4uv, ±3° tilt)",
    "rect_yaw_15deg": "rect_yaw_15deg\n(rect, ±15° yaw)",
    "horizontal_payload_err": "horiz_payload_err\n(bias+±50g/15mm)",
    "horizontal_rect_6dof": "horiz_rect_6dof\n(-X rect, 6-DoF)",
}


def _combo_style(label: str, idx: int) -> tuple[str, str]:
    if label in _KNOWN_COMBO_STYLES:
        return _KNOWN_COMBO_STYLES[label]
    return (
        _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)],
        _FALLBACK_LINESTYLES[idx % len(_FALLBACK_LINESTYLES)],
    )


def plot_difficulty_ladder(
    report: BenchmarkReport,
    out_path: Path,
    title: str | None = None,
) -> Path:
    """Save a 3-panel multi-scenario difficulty-ladder summary figure."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    scenario_names: list[str] = []
    for sc in report.scenarios:
        if sc.name not in scenario_names:
            scenario_names.append(sc.name)
    for s in report.summaries:
        if s.scenario not in scenario_names:
            scenario_names.append(s.scenario)

    combo_keys: list[tuple[str, str]] = []
    for s in report.summaries:
        key = (s.policy, s.controller)
        if key not in combo_keys:
            combo_keys.append(key)

    n_sc = max(len(scenario_names), 1)
    n_cb = max(len(combo_keys), 1)

    lookup: dict[tuple[str, str, str], ScenarioSummary] = {
        (s.scenario, s.policy, s.controller): s for s in report.summaries
    }

    fig_w = max(12.2, 1.95 * n_sc + 2.8)
    fig = Figure(figsize=(fig_w, 12.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)

    x = np.arange(n_sc, dtype=np.float64)
    group_width = min(0.82, 0.22 * n_cb + 0.16)
    bar_w = group_width / n_cb
    offsets = (np.arange(n_cb) - 0.5 * (n_cb - 1)) * bar_w

    combo_labels = [report.combo_label(p, c) for p, c in combo_keys]
    combo_colors = [_combo_style(lbl, i)[0] for i, lbl in enumerate(combo_labels)]

    # ------------------------------------------------------------------
    # Row 1: Success Rate [%]
    # ------------------------------------------------------------------
    ax_sr = axes[0]
    for ci, ((p_name, c_name), lbl, color) in enumerate(
        zip(combo_keys, combo_labels, combo_colors, strict=True)
    ):
        vals = []
        for sc_name in scenario_names:
            s = lookup.get((sc_name, p_name, c_name))
            vals.append(100.0 * s.success_rate if s is not None else 0.0)
        bars = ax_sr.bar(
            x + offsets[ci],
            vals,
            width=bar_w * 0.90,
            color=color,
            alpha=0.88,
            edgecolor="#ffffff",
            linewidth=0.7,
            label=lbl,
            zorder=3,
        )
        dense_bars = n_cb >= 5 and n_sc >= 6
        for bar, v in zip(bars, vals, strict=True):
            ax_sr.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + (2.0 if not dense_bars else 2.6),
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                rotation=90 if dense_bars else 0,
                fontsize=6.4 if dense_bars else (7.6 if n_sc >= 6 else 8.4),
                fontweight="bold",
                color="#0f172a" if v > 0 else "#991b1b",
            )

    ax_sr.axhline(90.0, color="#15803d", linestyle=":", linewidth=1.2, alpha=0.8, zorder=2)
    ax_sr.text(
        1.004,
        90.0,
        "90%\ntarget",
        transform=ax_sr.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=7.6,
        color="#15803d",
        style="italic",
    )
    ax_sr.set_ylabel("Success Rate [%]")
    ax_sr.set_ylim(0.0, 122.0 if (n_cb >= 5 and n_sc >= 6) else 118.0)
    ax_sr.set_yticks([0, 25, 50, 75, 100])
    ax_sr.set_title("Success Rate Across Difficulty Ladder", fontsize=11.0, fontweight="bold", pad=6)
    ax_sr.grid(True, axis="y", alpha=0.3, zorder=0)

    # ------------------------------------------------------------------
    # Row 2: Mean Docking Time [s]
    # ------------------------------------------------------------------
    ax_tm = axes[1]
    max_time_top = 10.0
    for ci, ((p_name, c_name), color) in enumerate(zip(combo_keys, combo_colors, strict=True)):
        means = []
        stds = []
        valid_mask = []
        for sc_name in scenario_names:
            s = lookup.get((sc_name, p_name, c_name))
            if s is not None and math.isfinite(s.mean_time_s):
                means.append(s.mean_time_s)
                stds.append(s.std_time_s if math.isfinite(s.std_time_s) else 0.0)
                valid_mask.append(True)
                max_time_top = max(max_time_top, s.mean_time_s + (s.std_time_s if math.isfinite(s.std_time_s) else 0.0))
            else:
                means.append(0.0)
                stds.append(0.0)
                valid_mask.append(False)

        xs = x + offsets[ci]
        bars = ax_tm.bar(
            xs,
            means,
            width=bar_w * 0.90,
            color=color,
            alpha=0.86,
            edgecolor="#ffffff",
            linewidth=0.7,
            zorder=3,
        )
        # Error bars only where std > 0.
        for xi, m, sd, ok in zip(xs, means, stds, valid_mask, strict=True):
            if ok and sd > 1e-4:
                ax_tm.errorbar(
                    xi,
                    m,
                    yerr=sd,
                    fmt="none",
                    ecolor="#334155",
                    elinewidth=1.0,
                    capsize=2.2,
                    zorder=4,
                )
        dense_bars = n_cb >= 5 and n_sc >= 6
        for bar, m, sd, ok in zip(bars, means, stds, valid_mask, strict=True):
            cx = bar.get_x() + bar.get_width() / 2.0
            if ok:
                y_top = m + (sd if sd > 1e-4 else 0.0)
                ax_tm.text(
                    cx,
                    y_top + max_time_top * (0.025 if not dense_bars else 0.03),
                    f"{m:.1f}s",
                    ha="center",
                    va="bottom",
                    rotation=90 if dense_bars else 0,
                    fontsize=6.4 if dense_bars else (7.3 if n_sc >= 6 else 8.2),
                    fontweight="bold",
                    color="#1e293b",
                )
            else:
                ax_tm.text(
                    cx,
                    max_time_top * 0.03,
                    "N/A",
                    ha="center",
                    va="bottom",
                    rotation=90 if dense_bars else 0,
                    fontsize=6.2 if dense_bars else (7.0 if n_sc >= 6 else 7.8),
                    fontweight="bold",
                    color="#b91c1c",
                )

    ax_tm.set_ylabel("Docking Time [s]")
    ax_tm.set_ylim(0.0, max_time_top * (1.30 if (n_cb >= 5 and n_sc >= 6) else 1.24))
    ax_tm.set_title(
        "Mean Docking Time on Successful Episodes (±1σ; N/A = 0% Success)",
        fontsize=11.0,
        fontweight="bold",
        pad=6,
    )
    ax_tm.grid(True, axis="y", alpha=0.3, zorder=0)

    # ------------------------------------------------------------------
    # Row 3: Mean & Max 500 Hz Peak Contact Force [N]
    # ------------------------------------------------------------------
    ax_fc = axes[2]
    max_force_top = 16.5
    for s in report.summaries:
        if math.isfinite(s.max_peak_500hz_n):
            max_force_top = max(max_force_top, s.max_peak_500hz_n)

    diamond_labeled = False
    for ci, ((p_name, c_name), color) in enumerate(zip(combo_keys, combo_colors, strict=True)):
        means = []
        maxes = []
        for sc_name in scenario_names:
            s = lookup.get((sc_name, p_name, c_name))
            means.append(s.mean_peak_500hz_n if (s is not None and math.isfinite(s.mean_peak_500hz_n)) else 0.0)
            maxes.append(s.max_peak_500hz_n if (s is not None and math.isfinite(s.max_peak_500hz_n)) else 0.0)

        xs = x + offsets[ci]
        ax_fc.bar(
            xs,
            means,
            width=bar_w * 0.90,
            color=color,
            alpha=0.80,
            edgecolor="#ffffff",
            linewidth=0.7,
            zorder=3,
        )
        ax_fc.scatter(
            xs,
            maxes,
            marker="D",
            s=30,
            color="#b91c1c",
            edgecolor="#ffffff",
            linewidth=0.65,
            zorder=5,
            label="Max 500 Hz Peak [N]" if not diamond_labeled else None,
        )
        diamond_labeled = True

        # Annotate max peak cleanly above each diamond:
        # Keep values < 14.3 N visually below the 15.0 N safety line so labels never
        # mislead; only lift values in [14.3, 15.4] N cleanly above the 15.0 N line.
        for xi, mx in zip(xs, maxes, strict=True):
            if mx <= 0.0:
                continue
            if 14.3 <= mx <= 15.4:
                y_txt = 15.60
            elif mx < 14.3:
                y_txt = min(mx + 0.50, 14.25)
            else:
                y_txt = mx + max_force_top * 0.028
            ax_fc.text(
                xi,
                y_txt,
                f"{mx:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0 if n_sc >= 6 else 7.8,
                fontweight="bold",
                color="#991b1b",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88),
            )

    ax_fc.axhline(
        15.0,
        color="#991b1b",
        linestyle="--",
        linewidth=1.35,
        label="Safety Reference (15.0 N)",
        zorder=2,
    )
    ax_fc.set_ylabel("500 Hz Contact Force [N]")
    ax_fc.set_ylim(0.0, max_force_top * 1.24)
    ax_fc.set_title(
        "Mean (Bar) & Max (Red Diamond) 500 Hz Peak Contact Force [N]",
        fontsize=11.0,
        fontweight="bold",
        pad=6,
    )
    ax_fc.grid(True, axis="y", alpha=0.3, zorder=0)
    ax_fc.legend(loc="upper left", fontsize=8.2, framealpha=0.92, ncol=2)

    tick_labels = [_SCENARIO_SHORT_LABELS.get(name, name) for name in scenario_names]
    ax_fc.set_xticks(x)
    ax_fc.set_xticklabels(tick_labels, fontsize=8.6)

    # Shared figure-level legend above Row 1.
    handles, labels = ax_sr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=min(len(labels), 4),
        fontsize=9.2,
        framealpha=0.95,
    )

    n_eps = report.summaries[0].num_episodes if report.summaries else 0
    suptitle = (
        title
        if title is not None
        else f"Phase 4 No-Vision Assembly Benchmark — Difficulty Ladder ({n_eps} Episodes / Cell)"
    )
    fig.suptitle(
        suptitle,
        fontsize=13.2,
        fontweight="bold",
        y=0.988,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
    fig.savefig(out, dpi=150)
    return out


def _select_featured_trace(
    traces_by_combo: Mapping[str, EpisodeTrace],
    success_depth_mm: float,
) -> tuple[str, EpisodeTrace]:
    """Choose the clearest combo for 3D Force/Torque panels (fastest successful, else deepest)."""
    items = list(traces_by_combo.items())
    if not items:
        raise ValueError("traces_by_combo must not be empty.")

    def _score(item: tuple[str, EpisodeTrace]) -> tuple[int, float, float]:
        _, tr = item
        max_depth = float(np.max(tr.depths_mm)) if tr.depths_mm.size > 0 else 0.0
        dur = float(tr.times[-1]) if tr.times.size > 0 else 1e9
        reached = 1 if max_depth >= success_depth_mm else 0
        # Prefer reached=1, then shortest duration, then deepest.
        return (-reached, dur if reached else 1e9, -max_depth)

    return min(items, key=_score)


def _draw_hole_contour(
    ax: Axes,
    scenario: ScenarioConfig,
    ox: float,
    oy: float,
    dyaw_deg: float,
) -> None:
    hole = scenario.workpiece.hole
    chamfer_mm = float(scenario.workpiece.hole_chamfer) * 1000.0
    kind = hole.get("type", "circle")

    if kind == "rect":
        w_mm = float(hole["width"]) * 1000.0
        h_mm = float(hole["height"]) * 1000.0
        rot = Affine2D().rotate_deg_around(ox, oy, dyaw_deg) + ax.transData
        hole_patch = Rectangle(
            (ox - 0.5 * w_mm, oy - 0.5 * h_mm),
            w_mm,
            h_mm,
            facecolor="#dcfce7",
            edgecolor="#15803d",
            linewidth=1.6,
            alpha=0.68,
            label=f"True Rect Hole ({w_mm:.1f}x{h_mm:.1f} mm)",
            zorder=1,
            transform=rot,
        )
        ax.add_patch(hole_patch)
        if chamfer_mm > 1e-6:
            cw = w_mm + 2.0 * chamfer_mm
            ch = h_mm + 2.0 * chamfer_mm
            chamf_patch = Rectangle(
                (ox - 0.5 * cw, oy - 0.5 * ch),
                cw,
                ch,
                facecolor="none",
                edgecolor="#15803d",
                linestyle=":",
                linewidth=1.2,
                label=f"Chamfer Rim (+{chamfer_mm:.1f} mm)",
                zorder=1,
                transform=rot,
            )
            ax.add_patch(chamf_patch)
    else:
        r_mm = float(hole.get("radius", 0.0045)) * 1000.0
        hole_patch = Circle(
            (ox, oy),
            r_mm,
            facecolor="#dcfce7",
            edgecolor="#15803d",
            linewidth=1.6,
            alpha=0.68,
            label=f"True Hole Mouth (r={r_mm:.2f} mm)",
            zorder=1,
        )
        ax.add_patch(hole_patch)
        if chamfer_mm > 1e-6:
            chamf_patch = Circle(
                (ox, oy),
                r_mm + chamfer_mm,
                facecolor="none",
                edgecolor="#15803d",
                linestyle=":",
                linewidth=1.2,
                label=f"Chamfer Rim (r={r_mm + chamfer_mm:.2f} mm)",
                zorder=1,
            )
            ax.add_patch(chamf_patch)


def plot_6d_ft_trace(
    traces_by_combo: Mapping[str, EpisodeTrace],
    scenario: ScenarioConfig,
    offset_mm: tuple[float, ...],
    out_path: Path,
    featured_combo: str | None = None,
) -> Path:
    """Save a 2x2 diagnostic plot (tangent path, depth, 3D force, 3D torque) for one scenario.

    Args:
        traces_by_combo: Mapping from display label to :class:`EpisodeTrace`.
        scenario: Scenario metadata (workpiece geometry, wrench source, success ratio).
        offset_mm: Representative socket offset as 2-tuple ``(dx_mm, dy_mm)``,
            3-tuple ``(dx_mm, dy_mm, dyaw_deg)``, or 6-tuple
            ``(du_mm, dv_mm, dw_mm, droll_deg, dpitch_deg, dyaw_deg)``.
        out_path: Destination PNG path.
        featured_combo: Optional combo label to display in the bottom 3D force/torque
            panels. When ``None``, selects the fastest successful (or deepest) combo.
    """
    if not traces_by_combo:
        raise ValueError("traces_by_combo must contain at least one EpisodeTrace.")
    if featured_combo is not None and featured_combo not in traces_by_combo:
        valid = ", ".join(traces_by_combo.keys())
        raise ValueError(
            f"Unknown featured_combo={featured_combo!r}. Available combos: {valid}"
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if len(offset_mm) == 2:
        ox, oy = float(offset_mm[0]), float(offset_mm[1])
        dz_mm = droll_deg = dpitch_deg = dyaw_deg = 0.0
        offset_label = f"Offset = ({ox:+.2f}, {oy:+.2f}) mm"
    elif len(offset_mm) == 3:
        ox, oy, dyaw_deg = (
            float(offset_mm[0]),
            float(offset_mm[1]),
            float(offset_mm[2]),
        )
        dz_mm = droll_deg = dpitch_deg = 0.0
        if abs(dyaw_deg) > 1e-6:
            offset_label = f"Offset = ({ox:+.2f}, {oy:+.2f}) mm, {dyaw_deg:+.1f}°"
        else:
            offset_label = f"Offset = ({ox:+.2f}, {oy:+.2f}) mm"
    elif len(offset_mm) == 6:
        ox, oy, dz_mm, droll_deg, dpitch_deg, dyaw_deg = (
            float(v) for v in offset_mm
        )
        offset_label = (
            f"Offset = ({ox:+.2f}, {oy:+.2f}, {dz_mm:+.2f}) mm, "
            f"({droll_deg:+.1f}, {dpitch_deg:+.1f}, {dyaw_deg:+.1f})°"
        )
    else:
        raise ValueError(
            f"offset_mm must have length 2, 3, or 6, got {len(offset_mm)}."
        )

    if featured_combo is not None:
        feat_label, feat_tr = featured_combo, traces_by_combo[featured_combo]
    else:
        hole_depth_mm_sel = float(scenario.workpiece.hole_depth) * 1000.0
        feat_label, feat_tr = _select_featured_trace(
            traces_by_combo, float(scenario.success_depth_ratio) * hole_depth_mm_sel
        )

    is_rotated_task_frame = False
    if feat_tr.nominal_hole_quat is not None:
        q_nom = np.asarray(feat_tr.nominal_hole_quat, dtype=np.float64).reshape(4)
        q_norm = float(np.linalg.norm(q_nom))
        if q_norm > 1e-12:
            q_nom = q_nom / q_norm
            # Any non-identity R_T (including pure Z-yaw) uses task-frame (u, v) and wrench_task.
            is_rotated_task_frame = bool(abs(abs(float(q_nom[0])) - 1.0) > 1e-6)

    hole_depth_mm = float(scenario.workpiece.hole_depth) * 1000.0
    success_depth_mm = float(scenario.success_depth_ratio) * hole_depth_mm

    fig = Figure(figsize=(13.6, 9.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): XY Search Trajectory + True Hole Contour
    # ------------------------------------------------------------------
    ax_xy = axes[0, 0]
    _draw_hole_contour(ax_xy, scenario, ox, oy, dyaw_deg)
    ax_xy.plot(
        [0.0],
        [0.0],
        marker="x",
        markersize=8,
        mew=2.0,
        color="#0f172a",
        label="Nominal Hole (0, 0)",
        zorder=5,
    )
    ax_xy.plot([ox], [oy], marker="+", markersize=9, mew=2.0, color="#15803d", zorder=5)

    for idx, (label, tr) in enumerate(traces_by_combo.items()):
        color, ls = _combo_style(label, idx)
        if tr.xy_rel_mm.shape[0] == 0:
            continue
        dur = float(tr.times[-1]) if tr.times.size > 0 else 0.0
        final_d = float(tr.depths_mm[-1]) if tr.depths_mm.size > 0 else 0.0
        tag = f"{dur:.1f}s" if final_d >= success_depth_mm else f"fail {final_d:.1f}mm"
        ax_xy.plot(
            tr.xy_rel_mm[:, 0],
            tr.xy_rel_mm[:, 1],
            color=color,
            linestyle=ls,
            linewidth=1.85,
            alpha=0.92,
            label=f"{label} ({tag})",
            zorder=3,
        )
        ax_xy.plot(
            [tr.xy_rel_mm[-1, 0]],
            [tr.xy_rel_mm[-1, 1]],
            marker="o",
            markersize=4.5,
            color=color,
            zorder=4,
        )

    # Compute exact bounding box covering both hole+chamfer contour and all trajectories,
    # then expand datalim upward so the 2-column legend stays cleanly above the contour
    # without triggering Matplotlib's fixed-ylim + adjustable-datalim warning or clipping.
    hole = scenario.workpiece.hole
    chamf_mm = float(scenario.workpiece.hole_chamfer) * 1000.0
    if hole.get("type") == "rect":
        hx = 0.5 * float(hole["width"]) * 1000.0 + chamf_mm
        hy = 0.5 * float(hole["height"]) * 1000.0 + chamf_mm
        r_bound = math.hypot(hx, hy) if abs(dyaw_deg) > 1e-6 else max(hx, hy)
        bx_min, bx_max = ox - (r_bound if abs(dyaw_deg) > 1e-6 else hx), ox + (r_bound if abs(dyaw_deg) > 1e-6 else hx)
        by_min, by_max = oy - (r_bound if abs(dyaw_deg) > 1e-6 else hy), oy + (r_bound if abs(dyaw_deg) > 1e-6 else hy)
    else:
        r_outer = float(hole.get("radius", 0.0045)) * 1000.0 + chamf_mm
        bx_min, bx_max = ox - r_outer, ox + r_outer
        by_min, by_max = oy - r_outer, oy + r_outer

    xs_all = [0.0, ox, bx_min, bx_max]
    ys_all = [0.0, oy, by_min, by_max]
    for tr in traces_by_combo.values():
        if tr.xy_rel_mm.shape[0] > 0:
            xs_all.extend([float(np.min(tr.xy_rel_mm[:, 0])), float(np.max(tr.xy_rel_mm[:, 0]))])
            ys_all.extend([float(np.min(tr.xy_rel_mm[:, 1])), float(np.max(tr.xy_rel_mm[:, 1]))])

    x_min, x_max = min(xs_all), max(xs_all)
    y_min, y_max = min(ys_all), max(ys_all)
    span_x = max(x_max - x_min, 4.0)
    span_y = max(y_max - y_min, 4.0)
    ax_xy.update_datalim(
        [
            [x_min - 0.12 * span_x, y_min - 0.14 * span_y],
            [x_max + 0.12 * span_x, y_max + 0.44 * span_y],
        ]
    )
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.autoscale_view()
    if is_rotated_task_frame:
        ax_xy.set_xlabel("Relative Tip u [mm]")
        ax_xy.set_ylabel("Relative Tip v [mm]")
        ax_xy.set_title(f"Tangent-Plane (u, v) Trajectory · {offset_label}")
    else:
        ax_xy.set_xlabel("Relative Tip X [mm]")
        ax_xy.set_ylabel("Relative Tip Y [mm]")
        ax_xy.set_title(f"XY Search Trajectory · {offset_label}")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="upper left", fontsize=7.3, framealpha=0.93, ncol=2)

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): Insertion Depth vs. Time
    # ------------------------------------------------------------------
    ax_dp = axes[0, 1]
    for idx, (label, tr) in enumerate(traces_by_combo.items()):
        color, ls = _combo_style(label, idx)
        if tr.times.size == 0:
            continue
        ax_dp.plot(
            tr.times,
            tr.depths_mm,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=label,
        )
    ax_dp.axhline(
        success_depth_mm,
        color="#15803d",
        linestyle=":",
        linewidth=1.4,
        label=f"Success Depth ({success_depth_mm:.2f} mm)",
    )
    ax_dp.set_xlabel("Time [s]")
    ax_dp.set_ylabel("Insertion Depth [mm]")
    ax_dp.set_title("Insertion Depth vs. Time")
    ax_dp.set_ylim(-1.0, hole_depth_mm + 2.8)
    ax_dp.grid(True, alpha=0.3)
    ax_dp.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 3 & 4 (Bottom): 3D Contact Force & 3D Torque for Featured Combo
    # ------------------------------------------------------------------
    if (
        is_rotated_task_frame
        and feat_tr.wrench_task is not None
        and feat_tr.wrench_task.shape == feat_tr.wrench_ft.shape
    ):
        wrench = feat_tr.wrench_task
        f_labels = ("Fu", "Fv", "Fn")
        t_labels = ("Tu", "Tv", "Tn")
        f_title_prefix = "Task-Frame 3D Contact Force"
        t_title_prefix = "Task-Frame 3D Contact Torque"
    else:
        wrench = feat_tr.wrench_jac if scenario.wrench_source == "jac" else feat_tr.wrench_ft
        f_labels = ("Fx", "Fy", "Fz")
        t_labels = ("Tx", "Ty", "Tz")
        f_title_prefix = "3D Contact Force"
        t_title_prefix = "3D Contact Torque"
    t_arr = feat_tr.times

    ax_f = axes[1, 0]
    if t_arr.size > 0 and wrench.shape[0] == t_arr.size:
        ax_f.plot(t_arr, wrench[:, 0], color="#dc2626", linewidth=1.45, alpha=0.9, label=f_labels[0])
        ax_f.plot(t_arr, wrench[:, 1], color="#16a34a", linewidth=1.45, alpha=0.9, label=f_labels[1])
        ax_f.plot(t_arr, wrench[:, 2], color="#2563eb", linewidth=1.85, alpha=0.95, label=f_labels[2])
        if feat_tr.step_peak_500hz.size == t_arr.size:
            pk500 = float(np.max(feat_tr.step_peak_500hz))
            ax_f.plot(
                t_arr,
                feat_tr.step_peak_500hz,
                color="#94a3b8",
                linewidth=1.0,
                linestyle=":",
                alpha=0.85,
                label=f"500 Hz |F| peak (max {pk500:.1f} N)",
            )
    ax_f.axhline(15.0, color="#991b1b", linestyle="--", linewidth=1.2, alpha=0.8, label="15.0 N ref")
    ax_f.axhline(0.0, color="#64748b", linewidth=0.7, alpha=0.6)
    f_lo, f_hi = ax_f.get_ylim()
    ax_f.set_ylim(f_lo, max(f_hi, 16.4))
    ax_f.set_xlabel("Time [s]")
    ax_f.set_ylabel(f"Contact Force [N] ({scenario.wrench_source})")
    ax_f.set_title(f"{f_title_prefix} — {feat_label}")
    ax_f.grid(True, alpha=0.3)
    ax_f.legend(loc="upper right", fontsize=7.8, framealpha=0.92, ncol=2)

    ax_t = axes[1, 1]
    if t_arr.size > 0 and wrench.shape[0] == t_arr.size:
        torq_mnm = wrench[:, 3:6] * 1000.0
        ax_t.plot(t_arr, torq_mnm[:, 0], color="#dc2626", linewidth=1.45, alpha=0.9, label=t_labels[0])
        ax_t.plot(t_arr, torq_mnm[:, 1], color="#16a34a", linewidth=1.45, alpha=0.9, label=t_labels[1])
        ax_t.plot(t_arr, torq_mnm[:, 2], color="#2563eb", linewidth=1.45, alpha=0.9, label=t_labels[2])
    ax_t.axhline(0.0, color="#64748b", linewidth=0.7, alpha=0.6)
    ax_t.set_xlabel("Time [s]")
    ax_t.set_ylabel(f"Contact Torque [mN·m] ({scenario.wrench_source})")
    ax_t.set_title(f"{t_title_prefix} — {feat_label}")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(loc="upper right", fontsize=8.0, framealpha=0.92, ncol=3)

    fig.suptitle(
        f"6D F/T Trace Diagnostic — {scenario.name} ({scenario.description})",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out, dpi=150)
    return out


def plot_rl_stiffness_trace(
    trace: EpisodeTrace,
    out_path: Path,
    *,
    title: str | None = None,
    hole_depth_mm: float = 25.0,
) -> Path:
    """Plot Passive VICES 4D stiffness ``[k_uv, k_n, k_tilt, k_yaw]`` vs. time & depth."""
    if trace.stiffness is None:
        raise ValueError("plot_rl_stiffness_trace requires trace.stiffness (shape (N, 4)).")
    stiff = np.asarray(trace.stiffness, dtype=np.float64)
    if stiff.ndim != 2 or stiff.shape[1] != 4:
        raise ValueError(f"Expected trace.stiffness shape (N, 4), got {stiff.shape}.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    t = np.asarray(trace.times, dtype=np.float64)
    d = np.asarray(trace.depths_mm, dtype=np.float64)
    pk500 = np.asarray(trace.step_peak_500hz, dtype=np.float64)
    n = min(t.size, stiff.shape[0], d.size, pk500.size)
    t, stiff, d, pk500 = t[:n], stiff[:n], d[:n], pk500[:n]
    states = list(trace.states[:n])

    fig = Figure(figsize=(12.8, 8.2))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)

    def _shade_phases(ax: Axes) -> None:
        if n == 0 or len(states) != n:
            return
        phase_colors = {
            "APPROACH": "#eff6ff",
            "RL_DOCK": "#fdf2f8",
            "SEATED": "#f0fdf4",
        }
        start = 0
        for i in range(1, n + 1):
            if i == n or states[i] != states[start]:
                c = phase_colors.get(states[start])
                if c is not None:
                    ax.axvspan(t[start], t[min(i, n - 1)], color=c, alpha=0.75, zorder=0)
                start = i

    rl_mask = np.array([s == "RL_DOCK" for s in states], dtype=bool) if len(states) == n else np.ones(n, dtype=bool)

    # Top-Left: Translational stiffness vs Time
    ax_kt = axes[0, 0]
    _shade_phases(ax_kt)
    if n > 0:
        ax_kt.plot(t, stiff[:, 0], color="#be185d", linewidth=2.0, label="k_uv [N/m]")
        ax_kt.plot(t, stiff[:, 1], color="#1d4ed8", linewidth=2.0, label="k_n [N/m]")
    ax_kt.set_xlabel("Time [s]")
    ax_kt.set_ylabel("Translational Stiffness [N/m]")
    ax_kt.set_title("Passive VICES Translational Stiffness vs. Time")
    ax_kt.grid(True, alpha=0.3)
    ax_kt.legend(loc="best", fontsize=8.5, framealpha=0.92)

    # Top-Right: Rotational stiffness vs Time
    ax_kr = axes[0, 1]
    _shade_phases(ax_kr)
    if n > 0:
        ax_kr.plot(t, stiff[:, 2], color="#0f766e", linewidth=2.0, label="k_tilt [N·m/rad]")
        ax_kr.plot(t, stiff[:, 3], color="#ea580c", linewidth=2.0, label="k_yaw [N·m/rad]")
    ax_kr.set_xlabel("Time [s]")
    ax_kr.set_ylabel("Rotational Stiffness [N·m/rad]")
    ax_kr.set_title("Passive VICES Rotational Stiffness vs. Time")
    ax_kr.grid(True, alpha=0.3)
    ax_kr.legend(loc="best", fontsize=8.5, framealpha=0.92)

    # Bottom-Left: Stiffness vs Insertion Depth during RL_DOCK
    ax_kd = axes[1, 0]
    if np.any(rl_mask):
        ax_kd.plot(d[rl_mask], stiff[rl_mask, 0], color="#be185d", linewidth=1.6, alpha=0.85, label="k_uv (RL_DOCK)")
        ax_kd.plot(d[rl_mask], stiff[rl_mask, 1], color="#1d4ed8", linewidth=1.6, alpha=0.85, label="k_n (RL_DOCK)")
    elif n > 0:
        ax_kd.plot(d, stiff[:, 0], color="#be185d", linewidth=1.6, alpha=0.85, label="k_uv")
        ax_kd.plot(d, stiff[:, 1], color="#1d4ed8", linewidth=1.6, alpha=0.85, label="k_n")
    ax_kd.axvline(0.95 * hole_depth_mm, color="#15803d", linestyle=":", linewidth=1.3, label="95% Depth")
    ax_kd.set_xlabel("Insertion Depth [mm]")
    ax_kd.set_ylabel("Translational Stiffness [N/m]")
    ax_kd.set_title("Stiffness Adaptation vs. Insertion Depth")
    ax_kd.grid(True, alpha=0.3)
    ax_kd.legend(loc="best", fontsize=8.5, framealpha=0.92)

    # Bottom-Right: 500 Hz Peak Contact Force & Depth vs Time
    ax_fp = axes[1, 1]
    _shade_phases(ax_fp)
    if n > 0:
        l1 = ax_fp.plot(t, pk500, color="#dc2626", linewidth=1.6, alpha=0.9, label="500 Hz |F| peak [N]")
        ax_fp.axhline(15.0, color="#991b1b", linestyle="--", linewidth=1.1, alpha=0.75, label="15 N ref")
        ax_fp.set_ylabel("Peak Contact Force [N]", color="#991b1b")
        ax_fp.set_xlabel("Time [s]")
        ax_fp2 = ax_fp.twinx()
        l2 = ax_fp2.plot(t, d, color="#15803d", linewidth=1.8, linestyle="-.", label="Depth [mm]")
        ax_fp2.set_ylabel("Insertion Depth [mm]", color="#15803d")
        ax_fp2.set_ylim(-1.0, hole_depth_mm + 3.0)
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax_fp.legend(lines, labels, loc="upper left", fontsize=8.2, framealpha=0.92)
    ax_fp.set_title("500 Hz Peak Force & Insertion Depth vs. Time")
    ax_fp.grid(True, alpha=0.3)

    fig.suptitle(
        title or "Phase 6 Passive VICES Stiffness & Contact Force Trace",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out, dpi=150)
    return out
