"""Phase 4 unit, extensibility, and end-to-end integration tests for ``src/eval/``."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from controllers import ActionCommand
from envs.base_arm_env import Observation
from eval import (
    DEFAULT_CONTROLLERS,
    DEFAULT_POLICIES,
    BenchmarkRunner,
    EpisodeRecord,
    PolicySpec,
    ScenarioConfig,
    compute_summary,
    export_episodes_csv,
    export_summary_csv,
    format_markdown_table,
    format_summary_table,
    generate_offsets,
    make_difficulty_ladder,
    plot_6d_ft_trace,
    plot_difficulty_ladder,
    resolve_scenarios,
)
from policies import BasePolicy
from sim import rod_insert


def _make_record(
    *,
    scenario: str = "rod_standard",
    policy: str = "admittance",
    controller: str = "impedance",
    episode_idx: int = 0,
    success: bool = True,
    docking_time_s: float = 10.0,
    peak_50hz: float = 5.0,
    rms_50hz: float = 2.0,
    steady_50hz: float = 1.8,
    peak_500hz: float = 8.0,
    final_depth_mm: float = 24.5,
    final_lateral_err_mm: float = 0.15,
) -> EpisodeRecord:
    return EpisodeRecord(
        scenario=scenario,
        policy=policy,
        controller=controller,
        actuation_mode="torque",
        wrench_source="ft",
        episode_idx=episode_idx,
        seed=42 + episode_idx,
        offset_dx_mm=2.5,
        offset_dy_mm=-2.0,
        offset_dyaw_deg=0.0,
        success=success,
        timed_out=not success,
        docking_time_s=docking_time_s,
        final_depth_mm=final_depth_mm,
        final_lateral_err_mm=final_lateral_err_mm,
        final_yaw_err_deg=0.0,
        final_state="SEATED" if success else "ADMITTANCE_ALIGN",
        peak_force_50hz_n=peak_50hz,
        rms_force_50hz_n=rms_50hz,
        steady_force_50hz_n=steady_50hz,
        peak_force_500hz_n=peak_500hz,
        peak_torque_50hz_nm=0.12,
    )


def test_metrics_compute_summary_mixed_all_fail_and_empty() -> None:
    """Verify compute_summary across mixed outcomes, all-failed runs, and empty lists."""
    # Mixed records (2 successes + 1 failure).
    recs = [
        _make_record(episode_idx=0, success=True, docking_time_s=8.0, peak_50hz=4.0, peak_500hz=7.0, steady_50hz=1.6, final_depth_mm=24.8, final_lateral_err_mm=0.10),
        _make_record(episode_idx=1, success=True, docking_time_s=12.0, peak_50hz=6.0, peak_500hz=11.0, steady_50hz=2.0, final_depth_mm=24.6, final_lateral_err_mm=0.20),
        _make_record(episode_idx=2, success=False, docking_time_s=55.0, peak_50hz=8.0, peak_500hz=13.0, steady_50hz=5.0, final_depth_mm=1.2, final_lateral_err_mm=3.30),
    ]
    summary = compute_summary(recs)
    assert summary.num_episodes == 3
    assert summary.num_success == 2
    assert summary.success_rate == pytest.approx(2.0 / 3.0)
    assert summary.mean_time_s == pytest.approx(10.0)
    assert summary.std_time_s == pytest.approx(2.0)
    assert summary.median_time_s == pytest.approx(10.0)
    assert summary.mean_peak_50hz_n == pytest.approx(6.0)
    assert summary.max_peak_50hz_n == pytest.approx(8.0)
    assert summary.mean_steady_50hz_n == pytest.approx(1.8)
    assert summary.mean_peak_500hz_n == pytest.approx((7.0 + 11.0 + 13.0) / 3.0)
    assert summary.max_peak_500hz_n == pytest.approx(13.0)
    assert summary.mean_final_depth_mm == pytest.approx((24.8 + 24.6 + 1.2) / 3.0)
    assert summary.mean_final_lat_err_mm == pytest.approx((0.10 + 0.20 + 3.30) / 3.0)

    # All-failed records -> NaN docking times & steady force, finite forces & depth.
    failed_recs = [
        _make_record(episode_idx=0, success=False, docking_time_s=55.0, peak_500hz=9.5, final_depth_mm=0.4),
        _make_record(episode_idx=1, success=False, docking_time_s=55.0, peak_500hz=12.5, final_depth_mm=0.8),
    ]
    fail_sum = compute_summary(failed_recs)
    assert fail_sum.num_episodes == 2
    assert fail_sum.num_success == 0
    assert fail_sum.success_rate == 0.0
    assert math.isnan(fail_sum.mean_time_s)
    assert math.isnan(fail_sum.std_time_s)
    assert math.isnan(fail_sum.median_time_s)
    assert math.isnan(fail_sum.mean_steady_50hz_n)
    assert fail_sum.mean_peak_500hz_n == pytest.approx(11.0)
    assert fail_sum.max_peak_500hz_n == pytest.approx(12.5)
    assert fail_sum.mean_final_depth_mm == pytest.approx(0.6)

    # Empty records -> safe NaN stats without ZeroDivisionError.
    empty_sum = compute_summary([], scenario="empty_sc", policy="p", controller="c", wrench_source="ft")
    assert empty_sum.scenario == "empty_sc"
    assert empty_sum.num_episodes == 0
    assert empty_sum.num_success == 0
    assert empty_sum.success_rate == 0.0
    assert math.isnan(empty_sum.mean_time_s)
    assert math.isnan(empty_sum.max_peak_500hz_n)


def test_metrics_format_table_and_csv_roundtrip(tmp_path: Path) -> None:
    """Verify summary table formatting and CSV export/read round-trip fidelity."""
    recs = [
        _make_record(scenario="rod_standard", policy="spiral", controller="impedance", episode_idx=0, success=True, docking_time_s=18.5),
        _make_record(scenario="rod_no_chamfer", policy="spiral", controller="impedance", episode_idx=0, success=False, docking_time_s=55.0),
    ]
    sums = [compute_summary([recs[0]]), compute_summary([recs[1]])]

    table = format_summary_table(sums)
    assert "[Scenario: rod_standard]" in table
    assert "[Scenario: rod_no_chamfer]" in table
    assert "spiral / impedance" in table
    assert "N/A" in table  # failed scenario time formatted cleanly

    ep_csv = export_episodes_csv(recs, tmp_path / "episodes.csv")
    sum_csv = export_summary_csv(sums, tmp_path / "summary.csv")
    assert ep_csv.exists() and sum_csv.exists()

    with ep_csv.open("r", encoding="utf-8", newline="") as fh:
        ep_rows = list(csv.DictReader(fh))
    assert len(ep_rows) == 2
    assert ep_rows[0]["scenario"] == "rod_standard"
    assert ep_rows[0]["success"] == "True"
    assert float(ep_rows[0]["docking_time_s"]) == pytest.approx(18.5)
    assert ep_rows[1]["scenario"] == "rod_no_chamfer"
    assert ep_rows[1]["success"] == "False"

    with sum_csv.open("r", encoding="utf-8", newline="") as fh:
        sum_rows = list(csv.DictReader(fh))
    assert len(sum_rows) == 2
    assert float(sum_rows[0]["success_rate"]) == pytest.approx(1.0)
    assert float(sum_rows[1]["success_rate"]) == pytest.approx(0.0)
    assert math.isnan(float(sum_rows[1]["mean_time_s"]))


def test_difficulty_ladder_validity_and_fixed_seed_reproducibility() -> None:
    """Verify the 7-scenario difficulty ladder definitions and fixed-seed offset identity."""
    ladder = make_difficulty_ladder()
    names = [sc.name for sc in ladder]
    assert names == [
        "rod_standard",
        "rod_tight_02mm",
        "rod_tight_01mm",
        "rod_no_chamfer",
        "rod_noisy_ft",
        "rod_jac_wrench",
        "rect_peg_aligned",
    ]
    by_name = {sc.name: sc for sc in ladder}

    assert by_name["rod_standard"].workpiece.clearance == pytest.approx(0.000507)
    assert by_name["rod_tight_02mm"].workpiece.clearance == pytest.approx(0.00020)
    assert by_name["rod_tight_01mm"].workpiece.clearance == pytest.approx(0.00010)
    assert by_name["rod_no_chamfer"].workpiece.peg_chamfer == 0.0
    assert by_name["rod_no_chamfer"].workpiece.hole_chamfer == 0.0
    assert by_name["rod_noisy_ft"].noise_cfg is not None
    assert by_name["rod_noisy_ft"].noise_cfg.force_noise_std == pytest.approx(0.15)
    assert by_name["rod_noisy_ft"].noise_cfg.torque_bias_range == pytest.approx(0.004)
    assert by_name["rod_jac_wrench"].wrench_source == "jac"
    assert by_name["rect_peg_aligned"].workpiece.hole["type"] == "rect"
    assert by_name["rect_peg_aligned"].workpiece.socket_yaw_range == 0.0
    assert by_name["rect_peg_aligned"].offset_yaw_range == 0.0

    # Preset & custom scenario resolution.
    assert len(resolve_scenarios("ladder")) == 7
    assert [s.name for s in resolve_scenarios("quick")] == [
        "rod_standard",
        "rod_tight_02mm",
        "rod_no_chamfer",
        "rod_noisy_ft",
    ]
    assert [s.name for s in resolve_scenarios("rod_standard,rect_peg_aligned")] == [
        "rod_standard",
        "rect_peg_aligned",
    ]
    with pytest.raises(ValueError, match="Unknown scenario"):
        resolve_scenarios("nonexistent_scenario")

    # Fixed-seed offsets are strictly reproducible.
    off_a = generate_offsets(by_name["rod_standard"], num_episodes=8, seed=123)
    off_b = generate_offsets(by_name["rod_standard"], num_episodes=8, seed=123)
    assert off_a == off_b
    assert len(off_a) == 8
    for dx, dy, dyaw in off_a:
        assert -0.005 <= dx <= 0.005
        assert -0.005 <= dy <= 0.005
        assert dyaw == 0.0


class _MinimalCustomHoldPolicy(BasePolicy):
    """Tiny user-defined policy verifying zero-boilerplate plug-in extensibility."""

    def __init__(self) -> None:
        self._hold_pos: np.ndarray | None = None
        self._hold_quat: np.ndarray | None = None
        self.saw_only_observations = True

    def reset(self, obs: Observation) -> None:
        if not isinstance(obs, Observation):
            self.saw_only_observations = False
        self._hold_pos = obs.tcp_pos.copy()
        self._hold_quat = obs.tcp_quat.copy()

    def act(self, obs: Observation) -> ActionCommand:
        if not isinstance(obs, Observation):
            self.saw_only_observations = False
        assert self._hold_pos is not None and self._hold_quat is not None
        return ActionCommand(mode="pose", pos=self._hold_pos.copy(), quat=self._hold_quat.copy())


def test_custom_policy_extensibility_without_framework_changes(tmp_path: Path) -> None:
    """Registering a new BasePolicy via PolicySpec plugs directly into BenchmarkRunner, CSV, and plots."""
    custom_spec = PolicySpec(
        name="custom_hold",
        label="CustomHold",
        factory=lambda _wp, _ws: _MinimalCustomHoldPolicy(),
    )
    fast_scenario = ScenarioConfig(
        name="rod_smoke",
        description="Short smoke scenario for extensibility verification",
        workpiece=rod_insert(),
        offset_xy_range=0.004,
        max_duration_s=0.30,
    )

    runner = BenchmarkRunner(
        policies=[custom_spec, DEFAULT_POLICIES["admittance"]],
        controllers=[DEFAULT_CONTROLLERS["impedance"]],
        scenarios=[fast_scenario],
        num_episodes=2,
        seed=7,
        verbose=False,
    )
    report = runner.run()

    assert len(report.summaries) == 2
    assert len(report.episodes) == 4
    assert ("rod_smoke", "custom_hold", "impedance") in report.traces

    # Verify both policies received identical paired offsets on every episode index.
    hold_eps = [e for e in report.episodes if e.policy == "custom_hold"]
    admit_eps = [e for e in report.episodes if e.policy == "admittance"]
    assert [(e.offset_dx_mm, e.offset_dy_mm, e.offset_dyaw_deg) for e in hold_eps] == [
        (e.offset_dx_mm, e.offset_dy_mm, e.offset_dyaw_deg) for e in admit_eps
    ]

    ep_csv, sum_csv = report.save_csvs(tmp_path)
    ladder_png = plot_difficulty_ladder(report, tmp_path / "ladder.png")
    trace_png = plot_6d_ft_trace(
        report.traces_for_scenario("rod_smoke"),
        fast_scenario,
        report.trace_offsets_mm["rod_smoke"],
        tmp_path / "trace_rod_smoke.png",
    )
    for path in (ep_csv, sum_csv, ladder_png, trace_png):
        assert path.exists() and path.stat().st_size > 0


def test_end_to_end_two_scenario_benchmark_csv_and_plots(tmp_path: Path) -> None:
    """End-to-end 2 scenarios x 2 combos x 2 episodes run verifying CSVs and both PNG chart types."""
    by_name = {sc.name: sc for sc in make_difficulty_ladder()}
    sc_rod = replace(by_name["rod_standard"], max_duration_s=22.0)
    sc_rect = replace(by_name["rect_peg_aligned"], max_duration_s=22.0)

    runner = BenchmarkRunner(
        policies=[DEFAULT_POLICIES["admittance"]],
        controllers=[DEFAULT_CONTROLLERS["impedance"], DEFAULT_CONTROLLERS["diff_ik"]],
        scenarios=[sc_rod, sc_rect],
        num_episodes=2,
        seed=42,
        verbose=False,
    )
    report = runner.run()

    assert len(report.summaries) == 4
    assert len(report.episodes) == 8
    assert len(report.traces) == 4

    # Both controllers on rod_standard should see identical paired offsets and succeed.
    rod_summaries = [s for s in report.summaries if s.scenario == "rod_standard"]
    assert len(rod_summaries) == 2
    assert all(s.success_rate == 1.0 for s in rod_summaries)

    # Export CSVs and generate both plot types (circle + rect hole contours).
    ep_csv, sum_csv = report.save_csvs(tmp_path)
    ladder_png = plot_difficulty_ladder(report, tmp_path / "difficulty_ladder.png")
    trace_rod_png = plot_6d_ft_trace(
        report.traces_for_scenario("rod_standard"),
        sc_rod,
        report.trace_offsets_mm["rod_standard"],
        tmp_path / "ft_trace_rod_standard.png",
    )
    trace_rect_png = plot_6d_ft_trace(
        report.traces_for_scenario("rect_peg_aligned"),
        sc_rect,
        report.trace_offsets_mm["rect_peg_aligned"],
        tmp_path / "ft_trace_rect_peg_aligned.png",
    )

    for p in (ep_csv, sum_csv, ladder_png, trace_rod_png, trace_rect_png):
        assert p.exists() and p.stat().st_size > 500, f"Expected non-empty artifact at {p}"

    # Validate CSV row counts match report.
    with ep_csv.open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 8
    with sum_csv.open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 4


class _MutatingObservationPolicy(BasePolicy):
    """Adversarial policy that mutates all Observation arrays in-place."""

    def __init__(self) -> None:
        self._hold_pos: np.ndarray | None = None
        self._hold_quat: np.ndarray | None = None

    def reset(self, obs: Observation) -> None:
        self._hold_pos = obs.tcp_pos.copy()
        self._hold_quat = obs.tcp_quat.copy()
        obs.wrench_ft[:] = 999.0
        obs.wrench_jac[:] = 999.0
        obs.q[:] = -123.0
        if obs.nominal_hole_pos is not None:
            obs.nominal_hole_pos[:] = -50.0

    def act(self, obs: Observation) -> ActionCommand:
        assert self._hold_pos is not None and self._hold_quat is not None
        obs.wrench_ft[:] = 999.0
        obs.wrench_jac[:] = 999.0
        obs.tcp_pos[:] = 123.0
        return ActionCommand(mode="pose", pos=self._hold_pos.copy(), quat=self._hold_quat.copy())


def test_observation_deep_clone_isolation() -> None:
    """In-place mutation of Observation inside policy.reset/act cannot corrupt runner metrics."""
    sc = ScenarioConfig(
        name="rod_mutate",
        description="Short isolation check",
        workpiece=rod_insert(),
        offset_xy_range=0.002,
        max_duration_s=0.20,
    )
    runner = BenchmarkRunner(
        policies=[
            PolicySpec(
                name="mutator",
                label="Mutator",
                factory=lambda _wp, _ws: _MutatingObservationPolicy(),
            )
        ],
        controllers=[DEFAULT_CONTROLLERS["impedance"]],
        scenarios=[sc],
        num_episodes=1,
        seed=11,
        verbose=False,
    )
    report = runner.run()
    rec = report.episodes[0]
    tr = report.traces[("rod_mutate", "mutator", "impedance")]
    assert rec.peak_force_50hz_n < 10.0, f"Corrupted peak_force_50hz_n: {rec.peak_force_50hz_n}"
    assert float(np.max(np.abs(tr.wrench_ft))) < 10.0
    assert float(np.max(np.abs(tr.wrench_jac))) < 10.0


def test_runner_nan_abort_and_consecutive_seated_dwell() -> None:
    """Verify NAN_ABORT short-circuit and consecutive seated_hold_steps reset on bounce."""

    class _StubEnv:
        dt = 0.02

        def __init__(self, seq: list[tuple[bool, bool]]) -> None:
            # Each tuple: (is_inserted, inject_nan)
            self._seq = seq
            self._idx = 0
            self._t = 0.0

        def _make_obs(self, inject_nan: bool = False) -> Observation:
            w = np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0], dtype=np.float64)
            q = np.zeros(7, dtype=np.float64)
            if inject_nan:
                w[2] = float("nan")
            return Observation(
                q=q,
                dq=np.zeros(7),
                tau_measured=np.zeros(7),
                tcp_pos=np.array([0.485, 0.0, 0.06]),
                tcp_quat=np.array([1.0, 0.0, 0.0, 0.0]),
                tcp_vel=np.zeros(6),
                wrench_ft=w,
                wrench_jac=w.copy(),
                nominal_hole_pos=np.array([0.485, 0.0, 0.06]),
                nominal_hole_quat=np.array([1.0, 0.0, 0.0, 0.0]),
                time=self._t,
            )

        def reset(self, offset=None, seed=None) -> Observation:
            self._idx = 0
            self._t = 0.0
            return self._make_obs(False)

        def get_info(self, is_inserted: bool = False) -> dict:
            return {
                "actuation_mode": "torque",
                "insertion_depth": 0.025 if is_inserted else 0.0,
                "lateral_error": 0.0,
                "yaw_error_rad": 0.0,
                "is_inserted": is_inserted,
                "step_peak_contact_force": 1.5,
                "episode_peak_contact_force": 1.5,
            }

        def step(self, cmd: ActionCommand):
            is_ins, inject_nan = self._seq[min(self._idx, len(self._seq) - 1)]
            self._idx += 1
            self._t = round(self._idx * self.dt, 6)
            return self._make_obs(inject_nan), self.get_info(is_ins)

    sc = ScenarioConfig(
        name="stub",
        description="stub",
        workpiece=rod_insert(),
        max_duration_s=0.40,
    )
    p_spec = PolicySpec(name="hold", label="Hold", factory=lambda _w, _s: _MinimalCustomHoldPolicy())
    c_spec = DEFAULT_CONTROLLERS["impedance"]
    runner = BenchmarkRunner(
        policies=[p_spec],
        controllers=[c_spec],
        scenarios=[sc],
        num_episodes=1,
        seated_dwell_steps=3,
        verbose=False,
    )

    # 1) Transient bounce: inserted at steps 1-2, drops out at step 3, re-inserts at steps 4-6.
    seq_bounce = [
        (True, False),
        (True, False),
        (False, False),  # must reset seated_hold_steps!
        (True, False),   # true start of consecutive dwell -> t = 4 * 0.02 = 0.08 s
        (True, False),
        (True, False),   # finishes dwell at step 6 -> t = 0.12 s
        (True, False),
    ]
    rec_ok, _ = runner._run_episode(
        env=_StubEnv(seq_bounce),  # type: ignore[arg-type]
        policy=_MinimalCustomHoldPolicy(),
        scenario=sc,
        policy_spec=p_spec,
        ctrl_spec=c_spec,
        episode_idx=0,
        episode_seed=0,
        offset=(0.0, 0.0, 0.0),
        record_trace=False,
    )
    assert rec_ok.success is True
    assert rec_ok.timed_out is False
    assert rec_ok.docking_time_s == pytest.approx(0.08, abs=1e-6)

    # 2) NaN wrench injected on step 2 -> immediate NAN_ABORT.
    seq_nan = [(False, False), (True, True), (True, False)]
    rec_nan, _ = runner._run_episode(
        env=_StubEnv(seq_nan),  # type: ignore[arg-type]
        policy=_MinimalCustomHoldPolicy(),
        scenario=sc,
        policy_spec=p_spec,
        ctrl_spec=c_spec,
        episode_idx=0,
        episode_seed=0,
        offset=(0.0, 0.0, 0.0),
        record_trace=False,
    )
    assert rec_nan.success is False
    assert rec_nan.timed_out is False
    assert rec_nan.final_state == "NAN_ABORT"


def test_markdown_table_and_report_export(tmp_path: Path) -> None:
    """Verify format_markdown_table and BenchmarkReport.save_markdown output."""
    recs = [
        _make_record(scenario="rod_standard", policy="admittance", controller="diff_ik", success=True, docking_time_s=15.0),
        _make_record(scenario="rod_no_chamfer", policy="spiral", controller="impedance", success=False, docking_time_s=55.0),
    ]
    sums = [compute_summary([recs[0]]), compute_summary([recs[1]])]
    md = format_markdown_table(sums)
    assert "| Scenario | Policy / Controller |" in md
    assert "`rod_standard`" in md
    assert "`rod_no_chamfer`" in md
    assert "N/A" in md

    sc = ScenarioConfig(name="rod_smoke", description="Smoke", workpiece=rod_insert(), max_duration_s=0.10)
    report = BenchmarkRunner(
        policies=[PolicySpec(name="hold", label="Hold", factory=lambda _w, _s: _MinimalCustomHoldPolicy())],
        controllers=[DEFAULT_CONTROLLERS["impedance"]],
        scenarios=[sc],
        num_episodes=1,
        verbose=False,
    ).run()
    dummy_img = tmp_path / "difficulty_ladder.png"
    dummy_img.write_bytes(b"PNG")
    md_path = report.save_markdown(tmp_path / "report.md", image_paths=[dummy_img], seed=42)
    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert "# Phase 4 No-Vision Assembly Benchmark Report" in content
    assert "**Seed:** `42`" in content
    assert "![difficulty_ladder](difficulty_ladder.png)" in content
    assert "`rod_smoke`" in content


def test_runner_rejects_empty_and_duplicate_specs() -> None:
    """BenchmarkRunner and resolve_scenarios must reject empty lists and duplicate names."""
    sc = ScenarioConfig(name="sc1", description="sc1", workpiece=rod_insert())
    sc_dup = ScenarioConfig(name="sc1", description="dup", workpiece=rod_insert())
    p1 = DEFAULT_POLICIES["spiral"]
    c1 = DEFAULT_CONTROLLERS["impedance"]

    with pytest.raises(ValueError, match="policies must not be empty"):
        BenchmarkRunner(policies=[], controllers=[c1], scenarios=[sc])
    with pytest.raises(ValueError, match="Duplicate policies"):
        BenchmarkRunner(policies=[p1, p1], controllers=[c1], scenarios=[sc])
    with pytest.raises(ValueError, match="controllers must not be empty"):
        BenchmarkRunner(policies=[p1], controllers=[], scenarios=[sc])
    with pytest.raises(ValueError, match="Duplicate controllers"):
        BenchmarkRunner(policies=[p1], controllers=[c1, c1], scenarios=[sc])
    with pytest.raises(ValueError, match="scenarios must not be empty"):
        BenchmarkRunner(policies=[p1], controllers=[c1], scenarios=[])
    with pytest.raises(ValueError, match="Duplicate scenarios"):
        BenchmarkRunner(policies=[p1], controllers=[c1], scenarios=[sc, sc_dup])
    with pytest.raises(ValueError, match="Duplicate scenario"):
        resolve_scenarios("rod_standard,rod_standard")


def test_plot_6d_ft_trace_featured_combo_selection(tmp_path: Path) -> None:
    """Verify featured_combo explicitly selects a combo or raises ValueError on unknown key."""
    sc = ScenarioConfig(name="rod_feat", description="feat", workpiece=rod_insert(), max_duration_s=0.16)
    report = BenchmarkRunner(
        policies=[DEFAULT_POLICIES["spiral"], DEFAULT_POLICIES["admittance"]],
        controllers=[DEFAULT_CONTROLLERS["impedance"]],
        scenarios=[sc],
        num_episodes=1,
        verbose=False,
    ).run()
    traces_map = report.traces_for_scenario("rod_feat")
    assert "Spiral · Impedance" in traces_map
    assert "Admittance · Impedance" in traces_map

    out_png = plot_6d_ft_trace(
        traces_map,
        sc,
        report.trace_offsets_mm["rod_feat"],
        tmp_path / "trace_spiral.png",
        featured_combo="Spiral · Impedance",
    )
    assert out_png.exists() and out_png.stat().st_size > 500

    with pytest.raises(ValueError, match="Unknown featured_combo"):
        plot_6d_ft_trace(
            traces_map,
            sc,
            report.trace_offsets_mm["rod_feat"],
            tmp_path / "trace_bad.png",
            featured_combo="Nonexistent · Combo",
        )

