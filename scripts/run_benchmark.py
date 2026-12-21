"""Phase 4 unified multi-algorithm benchmark & difficulty-ladder CLI.

Runs fixed-seed paired comparisons across ``scenarios x policies x controllers``,
prints a grouped monospace summary table, exports ``summary.csv`` and
``episodes.csv``, and generates ``difficulty_ladder.png`` plus representative
6D F/T diagnostic trace figures.

Examples:
    # Full 7-scenario difficulty ladder (default 6 episodes / cell)
    uv run python scripts/run_benchmark.py --episodes 6

    # Quick 4-scenario subset
    uv run python scripts/run_benchmark.py --scenarios quick --episodes 4

    # Custom scenario / policy / controller subset
    uv run python scripts/run_benchmark.py --scenarios rod_standard,rect_peg_aligned --policies admittance --controllers impedance,diff_ik
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from eval import (
    DEFAULT_CONTROLLERS,
    DEFAULT_POLICIES,
    BenchmarkRunner,
    ControllerSpec,
    PolicySpec,
    format_summary_table,
    plot_6d_ft_trace,
    plot_difficulty_ladder,
    resolve_scenarios,
)

REPRESENTATIVE_TRACE_SCENARIOS: tuple[str, ...] = (
    "rod_standard",
    "rect_peg_aligned",
)


def _parse_registry_list(
    raw: str,
    registry: dict[str, PolicySpec] | dict[str, ControllerSpec],
    kind: str,
) -> list:
    names = [p.strip() for p in raw.split(",") if p.strip()]
    if not names:
        raise ValueError(f"--{kind} must not be empty.")
    missing = [n for n in names if n not in registry]
    if missing:
        valid = ", ".join(registry.keys())
        raise ValueError(f"Unknown {kind}: {missing}. Available: {valid}")
    seen: set[str] = set()
    dups = [n for n in names if (n in seen or seen.add(n))]
    if dups:
        raise ValueError(f"Duplicate {kind} name(s): {sorted(set(dups))}")
    return [registry[n] for n in names]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4 multi-algorithm assembly benchmark & difficulty ladder."
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="ladder",
        help=(
            'Scenario preset ("ladder" = all 7 scenarios, "quick" = 4 core scenarios) '
            "or comma-separated scenario names (default: ladder)."
        ),
    )
    parser.add_argument(
        "--policies",
        type=str,
        default="spiral,admittance",
        help="Comma-separated policy names (default: spiral,admittance).",
    )
    parser.add_argument(
        "--controllers",
        type=str,
        default="impedance,diff_ik",
        help="Comma-separated controller names (default: impedance,diff_ik).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=6,
        help="Number of fixed-seed random offset episodes per (scenario, policy, controller) cell (default: 6).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master RNG seed for identical paired offsets and sensor noise realizations (default: 42).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "benchmark",
        help="Output directory for CSVs and diagnostic PNG figures (default: outputs/benchmark).",
    )
    args = parser.parse_args()

    scenarios = resolve_scenarios(args.scenarios)
    policies: list[PolicySpec] = _parse_registry_list(args.policies, DEFAULT_POLICIES, "policies")
    controllers: list[ControllerSpec] = _parse_registry_list(
        args.controllers, DEFAULT_CONTROLLERS, "controllers"
    )

    t0 = time.perf_counter()
    print(
        f"Phase 4 Benchmark: {len(scenarios)} scenario(s) x {len(policies)} policy(ies) x "
        f"{len(controllers)} controller(s) x {args.episodes} episodes (seed={args.seed})"
    )

    runner = BenchmarkRunner(
        policies=policies,
        controllers=controllers,
        scenarios=scenarios,
        num_episodes=args.episodes,
        seed=args.seed,
        verbose=True,
    )
    report = runner.run()

    print("\n" + format_summary_table(report.summaries))

    out_dir = Path(args.out_dir)
    ep_csv, sum_csv = report.save_csvs(out_dir)
    ladder_png = plot_difficulty_ladder(report, out_dir / "difficulty_ladder.png")

    scenario_names = [sc.name for sc in report.scenarios]
    trace_targets = [name for name in REPRESENTATIVE_TRACE_SCENARIOS if name in scenario_names]
    if not trace_targets and scenario_names:
        trace_targets = [scenario_names[0]]

    trace_pngs: list[Path] = []
    for sc_name in trace_targets:
        sc = report.get_scenario(sc_name)
        traces_map = report.traces_for_scenario(sc_name)
        if not traces_map:
            continue
        off_mm = report.trace_offsets_mm[sc_name]
        trace_path = plot_6d_ft_trace(
            traces_by_combo=traces_map,
            scenario=sc,
            offset_mm=off_mm,
            out_path=out_dir / f"ft_trace_{sc_name}.png",
        )
        trace_pngs.append(trace_path)

    report_md = report.save_markdown(
        out_dir / "report.md",
        image_paths=[ladder_png, *trace_pngs],
        seed=args.seed,
    )

    elapsed = time.perf_counter() - t0
    print(f"\nBenchmark completed in {elapsed:.1f} s.")
    print(f"  Summary CSV  : {sum_csv}")
    print(f"  Episodes CSV : {ep_csv}")
    print(f"  Markdown Rpt : {report_md}")
    print(f"  Ladder Plot  : {ladder_png}")
    for p in trace_pngs:
        print(f"  6D F/T Trace : {p}")


if __name__ == "__main__":
    main()
