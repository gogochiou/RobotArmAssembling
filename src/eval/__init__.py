"""Phase 4 unified multi-algorithm benchmark & diagnostic visualization package."""

from eval.metrics import (
    EpisodeRecord,
    EpisodeTrace,
    ScenarioSummary,
    compute_summary,
    export_episodes_csv,
    export_summary_csv,
    format_markdown_table,
    format_summary_table,
)
from eval.plotter import plot_6d_ft_trace, plot_difficulty_ladder
from eval.runner import (
    DEFAULT_CONTROLLERS,
    DEFAULT_POLICIES,
    QUICK_SCENARIO_NAMES,
    BenchmarkReport,
    BenchmarkRunner,
    ControllerSpec,
    PolicySpec,
    ScenarioConfig,
    generate_offsets,
    make_6dof_ladder,
    make_difficulty_ladder,
    resolve_scenarios,
    select_representative_episode,
)

__all__ = [
    "BenchmarkReport",
    "BenchmarkRunner",
    "ControllerSpec",
    "DEFAULT_CONTROLLERS",
    "DEFAULT_POLICIES",
    "EpisodeRecord",
    "EpisodeTrace",
    "PolicySpec",
    "QUICK_SCENARIO_NAMES",
    "ScenarioConfig",
    "ScenarioSummary",
    "compute_summary",
    "export_episodes_csv",
    "export_summary_csv",
    "format_markdown_table",
    "format_summary_table",
    "generate_offsets",
    "make_6dof_ladder",
    "make_difficulty_ladder",
    "plot_6d_ft_trace",
    "plot_difficulty_ladder",
    "resolve_scenarios",
    "select_representative_episode",
]
