"""The comparison suite: baselines, references and window sizes around the two main experiments."""

from dataclasses import replace

from bandit.export import posterior_snapshot, reward_curves, summarise
from bandit.simulation import ExperimentConfig, ExperimentResult

WINDOWS = (25, 50, 100, 200, 400, 800)


def comparison_configs(stationary: ExperimentConfig, piecewise: ExperimentConfig) -> list[ExperimentConfig]:
    """Every run, cheapest first so that a failure shows up early.

    Around the stationary experiment: a linear and a context-free reward model, the
    upper-confidence-bound rule, and each window size. Around the piecewise-stationary
    one: the same baselines with its window, each window size, no window, and an agent
    that is told the change points.
    """
    if piecewise.window not in WINDOWS:
        raise ValueError(f"the piecewise experiment's window must be one of {WINDOWS}")
    return [
        replace(stationary, name="stationary/gp"),
        replace(stationary, name="stationary/linear", kernel="linear"),
        replace(stationary, name="stationary/ucb", policy="ucb"),
        replace(stationary, name="stationary/constant", kernel="constant"),
        *(replace(stationary, name=f"stationary/window-{window}", window=window) for window in WINDOWS),
        *(replace(piecewise, name=f"piecewise/window-{window}", window=window) for window in WINDOWS),
        replace(piecewise, name="piecewise/linear", kernel="linear"),
        replace(piecewise, name="piecewise/ucb", policy="ucb"),
        replace(piecewise, name="piecewise/constant", kernel="constant"),
        replace(piecewise, name="piecewise/restart", window=None, restart_at_change_points=True),
        replace(piecewise, name="piecewise/no-window", window=None),
    ]


def collect(results: list[ExperimentResult], piecewise_window: int, bin_width: int = 50) -> dict:
    """Summaries of every run, with posterior snapshots and reward curves from the two main ones."""
    by_name = {result.config.name: result for result in results}
    main = ("stationary/gp", f"piecewise/window-{piecewise_window}")
    missing = [name for name in main if name not in by_name]
    if missing:
        raise ValueError(f"results are missing the main runs: {', '.join(missing)}")
    return {
        "reward_curves": reward_curves(by_name[main[1]]),
        "posteriors": {name: posterior_snapshot(by_name[name]) for name in main},
        "runs": [summarise(result, bin_width=bin_width) for result in results],
    }
