import json

import numpy as np
import pytest

from bandit.export import (
    context_free_regret_per_round,
    mean_and_half_width,
    posterior_snapshot,
    reward_curves,
    summarise,
)
from bandit.simulation import ExperimentConfig, ExperimentResult, run_replication

CONFIG = ExperimentConfig(
    name="test", horizon=60, change_points=(30,), window=20, replications=3, grid_size=25
)


@pytest.fixture(scope="module")
def result():
    seeds = np.random.SeedSequence(CONFIG.seed).spawn(CONFIG.replications)
    return ExperimentResult(CONFIG, [run_replication(CONFIG, seed) for seed in seeds])


def test_interval_is_the_normal_approximation_for_the_mean():
    mean, half_width = mean_and_half_width(np.array([1.0, 2.0, 3.0, 4.0]))
    assert mean == pytest.approx(2.5)
    assert half_width == pytest.approx(1.959964 * np.std([1, 2, 3, 4], ddof=1) / 2)


def test_interval_needs_two_replications():
    with pytest.raises(ValueError, match="at least two"):
        mean_and_half_width(np.array([1.0]))


def test_summary_is_consistent_with_the_result(result):
    summary = summarise(result, curve_step=10, bin_width=10)
    assert summary["final_regret"]["mean"] == pytest.approx(result.cumulative_regret[:, -1].mean(), abs=1e-4)
    assert summary["cumulative_regret"]["rounds"] == [10, 20, 30, 40, 50, 60]
    assert summary["cumulative_regret"]["mean"][-1] == summary["final_regret"]["mean"]
    assert len(summary["final_regret_by_replication"]) == CONFIG.replications
    assert len(summary["regret_per_round"]["mean"]) == 6
    assert [(regime["start"], regime["end"]) for regime in summary["regret_by_regime"]] == [(0, 30), (30, 60)]
    by_regime = sum(regime["mean"] for regime in summary["regret_by_regime"])
    assert by_regime == pytest.approx(summary["final_regret"]["mean"], abs=1e-3)
    binned = np.array(summary["regret_per_round"]["mean"])
    assert binned.sum() * 10 == pytest.approx(summary["final_regret"]["mean"], abs=1e-2)
    json.dumps(summary)


def test_summary_rejects_bins_that_do_not_divide_the_horizon(result):
    with pytest.raises(ValueError, match="multiple of the bin width"):
        summarise(result, bin_width=7)


def test_context_free_policy_is_no_worse_than_uniform_and_no_better_than_optimal(result):
    floors = context_free_regret_per_round(result)
    environment, grid = CONFIG.environment, CONFIG.grid
    assert len(floors) == 2
    for floor, start in zip(floors, (0, 30), strict=True):
        means = environment.mean_rewards(grid, start)
        uniform = np.mean(means.max(axis=1) - means.mean(axis=1))
        assert 0 < floor <= uniform


def test_snapshot_and_curves_cover_every_arm_and_regime(result):
    snapshot = posterior_snapshot(result)
    assert len(snapshot["arms"]) == CONFIG.n_arms
    assert len(snapshot["arms"][0]["posterior_mean"]) == CONFIG.grid_size
    assert np.shape(snapshot["true_mean_rewards"]) == (CONFIG.n_arms, CONFIG.grid_size)
    curves = reward_curves(result)
    assert [regime["start"] for regime in curves["regimes"]] == [0, 30]
    assert np.shape(curves["regimes"][1]["mean_rewards"]) == (CONFIG.n_arms, CONFIG.grid_size)
