"""Summaries of experiment results as plain data, for tables and figures outside this package."""

import numpy as np
from scipy.stats import norm

from bandit.simulation import ExperimentResult

CONFIDENCE = 0.95


def mean_and_half_width(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over replications (axis 0) and the half-width of its normal-approximation interval."""
    samples = np.asarray(samples, dtype=float)
    if len(samples) < 2:
        raise ValueError("an interval for the mean needs at least two replications")
    half_width = norm.ppf((1 + CONFIDENCE) / 2) * samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    return samples.mean(axis=0), half_width


def context_free_regret_per_round(result: ExperimentResult) -> list[float]:
    """Per regime, the regret per round of the best policy that ignores the context."""
    environment, grid = result.config.environment, result.config.grid
    floors = []
    for start in [0, *result.config.change_points]:
        means = environment.mean_rewards(grid, start)
        floors.append(float(np.mean(means.max(axis=1)) - means.mean(axis=0).max()))
    return floors


def summarise(result: ExperimentResult, curve_step: int = 10, bin_width: int = 50) -> dict:
    """Headline statistics and downsampled regret curves for one experiment."""
    config = result.config
    if config.horizon % bin_width:
        raise ValueError(f"horizon {config.horizon} is not a multiple of the bin width {bin_width}")
    regret = np.array([replication.regret for replication in result.replications])
    cumulative_mean, cumulative_half_width = mean_and_half_width(result.cumulative_regret)
    final_mean, final_half_width = mean_and_half_width(result.cumulative_regret[:, -1])
    rounds = np.arange(curve_step, config.horizon + 1, curve_step)

    binned = regret.reshape(len(regret), -1, bin_width).mean(axis=2)
    binned_mean, binned_half_width = mean_and_half_width(binned)

    edges = [0, *config.change_points, config.horizon]
    regimes = []
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        mean, half_width = mean_and_half_width(regret[:, start:end].sum(axis=1))
        regimes.append({"start": start, "end": end, "mean": _round(mean), "half_width": _round(half_width)})

    return {
        "name": config.name,
        "kernel": config.kernel,
        "policy": config.policy,
        "window": config.window,
        "restart_at_change_points": config.restart_at_change_points,
        "horizon": config.horizon,
        "change_points": list(config.change_points),
        "replications": config.replications,
        "final_regret": {"mean": _round(final_mean), "half_width": _round(final_half_width)},
        "final_regret_by_replication": _round(result.cumulative_regret[:, -1]),
        "regret_by_regime": regimes,
        "uniform_policy_regret": _round(result.uniform_policy_cumulative_regret[-1]),
        "context_free_regret_per_round": _round(context_free_regret_per_round(result)),
        "best_arm_accuracy": _round(result.best_arm_accuracy),
        "cumulative_regret": {
            "rounds": rounds.tolist(),
            "mean": _round(cumulative_mean[rounds - 1]),
            "half_width": _round(cumulative_half_width[rounds - 1]),
        },
        "regret_per_round": {
            "bin_width": bin_width,
            "mean": _round(binned_mean),
            "half_width": _round(binned_half_width),
        },
    }


def posterior_snapshot(result: ExperimentResult, replication: int = 0) -> dict:
    """Each arm's final posterior in one replication, with the observations behind it."""
    return {
        "replication": replication,
        "grid": _round(result.config.grid),
        "true_mean_rewards": _round(result.true_mean_rewards.T),
        "arms": [
            {
                "contexts": _round(arm.contexts),
                "rewards": _round(arm.rewards),
                "posterior_mean": _round(arm.posterior_mean),
                "posterior_std": _round(arm.posterior_std),
            }
            for arm in result.replications[replication].arms
        ],
    }


def reward_curves(result: ExperimentResult) -> dict:
    """True mean-reward curves of every arm in every regime, on the experiment's context grid."""
    environment, grid = result.config.environment, result.config.grid
    return {
        "grid": _round(grid),
        "regimes": [
            {"start": start, "mean_rewards": _round(environment.mean_rewards(grid, start).T)}
            for start in [0, *result.config.change_points]
        ],
    }


def _round(values, digits: int = 4):
    return np.round(values, digits).tolist()
