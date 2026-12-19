import numpy as np
import pytest

from bandit.agent import GPThompsonSampling, GPUpperConfidenceBound
from bandit.gaussian_process import constant_kernel


def test_sliding_window_keeps_only_recent_rounds():
    agent = GPThompsonSampling(n_arms=1, rng=np.random.default_rng(0), window=5)
    for t in range(10):
        agent.update(0, context=t / 10, reward=1.0, t=t)
    window = agent.window_slice(0, t=10)
    assert agent.histories[0].times[window] == [5, 6, 7, 8, 9]


def test_arm_reverts_to_prior_once_its_window_is_empty():
    agent = GPThompsonSampling(n_arms=1, rng=np.random.default_rng(0), window=5)
    for t in range(3):
        agent.update(0, context=0.5, reward=1.0, t=t)
    recent_mean, recent_std = agent.posterior(0, np.array([0.5]), t=3)
    stale_mean, stale_std = agent.posterior(0, np.array([0.5]), t=100)
    assert recent_mean[0] > 0.8
    assert stale_mean[0] == 0.5
    assert stale_std[0] > recent_std[0]


def test_thompson_samples_vary_between_calls():
    agent = GPThompsonSampling(n_arms=1, rng=np.random.default_rng(0))
    samples = {agent.sample_mean_reward(0, 0.5, t=0) for _ in range(5)}
    assert len(samples) == 5


def test_selects_arm_that_is_clearly_better():
    agent = GPThompsonSampling(n_arms=2, rng=np.random.default_rng(0))
    for t, context in enumerate(np.linspace(0, 1, 30)):
        agent.update(0, context, 0.1, 2 * t)
        agent.update(1, context, 0.9, 2 * t + 1)
    choices = [agent.select_arm(context, t=60) for context in np.linspace(0, 1, 20)]
    assert choices == [1] * 20


def test_restart_discards_everything_before_it():
    agent = GPThompsonSampling(n_arms=1, rng=np.random.default_rng(0), restarts=(4, 8))
    for t in range(10):
        agent.update(0, context=t / 10, reward=1.0, t=t)
    times = agent.histories[0].times
    assert times[agent.window_slice(0, t=4)] == []
    assert times[agent.window_slice(0, t=3)] == [0, 1, 2]
    assert times[agent.window_slice(0, t=7)] == [4, 5, 6]
    assert times[agent.window_slice(0, t=10)] == [8, 9]


def test_restart_and_window_keep_the_shorter_history():
    agent = GPThompsonSampling(n_arms=1, rng=np.random.default_rng(0), window=3, restarts=(4,))
    for t in range(10):
        agent.update(0, context=t / 10, reward=1.0, t=t)
    times = agent.histories[0].times
    assert times[agent.window_slice(0, t=5)] == [4]
    assert times[agent.window_slice(0, t=10)] == [7, 8, 9]


@pytest.mark.parametrize("keywords", [{"window": 0}, {"restarts": (8, 4)}])
def test_invalid_forgetting_settings_are_rejected(keywords):
    with pytest.raises(ValueError):
        GPThompsonSampling(n_arms=1, rng=np.random.default_rng(0), **keywords)


def test_kernel_is_built_once_per_arm():
    agent = GPThompsonSampling(n_arms=2, rng=np.random.default_rng(0), kernel=constant_kernel)
    assert agent.models[0].kernel is not agent.models[1].kernel
    agent.update(0, context=0.1, reward=0.9, t=0)
    near, _ = agent.posterior(0, np.array([0.1]), t=1)
    far, _ = agent.posterior(0, np.array([0.9]), t=1)
    assert near[0] == pytest.approx(far[0])


def test_upper_confidence_bound_prefers_the_uncertain_arm_and_is_deterministic():
    agent = GPUpperConfidenceBound(n_arms=2, rng=np.random.default_rng(0), width=2.0)
    for t, context in enumerate(np.linspace(0, 1, 30)):
        agent.update(0, context, 0.6, t)
    assert {agent.select_arm(0.5, t=30) for _ in range(5)} == {1}
    assert GPUpperConfidenceBound(n_arms=2, rng=np.random.default_rng(0), width=0.0).select_arm(0.5, 0) == 0


def test_upper_confidence_bound_rejects_a_negative_width():
    with pytest.raises(ValueError):
        GPUpperConfidenceBound(n_arms=2, rng=np.random.default_rng(0), width=-1.0)
