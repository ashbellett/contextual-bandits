import math
import re
from dataclasses import replace
from xml.etree import ElementTree

import numpy as np
import pytest

from bandit.comparison import WINDOWS, collect, comparison_configs
from bandit.figures import WIDTH, Axes, all_figures, run_named, spread
from bandit.simulation import ExperimentConfig, ExperimentResult, run_replication

STATIONARY = ExperimentConfig(name="stationary", horizon=100, replications=2, grid_size=25)
PIECEWISE = replace(STATIONARY, name="piecewise", change_points=(50,), window=200)


def run_sequentially(config: ExperimentConfig) -> ExperimentResult:
    seeds = np.random.SeedSequence(config.seed).spawn(config.replications)
    return ExperimentResult(config, [run_replication(config, seed) for seed in seeds])


@pytest.fixture(scope="module")
def results():
    return collect([run_sequentially(config) for config in comparison_configs(STATIONARY, PIECEWISE)], 200)


def test_suite_covers_baselines_references_and_every_window():
    names = [config.name for config in comparison_configs(STATIONARY, PIECEWISE)]
    assert len(names) == len(set(names))
    for environment in ("stationary", "piecewise"):
        for variant in ("linear", "constant", "ucb", *(f"window-{window}" for window in WINDOWS)):
            assert f"{environment}/{variant}" in names
    assert {"stationary/gp", "piecewise/no-window", "piecewise/restart"} <= set(names)


def test_suite_rejects_a_main_window_outside_the_sweep():
    with pytest.raises(ValueError, match="must be one of"):
        comparison_configs(STATIONARY, replace(PIECEWISE, window=30))


def test_collect_needs_the_main_runs():
    with pytest.raises(ValueError, match="missing the main runs"):
        collect([run_sequentially(replace(STATIONARY, name="stationary/linear", kernel="linear"))], 200)


def test_every_figure_is_well_formed_and_finite(results):
    figures = all_figures(results)
    assert len(figures) == 8
    for name, svg in figures.items():
        root = ElementTree.fromstring(svg)
        assert root.get("viewBox").startswith(f"0 0 {WIDTH} "), name
        assert root.get("role") == "img"
        assert root.find("{http://www.w3.org/2000/svg}title").text
        assert "nan" not in svg.lower() and "inf" not in re.sub(r"<title>.*?</title>", "", svg), name
        assert "<style" not in svg and "font-family" not in svg, name


def test_figures_name_what_they_draw(results):
    figures = all_figures(results)
    assert "No window" in figures["piecewise-regret"]
    assert "Uniformly random" in figures["stationary-regret"]
    assert figures["reward-curves"].count("Rounds ") == 2
    assert figures["window-sweep"].count(">None<") == 2


def test_run_lookup_fails_loudly(results):
    with pytest.raises(KeyError, match="no run named"):
        run_named(results, "stationary/missing")


def test_axes_map_ranges_onto_the_plot_area_and_clip_to_it():
    axes = Axes(10, 20, 100, 50, (0, 10), (0, 1))
    assert (axes.x(0), axes.x(10), axes.y(0), axes.y(1)) == (10, 110, 70, 20)
    assert axes.line([0, 10], [-1, 2]) == "M10.0 70.0L110.0 20.0"
    assert axes.steps([0, 5, 10], [0, 1]) == "M10.0 70.0L60.0 70.0L60.0 20.0L110.0 20.0"


@pytest.mark.parametrize(
    ("positions", "expected"),
    [
        ([10, 50, 90], [10, 50, 90]),
        ([50, 52, 10], [50, 60, 10]),
        ([95, 96], [90, 100]),
        ([96, 95], [100, 90]),
    ],
)
def test_labels_are_spread_in_order_and_within_bounds(positions, expected):
    placed = spread(positions, gap=10, low=0, high=100)
    assert placed == expected
    assert all(math.isfinite(value) for value in placed)
