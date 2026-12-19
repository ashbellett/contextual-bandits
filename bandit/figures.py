"""SVG figures drawn from docs/results.json, for embedding inline in a web page.

The figures are written by hand, without Matplotlib, so that they are small and
their colours are CSS custom properties: the page they sit in sets the text,
rule and series colours for its light and dark schemes, and the fallback after
each ``var()`` is used when a file is opened on its own. Text has no font
family, so it takes the page's.
"""

import argparse
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

WIDTH = 800
LABEL = 13
SMALL = 11.5
TEXT = "var(--text-color,#111)"
MUTED = "var(--brand-color,#828282)"
RULE = "var(--border-color-01,#e8e8e8)"
SERIES = (
    "var(--series-color-1,#257de0)",
    "var(--series-color-2,#f47230)",
    "var(--series-color-3,#00b894)",
)
DASHES = (None, "6 4", "2 4")
Z95 = 1.959964


@dataclass(frozen=True)
class Axes:
    """A plot area and the data ranges mapped onto it."""

    left: float
    top: float
    width: float
    height: float
    x_range: tuple[float, float]
    y_range: tuple[float, float]

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    def x(self, value: float) -> float:
        low, high = self.x_range
        return self.left + (value - low) / (high - low) * self.width

    def y(self, value: float) -> float:
        low, high = self.y_range
        return self.bottom - (value - low) / (high - low) * self.height

    def points(self, xs, ys) -> list[str]:
        low, high = self.y_range
        return [f"{self.x(x):.1f} {self.y(min(max(y, low), high)):.1f}" for x, y in zip(xs, ys, strict=True)]

    def line(self, xs, ys) -> str:
        return "M" + "L".join(self.points(xs, ys))

    def area(self, xs, lower, upper) -> str:
        return "M" + "L".join(self.points(xs, upper) + self.points(xs, lower)[::-1]) + "Z"

    def steps(self, edges, ys) -> str:
        """A stepped line through bins with the given edges."""
        xs = np.repeat(edges, 2)[1:-1]
        return self.line(xs, np.repeat(ys, 2))

    def step_area(self, edges, lower, upper) -> str:
        xs = np.repeat(edges, 2)[1:-1]
        return self.area(xs, np.repeat(lower, 2), np.repeat(upper, 2))


class Figure:
    def __init__(self, height: float, title: str) -> None:
        self.height = height
        self.title = title
        self.parts: list[str] = []
        self.texts: list[str] = []

    def add(self, markup: str) -> None:
        self.parts.append(markup)

    def text(self, x: float, y: float, content: str, anchor: str = "start", size: float = SMALL) -> None:
        anchor_attribute = "" if anchor == "start" else f' text-anchor="{anchor}"'
        size_attribute = "" if size == SMALL else f' font-size="{size}"'
        self.texts.append(
            f'<text x="{x:.1f}" y="{y:.1f}"{anchor_attribute}{size_attribute}>{escape(content)}</text>'
        )

    def path(self, d: str, colour: str, width: float = 2, dash: str | None = None) -> None:
        dash_attribute = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" style="stroke:{colour}" stroke-width="{width}"{dash_attribute}/>')

    def band(self, d: str, colour: str) -> None:
        self.add(f'<path d="{d}" style="fill:{colour}" fill-opacity="0.2" stroke="none"/>')

    def render(self) -> str:
        """Marks first, then every label in one group on top of them, in the text colour."""
        marks, labels = "\n".join(self.parts), "\n".join(self.texts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height:g}" role="img" '
            f'font-size="{SMALL}" fill="none" stroke-linecap="round" stroke-linejoin="round">\n'
            f"<title>{escape(self.title)}</title>\n{marks}\n"
            f'<g style="fill:{TEXT}">\n{labels}\n</g>\n</svg>\n'
        )


def draw_grid(
    figure: Figure,
    axes: Axes,
    y_ticks,
    x_ticks,
    y_format: str = "{:g}",
    x_format: str = "{:g}",
    y_labels: bool = True,
    x_labels: bool = True,
) -> None:
    """Hairline horizontal gridlines, a baseline and tick labels; no frame and no tick marks."""
    lines = "".join(
        f"M{axes.left:.1f} {axes.y(tick):.1f}H{axes.right:.1f}" for tick in y_ticks if tick != axes.y_range[0]
    )
    if lines:
        figure.path(lines, RULE, width=1)
    figure.path(f"M{axes.left:.1f} {axes.bottom:.1f}H{axes.right:.1f}", MUTED, width=1)
    if y_labels:
        for tick in y_ticks:
            figure.text(axes.left - 8, axes.y(tick) + 4, y_format.format(tick), anchor="end")
    if x_labels:
        for tick in x_ticks:
            figure.text(axes.x(tick), axes.bottom + 17, x_format.format(tick), anchor="middle")


def draw_change_points(figure: Figure, axes: Axes, change_points, label: bool = True) -> None:
    """Dashed reference lines, the first named above the plot."""
    for index, change_point in enumerate(change_points):
        x = axes.x(change_point)
        figure.path(f"M{x:.1f} {axes.top:.1f}V{axes.bottom:.1f}", MUTED, width=1.5, dash="4 4")
        if label and index == 0:
            figure.text(x, axes.top - 9, "Change point", anchor="middle")


def spread(positions: list[float], gap: float, low: float, high: float) -> list[float]:
    """Move label positions apart to at least ``gap``, keeping their order and the given bounds."""
    order = np.argsort(positions)
    placed = [0.0] * len(positions)
    previous = low - gap
    for index in order:
        placed[index] = previous = max(positions[index], previous + gap)
    overflow = previous - high
    if overflow > 0:
        ceiling = high + gap
        for index in order[::-1]:
            placed[index] = ceiling = min(placed[index], ceiling - gap)
    return placed


def run_named(results: dict, name: str) -> dict:
    for run in results["runs"]:
        if run["name"] == name:
            return run
    raise KeyError(f"results have no run named {name!r}")


def reward_curves(results: dict) -> str:
    """Each arm's true mean reward in each regime, with the best arm marked along the context axis."""
    curves = results["reward_curves"]
    grid = np.array(curves["grid"])
    regimes = curves["regimes"]
    horizon = run_named(results, "piecewise/window-200")["horizon"]
    starts = [regime["start"] for regime in regimes] + [horizon]
    left, gap, top, height, strip = 34, 22, 40, 170, 12
    panel = (WIDTH - left - 6 - gap * (len(regimes) - 1)) / len(regimes)
    figure = Figure(top + height + strip + 66, "True mean reward of each arm against context, in each regime")
    for index, regime in enumerate(regimes):
        axes = Axes(left + index * (panel + gap), top, panel, height, (0, 1), (0, 1))
        title = f"Rounds {starts[index]:,} to {starts[index + 1] - 1:,}"
        figure.text(axes.left + panel / 2, 12, title, anchor="middle", size=LABEL)
        draw_grid(figure, axes, (0, 0.5, 1), (0, 0.5, 1), y_labels=index == 0)
        means = np.array(regime["mean_rewards"])
        peaks = [float(grid[np.argmax(curve)]) for curve in means]
        label_xs = spread([axes.x(peak) for peak in peaks], 40, axes.left + 18, axes.right - 18)
        for arm, curve in enumerate(means):
            figure.path(axes.line(grid, curve), SERIES[arm], dash=DASHES[arm])
            figure.text(label_xs[arm], top - 8, f"Arm {arm}", anchor="middle")
        best = np.argmax(means, axis=0)
        edges = np.concatenate([[0], (grid[1:] + grid[:-1]) / 2, [1]])
        breaks = [0, *(np.flatnonzero(np.diff(best)) + 1), len(best)]
        y = axes.bottom + 24
        for start, end in zip(breaks[:-1], breaks[1:], strict=True):
            x0, x1 = axes.x(edges[start]), axes.x(edges[end])
            arm = int(best[start])
            figure.add(
                f'<rect x="{x0:.1f}" y="{y}" width="{x1 - x0:.1f}" height="{strip}" '
                f'style="fill:{SERIES[arm]}" fill-opacity="0.45"/>'
            )
            if x1 - x0 >= 12:
                figure.text((x0 + x1) / 2, y + strip + 13, str(arm), anchor="middle")
        if index == 0:
            figure.text(axes.left - 8, y + strip - 2, "Best", anchor="end")
    figure.text(
        left + (WIDTH - left - 6) / 2, top + height + strip + 60, "Context", anchor="middle", size=LABEL
    )
    figure.text(0, 12, "Mean reward")
    return figure.render()


def posterior(results: dict, name: str) -> str:
    """Each arm's final posterior in one replication, with its observations and the true curve."""
    snapshot = results["posteriors"][name]
    grid = np.array(snapshot["grid"])
    left, top, height, gap = 34, 34, 150, 34
    arms = snapshot["arms"]
    figure = Figure(
        top + 18 + len(arms) * (height + gap) + 12,
        "Posterior of each arm's mean reward after the last round of one replication",
    )
    legend = [
        (
            "True mean reward",
            f'<path d="M0 -4h22" style="stroke:{TEXT}" stroke-width="1.5" stroke-dasharray="5 4"/>',
        ),
        ("Posterior mean", f'<path d="M0 -4h22" style="stroke:{TEXT}" stroke-width="2"/>'),
        (
            "95% credible band",
            f'<rect y="-10" width="22" height="12" style="fill:{TEXT}" fill-opacity="0.2"/>',
        ),
        ("Observed reward", f'<path d="M5 -4h0M11 -6h0M17 -3h0" style="stroke:{TEXT}" stroke-width="3.6"/>'),
    ]
    x = left
    for label, sample in legend:
        figure.add(f'<g transform="translate({x} 14)">{sample}</g>')
        figure.text(x + 28, 14, label)
        x += 28 + 7 * len(label) + 22
    for arm, state in enumerate(arms):
        axes = Axes(left, top + 18 + arm * (height + gap), WIDTH - left - 12, height, (0, 1), (-0.25, 1.25))
        last = arm == len(arms) - 1
        draw_grid(figure, axes, (0, 0.5, 1), (0, 0.25, 0.5, 0.75, 1), x_labels=last)
        figure.text(axes.left, axes.top - 8, f"Arm {arm}, {len(state['contexts'])} observations", size=LABEL)
        mean, std = np.array(state["posterior_mean"]), np.array(state["posterior_std"])
        figure.band(axes.area(grid, mean - Z95 * std, mean + Z95 * std), SERIES[arm])
        dots = "".join(f"M{point}h0" for point in axes.points(state["contexts"], state["rewards"]))
        if dots:
            figure.add(
                f'<path d="{dots}" style="stroke:{SERIES[arm]}" stroke-width="3.6" stroke-opacity="0.4"/>'
            )
        figure.path(axes.line(grid, mean), SERIES[arm])
        figure.path(axes.line(grid, snapshot["true_mean_rewards"][arm]), TEXT, width=1.5, dash="5 4")
        if last:
            figure.text(axes.left + axes.width / 2, axes.bottom + 38, "Context", anchor="middle", size=LABEL)
    return figure.render()


def cumulative_regret(
    results: dict,
    series: list[tuple[str, str, str, str | None]],
    y_ticks,
    title: str,
    uniform_policy: bool = False,
) -> str:
    """Mean cumulative regret of several runs, each named at the end of its line.

    ``series`` lists (run name, label, colour, dash pattern); the first is drawn last, on top.
    ``uniform_policy`` adds the expected regret of pulling arms uniformly at random, which
    is a straight line when the reward curves never change.
    """
    runs = [run_named(results, name) for name, *_ in series]
    horizon = runs[0]["horizon"]
    axes = Axes(40, 28, WIDTH - 40 - 178, 250, (0, horizon), (0, y_ticks[-1]))
    figure = Figure(axes.bottom + 46, title)
    draw_grid(
        figure,
        axes,
        y_ticks,
        range(0, horizon + 1, horizon // 4 if horizon <= 1000 else 500),
        x_format="{:,}",
    )
    figure.text(0, 12, "Cumulative regret")
    figure.text(axes.left + axes.width / 2, axes.bottom + 38, "Round", anchor="middle", size=LABEL)
    draw_change_points(figure, axes, runs[0]["change_points"])
    ends, labels = [], []
    if uniform_policy:
        if runs[0]["change_points"]:
            raise ValueError("the uniform policy's regret is only a straight line without change points")
        expected = runs[0]["uniform_policy_regret"]
        figure.path(axes.line((0, horizon), (0, expected)), MUTED, width=1.5, dash="4 4")
        ends.append(axes.y(expected))
        labels.append(("Uniformly random", f"{expected:.0f} expected"))
    for run, (_, label, colour, dash) in reversed(list(zip(runs, series, strict=True))):
        curve = run["cumulative_regret"]
        rounds = [0, *curve["rounds"]]
        mean = np.array([0, *curve["mean"]])
        half_width = np.array([0, *curve["half_width"]])
        figure.band(axes.area(rounds, mean - half_width, mean + half_width), colour)
        figure.path(axes.line(rounds, mean), colour, dash=dash)
        final = run["final_regret"]
        ends.append(axes.y(min(mean[-1], y_ticks[-1])))
        labels.append((label, f"{final['mean']:.1f} ± {final['half_width']:.1f}"))
    label_ys = spread(ends, 34, axes.top + 4, axes.bottom - 24)
    for (label, value), y in zip(labels, label_ys, strict=True):
        figure.text(axes.right + 8, y + 2, label, size=LABEL)
        figure.text(axes.right + 8, y + 17, value)
    return figure.render()


def regret_per_round(results: dict, names: list[tuple[str, str]], y_ticks) -> str:
    """Regret per round over time, one small panel per run, on a shared scale."""
    left, top, height, gap = 40, 30, 84, 30
    figure = Figure(
        top + len(names) * (height + gap) + 20, "Regret per round over time for several window sizes"
    )
    figure.text(0, top - 9, "Regret per round, in bins of 50 rounds")
    for index, (name, label) in enumerate(names):
        run = run_named(results, name)
        binned = run["regret_per_round"]
        edges = np.arange(0, run["horizon"] + 1, binned["bin_width"])
        mean, half_width = np.array(binned["mean"]), np.array(binned["half_width"])
        axes = Axes(
            left,
            top + index * (height + gap),
            WIDTH - left - 18,
            height,
            (0, run["horizon"]),
            (0, y_ticks[-1]),
        )
        last = index == len(names) - 1
        draw_grid(figure, axes, y_ticks, range(0, run["horizon"] + 1, 500), x_labels=last, x_format="{:,}")
        draw_change_points(figure, axes, run["change_points"], label=index == 0)
        figure.band(axes.step_area(edges, mean - half_width, mean + half_width), SERIES[0])
        figure.path(axes.steps(edges, mean), SERIES[0])
        average = run["final_regret"]["mean"] / run["horizon"]
        figure.text(
            axes.right, axes.top - 9, f"{label}, {average:.3f} a round on average", anchor="end", size=LABEL
        )
        if last:
            figure.text(axes.left + axes.width / 2, axes.bottom + 38, "Round", anchor="middle", size=LABEL)
    return figure.render()


def window_sweep(results: dict, panels: list[tuple[str, str, tuple]], windows: list[int | None]) -> str:
    """Final cumulative regret against window size, one panel per environment."""
    left, gap, top, height = 40, 44, 44, 220
    width = (WIDTH - left - 6 - gap * (len(panels) - 1)) / len(panels)
    figure = Figure(top + height + 50, "Cumulative regret at the end of a run against the size of the window")
    for index, (prefix, title, y_ticks) in enumerate(panels):
        axes = Axes(
            left + index * (width + gap), top, width, height, (-0.6, len(windows) - 0.4), (0, y_ticks[-1])
        )
        draw_grid(figure, axes, y_ticks, ())
        figure.text(axes.left, 14, title, size=LABEL)
        figure.text(axes.left - 32, top - 10, "Cumulative regret")
        points = []
        for position, window in enumerate(windows):
            name = (
                f"{prefix}/window-{window}"
                if window
                else f"{prefix}/{'gp' if prefix == 'stationary' else 'no-window'}"
            )
            final = run_named(results, name)["final_regret"]
            x, y = axes.x(position), axes.y(final["mean"])
            low, high = (
                axes.y(final["mean"] - final["half_width"]),
                axes.y(final["mean"] + final["half_width"]),
            )
            figure.path(f"M{x:.1f} {low:.1f}V{high:.1f}", SERIES[0], width=1.5)
            figure.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" style="fill:{SERIES[0]}"/>')
            figure.text(x, high - 8, f"{final['mean']:.0f}", anchor="middle")
            figure.text(x, axes.bottom + 17, str(window) if window else "None", anchor="middle")
            if window:
                points.append(f"{x:.1f} {y:.1f}")
        joined = "L".join(points)
        figure.add(f'<path d="M{joined}" style="stroke:{SERIES[0]}" stroke-width="1" stroke-opacity="0.5"/>')
        figure.text(
            axes.left + axes.width / 2, axes.bottom + 40, "Window, in rounds", anchor="middle", size=LABEL
        )
    return figure.render()


def all_figures(results: dict) -> dict[str, str]:
    agent = SERIES[0]
    return {
        "reward-curves": reward_curves(results),
        "stationary-posterior": posterior(results, "stationary/gp"),
        "piecewise-posterior": posterior(results, "piecewise/window-200"),
        "stationary-regret": cumulative_regret(
            results,
            [
                ("stationary/gp", "GP Thompson sampling", agent, None),
                ("stationary/linear", "Linear model", TEXT, None),
                ("stationary/constant", "No context", TEXT, "2 4"),
            ],
            (0, 100, 200, 300),
            "Cumulative regret over 1,000 rounds with fixed reward curves, for three reward models",
            uniform_policy=True,
        ),
        "stationary-regret-rules": cumulative_regret(
            results,
            [
                ("stationary/gp", "Thompson sampling", agent, None),
                ("stationary/ucb", "Upper confidence bound", TEXT, "6 4"),
            ],
            (0, 5, 10, 15, 20),
            "Cumulative regret over 1,000 rounds with fixed reward curves, for two decision rules",
        ),
        "piecewise-regret": cumulative_regret(
            results,
            [
                ("piecewise/window-200", "Window of 200 rounds", agent, None),
                ("piecewise/no-window", "No window", TEXT, None),
                ("piecewise/restart", "Told the change points", TEXT, "6 4"),
            ],
            (0, 100, 200, 300, 400, 500),
            "Cumulative regret over 3,000 rounds with two change points, with and without a sliding window",
        ),
        "window-regret-per-round": regret_per_round(
            results,
            [
                ("piecewise/window-50", "Window of 50 rounds"),
                ("piecewise/window-200", "Window of 200 rounds"),
                ("piecewise/window-800", "Window of 800 rounds"),
                ("piecewise/no-window", "No window"),
            ],
            (0, 0.25, 0.5),
        ),
        "window-sweep": window_sweep(
            results,
            [
                ("piecewise", "Curves change twice, 3,000 rounds", (0, 100, 200, 300, 400, 500)),
                ("stationary", "Curves never change, 1,000 rounds", (0, 50, 100, 150)),
            ],
            [25, 50, 100, 200, 400, 800, None],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("docs/results.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text(encoding="utf-8"))
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name, svg in all_figures(results).items():
        path = arguments.output / f"{name}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"{path}: {len(svg) / 1000:.1f} kB")


if __name__ == "__main__":
    main()
