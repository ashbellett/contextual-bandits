# Contextual bandits with Gaussian-process rewards

Thompson sampling for a contextual bandit where each arm's reward is an unknown smooth function of a
one-dimensional context, modelled with one Gaussian process per arm. A sliding window over recent rounds lets
the agent recover when the reward functions change at unannounced change points.

* **Method and assumptions:** [`docs/methodology.md`](docs/methodology.md)
* **Results:** [`docs/report.html`](docs/report.html), a self-contained page with inline SVG figures that
  can be copied into a website as it is
* **Comparisons:** [`docs/results.json`](docs/results.json) and [`docs/figures`](docs/figures), the agent
  against baselines, without a window and across window sizes

## Usage

```bash
pip install -e ".[dev]"
```

```bash
python run.py
```

`run.py` runs the stationary and piecewise-stationary experiments (30 replications each, in parallel) and
writes `docs/report.html`. Use `--replications 4` for a quick run, `--workers N` to limit the number of
processes and `--output PATH` to write the report elsewhere.

```bash
python compare.py
```

`compare.py` runs the comparison suite around those two experiments (21 runs of 30 replications, about seven
minutes on 14 cores) and writes `docs/results.json`: a linear and a context-free reward model, the
upper-confidence-bound rule, an agent that is told the change points, no window, and six window sizes. It
takes the same `--replications`, `--workers` and `--output` options.

```bash
python -m bandit.figures
```

`bandit.figures` draws `docs/figures/*.svg` from `docs/results.json`.

```bash
pytest
```

## Layout

| Module | Responsibility |
|---|---|
| `bandit/environment.py` | Reward curves, change points, noisy rewards |
| `bandit/gaussian_process.py` | GP posterior over one arm's mean reward, with hyperparameters learned by maximum likelihood |
| `bandit/agent.py` | Thompson sampling over the per-arm GPs, with an optional sliding window; the upper-confidence-bound baseline |
| `bandit/simulation.py` | Experiment configuration, replications and summary statistics |
| `bandit/comparison.py` | The runs in the comparison suite |
| `bandit/export.py` | Results as plain data for `docs/results.json` |
| `bandit/figures.py` | SVG figures drawn from `docs/results.json` without Matplotlib |
| `bandit/plotting.py` | Matplotlib figures |
| `bandit/report.py`, `bandit/report_template.html` | HTML report |

## Embedding the report

All report styles are scoped to `.cb-report`. To embed the report in another page, copy the
`<style id="cb-report-styles">` block and the `<article class="cb-report">` element; the
`standalone-page` styles only set the page background when the file is opened on its own. Dark mode
follows the reader's system setting, or a `data-theme="dark"`/`"light"` attribute on the root element.

## Embedding the comparison figures

The figures in `docs/figures` are small hand-written SVGs with no styles or fonts of their own. Each colour
is a CSS custom property with a fallback, for example `var(--series-color-1,#257de0)`, so a page that defines
`--text-color`, `--brand-color`, `--border-color-01` and `--series-color-1` to `--series-color-3` sets their
light and dark colours, and a file opened on its own uses the fallbacks. Text takes the page's font.
