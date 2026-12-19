"""Compare GP Thompson sampling with baselines and across window sizes; write docs/results.json."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from bandit.comparison import collect, comparison_configs
from bandit.simulation import run_experiment
from run import DYNAMIC, STATIC


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, help="override the number of replications")
    parser.add_argument("--workers", type=int, help="parallel processes (default: all CPUs)")
    parser.add_argument("--output", type=Path, default=Path("docs/results.json"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    results = []
    for config in comparison_configs(STATIC, DYNAMIC):
        if arguments.replications:
            config = replace(config, replications=arguments.replications)
        start = time.perf_counter()
        results.append(run_experiment(config, workers=arguments.workers))
        print(
            f"{config.name}: {config.replications} replications in {time.perf_counter() - start:.0f} s",
            flush=True,
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    output = collect(results, piecewise_window=DYNAMIC.window)
    arguments.output.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Results written to {arguments.output}")


if __name__ == "__main__":
    main()
