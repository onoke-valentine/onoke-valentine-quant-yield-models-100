"""Executable simulation driver for Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing.

Prints three things:

1. the base-case risk-adjusted yield benchmark (model strategy vs benchmark),
2. a robustness check across independent random seeds, and
3. a one-way sensitivity sweep over the model's key knob (``implied_vol_premium``).

Usage::

    python run_simulation.py                 # base case + robustness + sweep
    python run_simulation.py --paths 50000   # more Monte-Carlo scenarios
    python run_simulation.py --seed 123      # different random seed
    python run_simulation.py --no-sweep      # skip the sensitivity table
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import model


def _params(**overrides) -> "model.Params":
    base = dict(model.DEFAULTS)
    base.update(overrides)
    return model.Params(**base)


def base_case(seed: int, n_paths: int) -> dict:
    """Run the model once and return the evaluation dictionary."""
    return model.evaluate(_params(seed=seed, n_paths=n_paths))


def robustness(seeds=(7, 11, 23, 41, 97), n_paths: int = 2000) -> list[tuple[int, float, float, float]]:
    """Re-run the model on independent seeds to show sampling noise."""
    rows = []
    for seed in seeds:
        stats = model.evaluate(_params(seed=seed, n_paths=n_paths))["stats"]
        rows.append((seed, stats["ann_yield"], stats["ann_vol"], stats["sharpe"]))
    return rows


def sweep(values, n_paths: int = 4000) -> list[tuple[float, float, float, float]]:
    """One-way sensitivity of yield/risk to the model's key parameter."""
    rows = []
    for value in values:
        stats = model.evaluate(_params(**{"implied_vol_premium": value, "n_paths": n_paths}))["stats"]
        rows.append((value, stats["ann_yield"], stats["ann_vol"], stats["sharpe"]))
    return rows


def _print_robustness(rows) -> None:
    print("\n[robustness] independent seeds (n_paths=2000)")
    print(f"{'seed':>6}{'ann yield':>12}{'ann vol':>10}{'Sharpe':>9}")
    for seed, y, v, s in rows:
        print(f"{seed:>6d}{100 * y:>11.2f}%{100 * v:>9.2f}%{s:>9.3f}")
    yields = np.array([r[1] for r in rows])
    sharpes = np.array([r[3] for r in rows])
    print(f"mean +/- sd      : {100 * yields.mean():.2f}% +/- {100 * yields.std(ddof=1):.2f}%   "
          f"Sharpe {sharpes.mean():.3f} +/- {sharpes.std(ddof=1):.3f}")


def _print_sweep(rows) -> None:
    print(f"\n[sensitivity] implied_vol_premium sweep (n_paths=2000)")
    print(f"{'implied_vol_premium':>14}{'ann yield':>12}{'ann vol':>10}{'Sharpe':>9}")
    for value, y, v, s in rows:
        print(f"{value:>14.4g}{100 * y:>11.2f}%{100 * v:>9.2f}%{s:>9.3f}")


SWEEP_NAME = "implied_vol_premium"
SWEEP_VALUES = [0.0, 0.05, 0.1, 0.2, 0.3]

DEFAULT_PATHS = int(model.DEFAULTS["n_paths"])
DEFAULT_SEED = int(model.DEFAULTS["seed"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing - risk-adjusted yield simulation")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed of the base case")
    parser.add_argument("--paths", type=int, default=DEFAULT_PATHS, help="number of Monte-Carlo scenarios")
    parser.add_argument("--no-sweep", action="store_true", help="skip the sensitivity sweep")
    parser.add_argument("--sweep-values", type=str, default=None,
                        help="comma separated override for the sweep grid, e.g. '0.5,1,2'")
    args = parser.parse_args(argv)

    result = base_case(args.seed, args.paths)
    print(model.report(result))
    payload = model.benchmark_payload(result)
    payload["seed"] = args.seed
    print("BENCHMARK_JSON " + json.dumps(payload, sort_keys=True))

    _print_robustness(robustness())

    if not args.no_sweep:
        values = ([float(v) for v in args.sweep_values.split(",")] if args.sweep_values else SWEEP_VALUES)
        _print_sweep(sweep(values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
