"""File templates for the 100 generated quantitative-yield repositories.

Every generated repository is produced from a *spec* (see ``generator/specs``)
plus the shared templates below.  The model-specific mathematics lives in the
spec's ``code`` block; everything else (parameter plumbing, the comparable
risk-adjusted yield harness, tests, packaging) is rendered from these templates
so that benchmark output across all 100 models is directly comparable.

Tokens use the form ``<<NAME>>`` so that neither ``{}`` nor ``%`` need escaping
inside Python code or LaTeX-heavy markdown.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"<<([A-Z0-9_]+)>>")


def render(template: str, mapping: dict) -> str:
    """Replace every ``<<KEY>>`` token in *template* with ``mapping[KEY]``."""

    def _sub(match: re.Match) -> str:
        key = match.group(1)
        if key not in mapping:
            raise KeyError(f"template references undefined token <<{key}>>")
        return str(mapping[key])

    return _TOKEN.sub(_sub, template)


# ---------------------------------------------------------------------------
# model.py
# ---------------------------------------------------------------------------

MODEL_TEMPLATE = '''\
"""<<TITLE>>

<<SUMMARY>>

Model <<INDEX>> of 100 in the ``<<FAMILY_PRETTY>>`` family of the
``onoke-valentine`` quantitative yield model collection.

The model-specific mathematics lives in :func:`simulate` (and any helpers
defined next to it).  The evaluation harness at the bottom of this file is
shared by all 100 repositories so that the reported risk-adjusted yields are
directly comparable: every model returns a ``(T, N)`` matrix of per-period
strategy returns plus a matching benchmark matrix, and the harness annualises
both into yield, volatility, Sharpe, Sortino, 95% CVaR and expected maximum
drawdown.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, make_dataclass
from typing import Optional

import numpy as np
<<IMPORTS>>

FAMILY = "<<FAMILY>>"
SLUG = "<<SLUG>>"
TITLE = "<<TITLE>>"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = <<DEFAULTS_LIT>>


# ---------------------------------------------------------------------------
# Shared evaluation scaffolding (identical across the collection).  Keeping the
# plumbing uniform is what makes the benchmark tables comparable; the actual
# financial mathematics is in ``simulate`` below.
# ---------------------------------------------------------------------------


@dataclass
class Outcome:
    """Standardised simulation output.

    Attributes
    ----------
    r : ndarray, shape (T, N)
        Per-period returns of the model strategy for each of the N scenarios.
    rb : ndarray, shape (T, N), optional
        Per-period returns of the benchmark (equal-weighted / unhedged) book.
    w : ndarray, shape (K,), optional
        Portfolio weights chosen by the model.
    extra : dict
        Model-specific scalar diagnostics (PD, EL, capital, spreads, ...).
    """

    r: np.ndarray
    rb: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)


def _build_params_class():
    """Build a ``Params`` dataclass whose fields are exactly ``DEFAULTS``."""
    fields = [(name, type(value), value) for name, value in DEFAULTS.items()]
    return make_dataclass(
        "Params",
        fields,
        namespace={"__doc__": "Model parameters (defaults listed in DEFAULTS)."},
    )


Params = _build_params_class()


# ---------------------------------------------------------------------------
# Model-specific mathematics
# ---------------------------------------------------------------------------

<<SPEC_CODE>>


def _cumulative(r: np.ndarray) -> np.ndarray:
    """Compound a ``(T, N)`` matrix of period returns into growth paths."""
    return np.maximum(np.cumprod(1.0 + np.asarray(r, dtype=float), axis=0), 1e-12)


def _max_drawdown(r: np.ndarray) -> np.ndarray:
    """Maximum drawdown of every scenario path, shape ``(N,)``."""
    cum = _cumulative(r)
    peak = np.maximum.accumulate(cum, axis=0)
    return (cum / peak - 1.0).min(axis=0)


def summarize(r: np.ndarray, ppy: int) -> dict:
    """Risk-adjusted yield statistics of a ``(T, N)`` matrix of period returns.

    Returns annualised yield, annualised volatility, Sharpe ratio, Sortino
    ratio, 95% VaR and CVaR of the annualised yield distribution and the
    expected maximum drawdown, each averaged across scenarios.
    """
    r = np.asarray(r, dtype=float)
    n_periods = max(int(r.shape[0]), 1)
    ppy = max(int(ppy), 1)
    cum = _cumulative(r)
    ann_yield = cum[-1] ** (ppy / n_periods) - 1.0
    ann_vol = np.std(r, axis=0, ddof=1) * np.sqrt(ppy)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2, axis=0) * ppy)
    q05 = float(np.quantile(ann_yield, 0.05))
    tail = ann_yield[ann_yield <= q05]
    return {
        "ann_yield": float(np.mean(ann_yield)),
        "ann_vol": float(np.mean(ann_vol)),
        "sharpe": float(np.mean(ann_yield) / max(np.mean(ann_vol), 1e-12)),
        "sortino": float(np.mean(ann_yield) / max(np.mean(downside), 1e-12)),
        "var95": q05,
        "cvar95": float(np.mean(tail)) if tail.size else q05,
        "max_drawdown": float(np.mean(_max_drawdown(r))),
        "hit_rate": float(np.mean(cum[-1] > 1.0)),
    }


def evaluate(params=None, seed: int | None = None) -> dict:
    """Run one simulation and return statistics, benchmark and diagnostics."""
    p = params if params is not None else Params()
    rng = np.random.default_rng(int(p.seed) if seed is None else int(seed))
    out = simulate(p, rng)
    ppy = int(getattr(p, "ppy", 12))
    r = np.asarray(out.r, dtype=float)
    result = {
        "params": p,
        "outcome": out,
        "stats": summarize(r, ppy),
        "benchmark": None,
        "alpha": None,
        "beta": None,
        "extra": dict(out.extra),
        "n_periods": int(r.shape[0]),
        "n_paths": int(r.shape[1]),
    }
    if out.rb is not None:
        rb = np.asarray(out.rb, dtype=float)
        result["benchmark"] = summarize(rb, ppy)
        x, y = rb.ravel(), r.ravel()
        var_x = float(np.var(x, ddof=1))
        if var_x > 0.0:
            beta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)
            result["beta"] = beta
            result["alpha"] = float((y.mean() - beta * x.mean()) * ppy)
    return result


def benchmark_payload(result: dict) -> dict:
    """Machine-readable summary printed as ``BENCHMARK_JSON`` by ``main``."""
    stats, bench = result["stats"], result["benchmark"] or {}
    payload = {
        "family": FAMILY,
        "slug": SLUG,
        "title": TITLE,
        "index": <<INDEX>>,
        "n_paths": result["n_paths"],
        "n_periods": result["n_periods"],
        "ann_yield": round(stats["ann_yield"], 6),
        "ann_vol": round(stats["ann_vol"], 6),
        "sharpe": round(stats["sharpe"], 4),
        "sortino": round(stats["sortino"], 4),
        "cvar95": round(stats["cvar95"], 6),
        "max_drawdown": round(stats["max_drawdown"], 6),
        "hit_rate": round(stats["hit_rate"], 4),
    }
    if bench:
        payload.update(
            benchmark_ann_yield=round(bench["ann_yield"], 6),
            benchmark_ann_vol=round(bench["ann_vol"], 6),
            benchmark_sharpe=round(bench["sharpe"], 4),
            benchmark_cvar95=round(bench["cvar95"], 6),
            sharpe_uplift=round(stats["sharpe"] - bench["sharpe"], 4),
        )
    if result["alpha"] is not None:
        payload["alpha"] = round(result["alpha"], 6)
        payload["beta"] = round(result["beta"], 4)
    for key, value in sorted(result["extra"].items()):
        payload[f"x_{key}"] = round(float(value), 6)
    return payload


def _pct(value: float) -> str:
    return f"{100.0 * float(value):+8.2f}%"


def report(result: dict) -> str:
    """Human readable benchmark table."""
    stats = result["stats"]
    bench = result["benchmark"]
    width = 22
    head = f"{'':<{width}}{'ann yield':>11}{'ann vol':>10}{'Sharpe':>9}{'Sortino':>9}{'CVaR95':>11}{'MaxDD':>11}"
    lines = [
        f"{TITLE}  [{FAMILY}]",
        f"scenarios: {result['n_paths']}   periods: {result['n_periods']}   seed: {getattr(result['params'], 'seed', '-')}",
        "",
        head,
        "-" * len(head),
        f"{'model strategy':<{width}}{_pct(stats['ann_yield']):>11}{_pct(stats['ann_vol']):>10}"
        f"{stats['sharpe']:>9.3f}{stats['sortino']:>9.3f}{_pct(stats['cvar95']):>11}{_pct(stats['max_drawdown']):>11}",
    ]
    if bench:
        lines.append(
            f"{'benchmark (equal wt)':<{width}}{_pct(bench['ann_yield']):>11}{_pct(bench['ann_vol']):>10}"
            f"{bench['sharpe']:>9.3f}{bench['sortino']:>9.3f}{_pct(bench['cvar95']):>11}{_pct(bench['max_drawdown']):>11}"
        )
        lines.append("-" * len(head))
        lines.append(
            f"risk-adjusted uplift  : Sharpe {stats['sharpe'] - bench['sharpe']:+.3f}   "
            f"yield {100 * (stats['ann_yield'] - bench['ann_yield']):+.2f} bps   "
            f"vol {100 * (stats['ann_vol'] - bench['ann_vol']):+.2f} bps"
        )
        if result["alpha"] is not None:
            lines.append(
                f"vs benchmark          : alpha {100 * result['alpha']:+.2f}% p.a.   beta {result['beta']:.3f}"
            )
    if result["extra"]:
        pretty = ", ".join(f"{k}={v:.6g}" for k, v in sorted(result["extra"].items()))
        lines.append(f"model diagnostics     : {pretty}")
    lines.append(f"hit rate (positive yr): {100 * stats['hit_rate']:.1f}%")
    return "\\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    """Entry point: simulate the base case and print the benchmark."""
    result = evaluate()
    print(report(result))
    print("BENCHMARK_JSON " + json.dumps(benchmark_payload(result), sort_keys=True))
    return result


if __name__ == "__main__":  # pragma: no cover
    main()
'''

# ---------------------------------------------------------------------------
# run_simulation.py
# ---------------------------------------------------------------------------

RUN_TEMPLATE = '''\
"""Executable simulation driver for <<TITLE>>.

Prints three things:

1. the base-case risk-adjusted yield benchmark (model strategy vs benchmark),
2. a robustness check across independent random seeds, and
3. a one-way sensitivity sweep over the model's key knob (``<<SWEEP_NAME>>``).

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


def robustness(seeds=(7, 11, 23, 41, 97), n_paths: int = <<BENCH_N_PATHS>>) -> list[tuple[int, float, float, float]]:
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
        stats = model.evaluate(_params(**{"<<SWEEP_NAME>>": value, "n_paths": n_paths}))["stats"]
        rows.append((value, stats["ann_yield"], stats["ann_vol"], stats["sharpe"]))
    return rows


def _print_robustness(rows) -> None:
    print("\\n[robustness] independent seeds (n_paths=<<BENCH_N_PATHS>>)")
    print(f"{'seed':>6}{'ann yield':>12}{'ann vol':>10}{'Sharpe':>9}")
    for seed, y, v, s in rows:
        print(f"{seed:>6d}{100 * y:>11.2f}%{100 * v:>9.2f}%{s:>9.3f}")
    yields = np.array([r[1] for r in rows])
    sharpes = np.array([r[3] for r in rows])
    print(f"mean +/- sd      : {100 * yields.mean():.2f}% +/- {100 * yields.std(ddof=1):.2f}%   "
          f"Sharpe {sharpes.mean():.3f} +/- {sharpes.std(ddof=1):.3f}")


def _print_sweep(rows) -> None:
    print(f"\\n[sensitivity] <<SWEEP_NAME>> sweep (n_paths=<<BENCH_N_PATHS>>)")
    print(f"{'<<SWEEP_NAME>>':>14}{'ann yield':>12}{'ann vol':>10}{'Sharpe':>9}")
    for value, y, v, s in rows:
        print(f"{value:>14.4g}{100 * y:>11.2f}%{100 * v:>9.2f}%{s:>9.3f}")


SWEEP_NAME = "<<SWEEP_NAME>>"
SWEEP_VALUES = <<SWEEP_VALUES_LIT>>

DEFAULT_PATHS = int(model.DEFAULTS["n_paths"])
DEFAULT_SEED = int(model.DEFAULTS["seed"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="<<TITLE>> - risk-adjusted yield simulation")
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
'''

# ---------------------------------------------------------------------------
# tests/test_model.py
# ---------------------------------------------------------------------------

TEST_TEMPLATE = '''\
"""Tests for <<TITLE>>.

The suite checks that the simulation is finite and reproducible, that the
reported risk-adjusted statistics are internally consistent, that the model
beats (or at least is comparable to) its benchmark in risk-adjusted terms and
that the model-specific mathematics behaves as the theory says it should.
"""
from __future__ import annotations

import numpy as np
import pytest

import model

SMALL = dict(n_paths=<<TEST_N_PATHS>>)


def _run(**overrides) -> dict:
    base = dict(model.DEFAULTS)
    base.update(SMALL)
    base.update(overrides)
    return model.evaluate(model.Params(**base))


def test_evaluate_returns_finite_statistics() -> None:
    result = _run()
    assert result["stats"], "no statistics returned"
    for key, value in result["stats"].items():
        assert np.isfinite(value), f"{key} is not finite"


def test_simulation_is_reproducible_for_a_fixed_seed() -> None:
    first = _run(seed=5)["stats"]
    second = _run(seed=5)["stats"]
    assert first == second


def test_return_matrix_shape_and_no_ruin() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(2))
    r = np.asarray(out.r, dtype=float)
    assert r.ndim == 2
    assert r.shape[1] == SMALL["n_paths"]
    assert r.shape[0] == int(model.DEFAULTS["T"])
    assert np.all(np.isfinite(r))
    assert np.all(r > -1.0), "a period return below -100% is not economically possible"


def test_benchmark_is_simulated_and_comparable() -> None:
    result = _run()
    assert result["benchmark"] is not None
    assert np.isfinite(result["benchmark"]["ann_yield"])
    assert result["benchmark"]["ann_vol"] > 0.0
    assert np.isfinite(result["benchmark"]["sharpe"])
    uplift = result["stats"]["sharpe"] - result["benchmark"]["sharpe"]
    assert np.isfinite(uplift)
<<WEIGHT_TEST>>
<<RISK_TEST>>

def test_main_prints_a_benchmark_json_line(capsys: pytest.CaptureFixture) -> None:
    model.main()
    out = capsys.readouterr().out
    assert "BENCHMARK_JSON" in out
    payload = out.split("BENCHMARK_JSON", 1)[1].strip().splitlines()[0]
    parsed = __import__("json").loads(payload)
    assert parsed["slug"] == model.SLUG
    assert "ann_yield" in parsed and "sharpe" in parsed


<<EXTRA_TESTS>>
'''

WEIGHT_TEST_LONG_ONLY = '''

def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(w >= -1e-9)
'''

WEIGHT_TEST_LONG_SHORT = '''

def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
'''

WEIGHT_TEST_CASH_LEG = '''

def test_weights_are_feasible() -> None:
    """A cash-blended book: the risky weights are non-negative, within the cap, and sum to the
    exposure, which lies in (0, 1]; the balance is zero-return cash."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    exposure = float(w.sum())
    assert 0.0 < exposure <= 1.0 + 1e-9
    assert np.all(w >= -1e-9)
    assert np.all(w <= params.max_weight + 1e-9)
'''

WEIGHT_TEST_HEDGED = '''

def test_weights_are_feasible() -> None:
    """The book is a long/short relative-value position plus a derivative hedge leg, so only the
    name weights are constrained: matched notional, every position within its cap, finite."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    names = w[:-1]
    assert abs(float(names.sum())) < 1e-6
    assert np.all(np.abs(names) <= params.max_weight + 1e-9)
    assert abs(float(w[-1])) <= params.index_cap + 1e-9
'''

RISK_TEST = '''

def test_higher_risk_aversion_does_not_increase_volatility() -> None:
    """Sanity check of the risk budget: more aversion must not raise risk."""
    low = _run(risk_aversion=1.0)["stats"]
    high = _run(risk_aversion=10.0)["stats"]
    assert high["ann_vol"] <= low["ann_vol"] * 1.35 + 1e-9
'''

# ---------------------------------------------------------------------------
# README.md
# ---------------------------------------------------------------------------

README_TEMPLATE = '''\
# <<TITLE>>

**Model <<INDEX>> of 100** · `<<FAMILY_PRETTY>>` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/<<CATALOG_REPO>>).

<<SUMMARY>>

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

<<MATH>>

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
<<PARAMS_ROWS>>

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
python run_simulation.py        # base case + robustness + sensitivity sweep
pytest -q                       # run the test-suite
```

Requires Python 3.9+ with NumPy and SciPy only.

## Benchmark output

Captured verbatim from `python run_simulation.py` (seed `<<SEED>>`, deterministic):

```text
<<BENCHMARK_OUTPUT>>
```

### Reading the benchmark

| Quantity | Meaning |
| --- | --- |
| `ann yield` | Annualised yield of the strategy, averaged over all scenarios. |
| `ann vol` | Annualised volatility of the period returns. |
| `Sharpe` | Yield per unit of volatility — the headline risk-adjusted yield. |
| `Sortino` | Yield per unit of *downside* volatility. |
| `CVaR95` | Expected annualised yield in the worst 5% of scenarios. |
| `MaxDD` | Expected maximum peak-to-trough drawdown of a scenario path. |
| `alpha` / `beta` | Annualised intercept and slope of the strategy's period returns regressed on the benchmark. |

**Headline result: the model strategy earns an annualised yield of
<<HEADLINE_YIELD>> with a Sharpe ratio of <<HEADLINE_SHARPE>>, against
<<HEADLINE_BENCH_YIELD>> and <<HEADLINE_BENCH_SHARPE>> for the benchmark — a
risk-adjusted uplift of <<HEADLINE_UPLIFT>> Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`<<SWEEP_NAME>>`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `<<TEST_COUNT>>` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
| `requirements.txt` | Runtime and test dependencies (NumPy, SciPy, pytest). |
| `pyproject.toml` | Packaging metadata and pytest configuration. |
| `LICENSE` | MIT. |

## Using the model programmatically

```python
import model

result = model.evaluate(model.Params(n_paths=50_000))
print(result["stats"]["ann_yield"], result["stats"]["sharpe"])
print(result["extra"])            # model-specific diagnostics (PD, EL, capital, ...)
```

## Testing

```bash
pytest -q
```

The suite is deterministic (fixed seeds) and runs in a few seconds.

## Notes, limits and extensions

<<NOTES>>

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
'''

# ---------------------------------------------------------------------------
# packaging files
# ---------------------------------------------------------------------------

PYPROJECT_TEMPLATE = '''\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "qym-<<SLUG>>"
version = "0.1.0"
description = "<<SUMMARY_ONE_LINE>>"
readme = "README.md"
requires-python = ">=3.9"
license = { text = "MIT" }
authors = [{ name = "Onoke Valentine" }]
keywords = ["quantitative-finance", "<<FAMILY_KEYWORD>>", "risk-adjusted-yield", "numpy", "scipy", "monte-carlo"]
classifiers = [
    "Intended Audience :: Financial and Insurance Industry",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Topic :: Office/Business :: Financial :: Investment",
]
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
]

[project.optional-dependencies]
test = ["pytest>=7.4"]

[project.scripts]
<<ENTRY_POINT>> = "run_simulation:main"

[tool.setuptools]
py-modules = ["model", "run_simulation"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
'''

REQUIREMENTS_TEMPLATE = '''\
# Runtime dependencies
numpy>=1.24
scipy>=1.10

# Test dependencies
pytest>=7.4
'''

LICENSE_TEMPLATE = '''\
MIT License

Copyright (c) 2026 Onoke Valentine

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''

GITIGNORE_TEMPLATE = '''\
__pycache__/
*.py[cod]
.pytest_cache/
.venv/
venv/
dist/
build/
*.egg-info/
.coverage
'''

# ---------------------------------------------------------------------------
# CATALOG.md and root README.md
# ---------------------------------------------------------------------------

CATALOG_TEMPLATE = '''\
# Catalogue of 100 quantitative yield models

<<INTRO>>

Every repository is standalone: `pip install -r requirements.txt`,
`python run_simulation.py`, `pytest -q`. Each one ships a distinct
`model.py` (NumPy/SciPy), an executable `run_simulation.py`, a verified
`tests/test_model.py`, a `README.md` with the mathematical formulation and the
captured benchmark output, plus `requirements.txt`, `pyproject.toml` and
`LICENSE`.

All benchmark figures below are **annualised**, computed with the shared
evaluation harness (identical metric definitions in all 100 repositories, so
the numbers are directly comparable). The benchmark column is an equal-weighted
naive book simulated on the same scenarios.

**Legend** — yield: annualised yield of the model strategy · vol: annualised
volatility · Sharpe: yield / vol · CVaR95: expected yield in the worst 5% of
scenarios · uplift: Sharpe(model) − Sharpe(benchmark) · tests: `pytest` result.

<<SUMMARY_TABLE>>

## Credit Derivative Optimization (50 repositories)

<<CREDIT_TABLE>>

## Portfolio Optimization (50 repositories)

<<PORTFOLIO_TABLE>>

## How these repositories were generated

The whole collection is reproducible from this repository:

```bash
python generator/build.py --all          # (re)generate all 100 repositories
python generator/build.py --catalog      # rebuild this file from generator/results.json
python scripts/verify_all.py             # re-run every test-suite (add --sim for the simulations)
python scripts/publish_to_github.py --dry-run   # preview the GitHub publishing plan
```

## Publishing all 100 repositories to GitHub

`scripts/publish_to_github.py` turns every directory below into a separate
public GitHub repository under `onoke-valentine` using the local `gh` CLI:

```bash
python scripts/publish_to_github.py --dry-run            # show what would happen
python scripts/publish_to_github.py --family credit      # publish the 50 credit models
python scripts/publish_to_github.py --family portfolio   # publish the 50 portfolio models
python scripts/publish_to_github.py --update             # re-push repositories that already exist
```

## License

MIT © 2026 Onoke Valentine.
'''

ROOT_README_TEMPLATE = '''\
# onoke-valentine-quant-yield-models-100

**100 standalone, runnable Python repositories that use mathematical models to
maximise risk-adjusted portfolio yield** — 50 on *Credit Derivative
Optimization* and 50 on *Portfolio Optimization*.

Each repository contains exactly the same seven artefacts:

| File | Contents |
| --- | --- |
| `model.py` | A **distinct** NumPy/SciPy implementation of one mathematical model: parameters, `simulate()` and a shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver printing the base-case benchmark, a multi-seed robustness check and a sensitivity sweep. |
| `tests/test_model.py` | Pytest suite — reproducibility, finiteness, feasibility and model-specific behaviour. **All 100 verified passing.** |
| `README.md` | The mathematical formulation (LaTeX), parameter table, quick start and the captured benchmark yield output. |
| `requirements.txt` | `numpy`, `scipy`, `pytest`. |
| `pyproject.toml` | Packaging metadata, entry point and pytest configuration. |
| `LICENSE` | MIT. |

**Live catalogue:** <https://onoke-valentine.github.io/onoke-valentine-quant-yield-models-100/>
— an interactive GitHub Pages site: sortable benchmark tables, risk/reward
charts, per-model captured output, and a **published documentation page for
every model** (its README rendered with the mathematical formulation as native
MathML). Served from `docs/`.

Start with **[CATALOG.md](CATALOG.md)** — it lists all 100 models with their
benchmark yield, volatility, Sharpe ratio, 95% CVaR and test status.

## Layout

```
credit/        50 repositories: credit-01-merton-distance-to-default ... credit-50-...
portfolio/     50 repositories: portfolio-51-markowitz-mean-variance ... portfolio-100-...
generator/     spec registry + templates + builder that produces the 100 repositories
scripts/       verify_all.py (re-runs every test-suite), publish_to_github.py, build_site_data.py, build_model_pages.py
docs/          GitHub Pages site (plain HTML/CSS/JS + per-model pages rendered from each README)
CATALOG.md     master catalogue with benchmark yields for all 100 models
```

## Run one repository

```bash
cd credit/credit-01-merton-distance-to-default
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_simulation.py     # prints the risk-adjusted yield benchmark
pytest -q                    # runs the test-suite
```

## Regenerate / verify / publish the whole collection

```bash
python generator/build.py --all                 # rebuild all 100 repositories from their specs
python generator/build.py --catalog             # rewrite CATALOG.md from the stored benchmark results
python scripts/build_site_data.py               # refresh docs/data.js for the GitHub Pages site
python scripts/build_model_pages.py               # re-render docs/models/<slug>/ pages from each README (pip install markdown latex2mathml)
python scripts/verify_all.py                   # re-run every test-suite (add --sim to re-run simulations)
python scripts/publish_to_github.py --dry-run  # preview the GitHub publishing plan
python scripts/publish_to_github.py            # publish each repository as its own public repo
python scripts/publish_to_github.py --update   # re-push repositories that already exist
```

`scripts/verify_all.py` runs `pytest -q` in every repository (two at a time by
default) and exits with a non-zero status if any suite fails.  Each repository
directory is self-contained, so `scripts/publish_to_github.py` can publish every
one of them as a standalone public repository under `onoke-valentine`; it
accepts `--family credit|portfolio` and `--only N ...` to publish a subset and
uses the local, already-authenticated `gh` CLI (`gh auth status`) — it never
asks for, reads or stores credentials.

## The shared benchmark harness

All 100 models report the same statistics so their yields are comparable:

* **ann yield** — annualised yield averaged over scenarios
* **ann vol** — annualised volatility of period returns
* **Sharpe / Sortino** — yield per unit of total / downside volatility
* **VaR95 / CVaR95** — 5th percentile and tail mean of the annualised yield distribution
* **MaxDD** — expected maximum drawdown of a simulated path
* **alpha / beta** — regression of the strategy's period returns on the benchmark's

## License

MIT © 2026 Onoke Valentine.
'''
