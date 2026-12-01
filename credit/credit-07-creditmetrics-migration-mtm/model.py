"""CreditMetrics Migration Fair-Spread Portfolio

A CreditMetrics-style portfolio in which risk comes mainly from *rating
migration*, not just default. Each rating bucket migrates with a Markov chain
and is re-marked to market through a spread and a duration; the model first
solves for the *fair* spread of every rating — the spread that exactly
compensates for migration and default risk — and then tilts the book towards
the buckets whose observed market spread is widest relative to that fair value.

Model 7 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.linalg import fractional_matrix_power
from scipy.optimize import minimize
from scipy.stats import norm

FAMILY = "credit"
SLUG = "credit-07-creditmetrics-migration-mtm"
TITLE = "CreditMetrics Migration Fair-Spread Portfolio"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 1,
    'T': 5,
    'lgd': 0.45,
    'correlation': 0.15,
    'mtm_vol': 0.02,
    'risk_aversion': 4.0,
    'max_weight': 0.35,
    'duration': 6.0,
    'spread_multiple': (1.1, 0.92, 1.25, 0.88, 1.35, 0.95, 1.2),
    'transition': ((0.9, 0.09, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0), (0.02, 0.88, 0.08, 0.01, 0.0, 0.0, 0.0, 0.01), (0.0, 0.03, 0.88, 0.07, 0.01, 0.0, 0.0, 0.01), (0.0, 0.0, 0.04, 0.86, 0.06, 0.01, 0.01, 0.02), (0.0, 0.0, 0.0, 0.05, 0.75, 0.1, 0.04, 0.06), (0.0, 0.0, 0.0, 0.0, 0.06, 0.65, 0.14, 0.15), (0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.5, 0.4), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
}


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

def optimal_weights(p):
    """Long-only mean-variance weights: max_w  w'mu - (gamma/2) w'Sigma w.

    Solved with SLSQP subject to sum(w) = 1 and 0 <= w_k <= max_weight; the
    risk-aversion ``gamma`` controls how strongly the solution is pulled
    towards the minimum-variance book.
    """
    mu, S = _moments(p)
    K = mu.size
    gamma = float(p.risk_aversion)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * (w @ S @ w))

    def grad(w):
        return -(mu - gamma * (S @ w))

    res = minimize(
        neg_utility,
        np.full(K, 1.0 / K),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, float(p.max_weight))] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(K)}],
        options={"maxiter": 400, "ftol": 1e-12},
    )
    w = res.x if res.success else np.full(K, 1.0 / K)
    w = np.clip(np.nan_to_num(w, nan=0.0), 0.0, None)
    return w / w.sum()

def _period_matrix(p):
    """Transition matrix of one period: the h-th power of the annual matrix."""
    annual = np.asarray(p.transition, dtype=float)
    h = 1.0 / float(p.ppy)
    power = np.asarray(fractional_matrix_power(annual, h).real, dtype=float)
    power = np.clip(power, 0.0, None)
    return power / power.sum(axis=1, keepdims=True)


def fair_spreads(p):
    """Spreads that exactly compensate each rating bucket for migration risk.

    Solves [D diag(1 - p_D) - (D - 1) P~] s = LGD p_D, with P~ the transition
    matrix restricted to the non-default states.  The matrix is strictly
    diagonally dominant, hence invertible, and the solution is positive.
    """
    M = _period_matrix(p)
    states = M.shape[0]
    investable = states - 1
    p_default = M[:investable, states - 1]
    tilde = M[:investable, :investable]
    D, lgd = float(p.duration), float(p.lgd)
    A = D * np.diag(1.0 - p_default) - (D - 1.0) * tilde
    return np.linalg.solve(A, lgd * p_default)


def market_spreads(p):
    """Observed market spreads: fair spread times the cheapness multiple."""
    return fair_spreads(p) * np.asarray(p.spread_multiple, dtype=float)


def _value_changes(p):
    """V[i, j]: one-period mark-to-market return of a bond migrating i -> j."""
    spread = market_spreads(p)
    M = _period_matrix(p)
    states = M.shape[0]
    S = states - 1
    h = 1.0 / float(p.ppy)
    V = np.empty((S, states))
    V[:, :S] = spread[None, :] * h - float(p.duration) * (spread[None, :] - spread[:, None])
    V[:, S] = -float(p.lgd)
    return V, spread, M, h


def _migration_moments(p):
    """CreditMetrics mean and variance of the one-period bucket return."""
    V, spread, M, h = _value_changes(p)
    block = M[: spread.size, :]
    mean = (block * V).sum(axis=1)
    var = (block * (V - mean[:, None]) ** 2).sum(axis=1)
    return mean, np.maximum(var, 1e-12), spread, M, h


def _moments(p):
    """Per-period moments of the investable rating buckets."""
    mean, var, spread, M, h = _migration_moments(p)
    sigma = np.sqrt(var)
    rho = float(p.correlation)
    S = rho * np.outer(sigma, sigma) + (1.0 - rho) * np.diag(sigma ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mean, S


def simulate(p, rng):
    """Simulate correlated rating migrations and the resulting mark-to-market P&L."""
    V, spread, M, h = _value_changes(p)
    S = spread.size
    n, T = int(p.n_paths), int(p.T)
    w = optimal_weights(p)
    wb = np.full(S, 1.0 / S)
    cum = np.cumsum(M, axis=1)
    home = np.arange(S)
    state = np.tile(home, (n, 1))
    rho = float(p.correlation)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, S))
        u = norm.cdf(shock)
        new_state = np.empty_like(state)
        for k in range(S):
            new_state[:, k] = (cum[state[:, k], :] < u[:, k, None]).sum(axis=1)
        bucket_return = V[state, new_state]
        r[t] = bucket_return @ w
        rb[t] = bucket_return @ wb
        # rolling book: a bucket that migrated to default is re-filled at its
        # home rating, so every period starts from the same rating mix
        state = np.where(new_state == S, home[None, :], new_state)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    mean, var, *_ = _migration_moments(p)
    return Outcome(
        r=r + noise,
        rb=rb + noise,
        w=w,
        extra={
            "fair_spread_BBB": float(fair_spreads(p)[3]),
            "fair_spread_BB": float(fair_spreads(p)[4]),
            "expected_excess_carry": float(w @ mean * p.ppy),
            "default_prob_weighted": float(w @ M[:S, S]),
        },
    )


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
        "index": 7,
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
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    """Entry point: simulate the base case and print the benchmark."""
    result = evaluate()
    print(report(result))
    print("BENCHMARK_JSON " + json.dumps(benchmark_payload(result), sort_keys=True))
    return result


if __name__ == "__main__":  # pragma: no cover
    main()
