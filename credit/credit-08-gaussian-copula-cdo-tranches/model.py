"""Gaussian-Copula CDO Tranche Portfolio

Prices and optimises a portfolio of CDO tranches on the ten-obligor
basket. The number of defaults under a one-factor Gaussian copula is
Poisson-binomial conditional on the systematic factor, which is integrated with
Gauss-Hermite quadrature to give the *exact* discrete loss distribution. The
model computes each tranche's fair spread from that distribution and buys the
tranches whose observed market spread is widest relative to fair value.

Model 8 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.optimize import minimize
from scipy.stats import norm

FAMILY = "credit"
SLUG = "credit-08-gaussian-copula-cdo-tranches"
TITLE = "Gaussian-Copula CDO Tranche Portfolio"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 1,
    'T': 5,
    'asset_vols': (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1),
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'asset_drift': 0.04,
    'horizon': 1.0,
    'lgd': 0.45,
    'correlation': 0.18,
    'mtm_vol': 0.01,
    'risk_aversion': 4.0,
    'max_weight': 0.6,
    'attach': (0.0, 0.045, 0.135),
    'detach': (0.045, 0.135, 0.27),
    'tranche_multiple': (1.45, 0.95, 1.3),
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

GH_NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(96)


def _annual_pd(p):
    """One-year default probability implied by the Merton distance to default."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return np.clip(norm.cdf(-dd), 1e-10, 0.999)


def _conditional_pd(p, z):
    """Default probabilities conditional on the systematic factor z."""
    rho = float(p.correlation)
    pd = _annual_pd(p)
    return norm.cdf((norm.ppf(pd)[None, :] - np.sqrt(rho) * np.asarray(z)[:, None]) / np.sqrt(1.0 - rho))


def default_count_distribution(p):
    """Exact law of the number of defaults: Poisson-binomial x Gauss-Hermite."""
    cond = _conditional_pd(p, GH_NODES)
    K = cond.shape[1]
    dist = np.zeros((GH_NODES.size, K + 1))
    dist[:, 0] = 1.0
    for k in range(K):
        q = cond[:, k]
        updated = dist * (1.0 - q)[:, None]
        updated[:, 1:] += dist[:, :-1] * q[:, None]
        dist = updated
    return (GH_WEIGHTS / np.sqrt(2.0 * np.pi)) @ dist


def tranche_payoffs(p):
    """Loss fraction of every tranche for every possible number of defaults."""
    probs = default_count_distribution(p)
    K = probs.size - 1
    loss = np.arange(K + 1) * float(p.lgd) / K
    attach = np.asarray(p.attach, dtype=float)
    detach = np.asarray(p.detach, dtype=float)
    width = detach - attach
    table = np.clip(loss[:, None] - attach[None, :], 0.0, width[None, :]) / width[None, :]
    return probs, table


def _tranche_moments(p):
    """Expected loss, covariance and fair spread of each tranche."""
    probs, table = tranche_payoffs(p)
    mean = probs @ table
    cov = (table.T * probs) @ table - np.outer(mean, mean)
    fair = mean * float(p.ppy)
    market = fair * np.asarray(p.tranche_multiple, dtype=float)
    return mean, cov, fair, market


def _moments(p):
    """Per-period moments of the tranches under the observed market spreads."""
    mean_loss, cov_loss, fair, market = _tranche_moments(p)
    h = 1.0 / float(p.ppy)
    mu = market * h - mean_loss
    S = cov_loss + (p.mtm_vol ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Simulate basket defaults and the resulting tranche pay-offs."""
    pd = _annual_pd(p)
    K = pd.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    w = optimal_weights(p)
    M = np.asarray(p.tranche_multiple, dtype=float).size
    wb = np.full(M, 1.0 / M)
    _, _, fair, market = _tranche_moments(p)
    attach = np.asarray(p.attach, dtype=float)
    detach = np.asarray(p.detach, dtype=float)
    width = detach - attach
    threshold = norm.isf(pd)
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        shock = a_rho * rng.standard_normal((n, 1)) + b_rho * rng.standard_normal((n, K))
        defaults = (shock < -threshold[None, :]).sum(axis=1)
        loss = defaults * float(p.lgd) / K
        tranche_loss = np.clip(loss[:, None] - attach[None, :], 0.0, width[None, :]) / width[None, :]
        payoff = market[None, :] * h - tranche_loss
        r[t] = payoff @ w
        rb[t] = payoff @ wb
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=r + noise,
        rb=rb + noise,
        w=w,
        extra={
            "fair_spread_equity": float(fair[0]),
            "fair_spread_mezz": float(fair[1]),
            "fair_spread_senior": float(fair[2]),
            "market_spread_weighted": float(w @ market),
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
        "index": 8,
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
