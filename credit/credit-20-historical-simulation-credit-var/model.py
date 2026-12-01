"""Age-Weighted Historical-Simulation Credit VaR

Replaces the Monte-Carlo copula with a historical simulation: a fixed panel
of realised credit scenarios (spread moves, migrations and defaults) is
re-weighted with exponentially decaying age weights so that recent stress
matters more, and the portfolio is chosen to maximise the weighted expected
return subject to a limit on the historical 95% expected shortfall.

Model 20 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-20-historical-simulation-credit-var"
TITLE = "Age-Weighted Historical-Simulation Credit VaR"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'spreads': (11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6),
    'asset_vols': (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1),
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'asset_drift': 0.04,
    'horizon': 1.0,
    'lgd': 0.45,
    'correlation': 0.18,
    'mtm_vol': 0.03,
    'risk_aversion': 4.0,
    'max_weight': 0.35,
    'decay': 0.97,
    'scenario_spread_vol': 0.55,
    'scenario_drift': 0.1,
    'es_limit': 0.06,
    'es_alpha': 0.95,
    'shock_scale': 0.05,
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

def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def _hazard(p):
    """Annual default intensity implied by the Merton distance to default."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    pd_annual = np.clip(norm.cdf(-dd), 1e-10, 0.999)
    return -np.log1p(-pd_annual) / tau


def _period_pd(p):
    """Per-period default probability under the implied constant hazard."""
    return -np.expm1(-_hazard(p) / float(p.ppy))

def historical_panel(p, n_scenarios=600, seed=5150):
    """A fixed panel of historical one-year credit scenarios (spread move + default)."""
    rng = np.random.default_rng(seed)
    spread, lgd, _ = _spread_lgd_h(p)
    K = spread.size
    hazard = _hazard(p)
    z = rng.standard_normal((n_scenarios, 1))
    idio = rng.standard_normal((n_scenarios, K))
    shock = p.scenario_drift + p.scenario_spread_vol * (0.6 * z + 0.8 * idio)
    defaulted = (rng.random((n_scenarios, K)) < (1.0 - np.exp(-hazard[None, :])))
    carry = spread[None, :] * 1.0
    returns = carry + shock * float(p.shock_scale) - defaulted * lgd
    dates = np.arange(n_scenarios)
    return returns, dates


def age_weights(p, n):
    """Exponentially decaying age weights, normalised to sum to one."""
    ages = np.arange(n)
    raw = float(p.decay) ** (n - 1 - ages)
    return raw / raw.sum()


def _moments(p):
    """Age-weighted mean and covariance of the historical panel."""
    returns, dates = historical_panel(p)
    omega = age_weights(p, returns.shape[0])
    mean = omega @ returns
    centred = returns - mean[None, :]
    cov = (centred * omega[:, None]).T @ centred
    return mean, cov


def weighted_expected_shortfall(returns, weights, omega, alpha=0.95):
    """Age-weighted expected shortfall of a portfolio of the historical scenarios."""
    portfolio = returns @ np.asarray(weights, dtype=float)
    order = np.argsort(portfolio)
    cumulative = np.cumsum(omega[order])
    cut = int(np.searchsorted(cumulative, 1.0 - alpha))
    tail = order[: max(cut, 1)]
    return float(np.sum(omega[tail] * portfolio[tail]) / np.sum(omega[tail]))


def _mean_variance_weights(p, mu, S, gamma):
    """Long-only mean-variance solution for a given risk aversion."""
    K = mu.size
    res = minimize(
        lambda w: -(w @ mu - 0.5 * gamma * (w @ S @ w)),
        np.full(K, 1.0 / K),
        jac=lambda w: -(mu - gamma * (S @ w)),
        method="SLSQP",
        bounds=[(0.0, float(p.max_weight))] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(K)}],
        options={"maxiter": 400, "ftol": 1e-12},
    )
    w = np.clip(np.nan_to_num(res.x if res.success else np.full(K, 1.0 / K), nan=0.0), 0.0, None)
    return w / w.sum()


def optimal_weights(p):
    """Maximise the age-weighted yield subject to the historical ES limit.

    Risk aversion is the single knob that trades yield against tail risk, and
    the weighted expected shortfall is monotone in it, so the tightest feasible
    risk aversion is found by bisection: smaller gamma is more aggressive and
    breaches the limit, larger gamma is always feasible.
    """
    mu, S = _moments(p)
    returns, _ = historical_panel(p)
    omega = age_weights(p, returns.shape[0])
    limit = float(p.es_limit)
    feasible = lambda w: weighted_expected_shortfall(returns, w, omega, float(p.es_alpha)) >= -limit
    low, high = 1.0, 4.0
    while not feasible(_mean_variance_weights(p, mu, S, high)):
        high *= 4.0
        if high > 1e7:
            break
    for _ in range(30):
        mid = 0.5 * (low + high)
        if feasible(_mean_variance_weights(p, mu, S, mid)):
            high = mid
        else:
            low = mid
    return _mean_variance_weights(p, mu, S, high)


def simulate(p, rng):
    """Bootstrap the historical panel with its age weights."""
    returns, _ = historical_panel(p)
    omega = age_weights(p, returns.shape[0])
    w = optimal_weights(p)
    K = returns.shape[1]
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    h = 1.0 / float(p.ppy)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        draw = rng.choice(returns.shape[0], size=n, p=omega)
        r[t] = returns[draw] @ w * h
        rb[t] = returns[draw] @ wb * h
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "weighted_yield": float(omega @ returns @ w),
            "historical_ES95": weighted_expected_shortfall(returns, w, omega, float(p.es_alpha)),
            "effective_scenarios": float(1.0 / np.sum(omega ** 2)),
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
        "index": 20,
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
