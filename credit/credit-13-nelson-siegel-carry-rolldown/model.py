"""Nelson-Siegel Credit-Curve Carry and Roll-Down

Fits a Nelson-Siegel curve to the observed credit spread term structure,
decomposes the expected return of every maturity into carry plus roll-down
minus expected default loss, and allocates notional across the curve where the
risk-adjusted version of that decomposition is highest.

Model 13 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.optimize import least_squares, minimize

FAMILY = "credit"
SLUG = "credit-13-nelson-siegel-carry-rolldown"
TITLE = "Nelson-Siegel Credit-Curve Carry and Roll-Down"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'maturities': (1.0, 2.0, 3.0, 5.0, 7.0, 10.0),
    'quoted_spreads': (1.35, 1.85, 2.3, 2.95, 3.35, 3.7),
    'hazard_multiple': (0.4, 0.95, 0.55, 1.0, 0.5, 1.0),
    'lgd': 0.45,
    'factor_vols': (0.011, 0.0075),
    'idio_vol': 0.006,
    'risk_aversion': 6.0,
    'max_weight': 0.4,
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

def _curve_inputs(p):
    """Maturities, quoted spreads (decimal) and the period length."""
    m = np.asarray(p.maturities, dtype=float)
    return m, np.asarray(p.quoted_spreads, dtype=float) / 100.0, 1.0 / float(p.ppy)


def nelson_siegel(params, m):
    """Nelson-Siegel factor loadings for maturities m."""
    beta0, beta1, beta2, tau = params
    x = np.asarray(m, dtype=float) / max(tau, 1e-6)
    loading = (1.0 - np.exp(-x)) / x
    curvature = loading - np.exp(-x)
    return beta0 + beta1 * loading + beta2 * curvature


def fit_curve(p):
    """Least-squares fit of the Nelson-Siegel curve to the quoted spreads."""
    m, quoted, _ = _curve_inputs(p)
    residual = lambda params: nelson_siegel(params, m) - quoted
    sol = least_squares(residual, x0=(quoted[-1], quoted[0] - quoted[-1], 0.0, 2.0),
                        bounds=([-1.0, -1.0, -1.0, 0.05], [1.0, 1.0, 1.0, 30.0]))
    return sol.x


def forward_hazards(p):
    """Piecewise-constant forward default hazard implied by the fitted curve."""
    m, _, _ = _curve_inputs(p)
    s = nelson_siegel(fit_curve(p), m)
    survival = np.exp(-s * m / (1.0 - float(p.lgd)))
    previous = np.concatenate([[1.0], survival[:-1]])
    edges = np.concatenate([[0.0], m[:-1]])
    return -np.log(np.maximum(survival, 1e-12)) / m, previous, survival, edges


def _moments(p):
    """Per-period carry + roll-down - expected default loss, with curve covariance."""
    m, _, h = _curve_inputs(p)
    fitted = fit_curve(p)
    s = nelson_siegel(fitted, m)
    s_shorter = nelson_siegel(fitted, np.maximum(m - h, 1e-6))
    duration = m / (1.0 + s)
    hazard = s / (1.0 - float(p.lgd)) * np.asarray(p.hazard_multiple, dtype=float)
    mu = s * h + duration * (s - s_shorter) - hazard * float(p.lgd) * h
    level = np.ones(m.size)
    slope = (1.0 - np.exp(-m / max(fitted[3], 1e-6))) / (m / max(fitted[3], 1e-6))
    loadings = np.vstack([level, slope]).T
    omega = np.diag(np.asarray(p.factor_vols, dtype=float) ** 2)
    S = loadings @ omega @ loadings.T + (p.idio_vol ** 2) * h * np.eye(m.size)
    return mu, S


def simulate(p, rng):
    """Simulate the curve factors, the roll-down and the defaults."""
    m, _, h = _curve_inputs(p)
    fitted = fit_curve(p)
    s = nelson_siegel(fitted, m)
    w = optimal_weights(p)
    K = m.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    level = np.ones(K)
    slope = (1.0 - np.exp(-m / max(fitted[3], 1e-6))) / (m / max(fitted[3], 1e-6))
    loadings = np.vstack([level, slope]).T
    vol_level, vol_slope = float(p.factor_vols[0]), float(p.factor_vols[1])
    carry = s * h
    hazard = s / (1.0 - float(p.lgd)) * np.asarray(p.hazard_multiple, dtype=float)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z_level = rng.standard_normal(n)
        z_slope = rng.standard_normal(n)
        shock = loadings @ np.vstack([vol_level * np.sqrt(h) * z_level, vol_slope * np.sqrt(h) * z_slope])
        shock = shock.T + p.idio_vol * np.sqrt(h) * rng.standard_normal((n, K))
        defaulted = (rng.random((n, K)) < hazard * h).astype(float)
        period_return = carry[None, :] + shock - defaulted * float(p.lgd)
        r[t] = period_return @ w
        rb[t] = period_return @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "carry_weighted": float(w @ carry * p.ppy),
            "rolldown_weighted": float(w @ (_moments(p)[0] - carry + hazard * p.lgd * h) * p.ppy),
            "tau_fitted": float(fitted[3]),
            "hazard_weighted": float(w @ hazard),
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
        "index": 13,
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
