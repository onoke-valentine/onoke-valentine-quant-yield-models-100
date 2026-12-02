"""CDS Curve Bootstrapping and Flattener Trade

Bootstraps the piecewise-constant hazard term structure from a CDS
curve, measures how far each quoted maturity sits from a smooth Nelson-Siegel
fit, and packages the mispricing into duration-neutral flattener trades: long
the cheap maturity, short the long end, zero net duration. Notional is then
allocated across the packages by mean-variance optimisation, so the
risk-adjusted yield comes from the curve rather than from directional spread
exposure.

Model 15 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.optimize import brentq, least_squares, minimize

FAMILY = "credit"
SLUG = "credit-15-cds-curve-bootstrapping-flattener"
TITLE = "CDS Curve Bootstrapping and Flattener Trade"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'maturities': (1.0, 2.0, 3.0, 5.0, 7.0, 10.0),
    'quoted_spreads': (1.28, 1.96, 2.24, 3.1, 3.28, 3.78),
    'recovery': 0.4,
    'risk_free': 0.03,
    'level_vol': 0.006,
    'slope_vol': 0.009,
    'idio_vol': 0.004,
    'risk_aversion': 5.0,
    'max_weight': 0.6,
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

def _curve(p):
    """Maturities, quoted spreads (decimal) and the period length."""
    m = np.asarray(p.maturities, dtype=float)
    return m, np.asarray(p.quoted_spreads, dtype=float) / 100.0, 1.0 / float(p.ppy)


def _nelson_siegel(params, m):
    """Nelson-Siegel factor expansion of the credit curve."""
    beta0, beta1, beta2, tau = params
    x = np.asarray(m, dtype=float) / max(tau, 1e-6)
    loading = (1.0 - np.exp(-x)) / x
    return beta0 + beta1 * loading + beta2 * (loading - np.exp(-x))


def smooth_curve(p):
    """Nelson-Siegel fit to the quoted curve: the model's idea of fair value."""
    m, quoted, _ = _curve(p)
    sol = least_squares(lambda x: _nelson_siegel(x, m) - quoted,
                        x0=(quoted[-1], quoted[0] - quoted[-1], 0.0, 2.0),
                        bounds=([-1.0, -1.0, -1.0, 0.05], [1.0, 1.0, 1.0, 30.0]))
    return sol.x


def relative_value(p):
    """Quoted spread minus the smooth fitted spread, per maturity."""
    m, quoted, _ = _curve(p)
    return quoted - _nelson_siegel(smooth_curve(p), m)


def leg_integrals(m, hazard, maturity, rate):
    """Premium-leg and default-leg annuities under piecewise-constant hazards."""
    edges = np.concatenate([[0.0], m[m < maturity], [maturity]])
    premium, default, survival = 0.0, 0.0, 1.0
    for i in range(edges.size - 1):
        t0, t1 = edges[i], edges[i + 1]
        lam = hazard[min(i, hazard.size - 1)]
        if t1 <= t0:
            continue
        annuity = (1.0 - np.exp(-(rate + lam) * (t1 - t0))) / (rate + lam)
        discount = np.exp(-rate * t0)
        premium += survival * discount * annuity
        default += survival * discount * lam * annuity
        survival *= np.exp(-lam * (t1 - t0))
    return premium, default


def bootstrap_hazards(p, spreads=None):
    """Piecewise-constant hazard rates implied by a par CDS curve."""
    m, quoted, _ = _curve(p)
    curve = quoted if spreads is None else np.asarray(spreads, dtype=float)
    rate, recovery = float(p.risk_free), float(p.recovery)
    hazard = np.zeros(m.size)
    for j in range(m.size):
        def residual(x):
            trial = hazard.copy()
            trial[j] = x
            premium, default = leg_integrals(m, trial, m[j], rate)
            return premium * curve[j] - (1.0 - recovery) * default

        upper = 1.0
        while residual(upper) * residual(1e-9) > 0.0 and upper < 1000.0:
            upper *= 2.0
        hazard[j] = brentq(residual, 1e-9, upper, xtol=1e-13, rtol=1e-13)
    return hazard


def average_hazards(p, spreads=None):
    """Average hazard over the life of each maturity: -ln Q(m) / m.

    A rolling book earns the par spread of the maturity it holds and bears the
    *average* expected loss rate over that maturity, so these are the hazards
    that enter the carry calculation (the forward hazards drive the pricing).
    """
    m = np.asarray(p.maturities, dtype=float)
    hazard = bootstrap_hazards(p, spreads)
    edges = np.concatenate([[0.0], m[:-1]])
    survival = np.exp(-np.cumsum(hazard * (m - edges)))
    return -np.log(np.maximum(survival, 1e-12)) / m


def durations(p):
    """Modified duration of each maturity of the credit curve."""
    m, quoted, _ = _curve(p)
    return m / (1.0 + quoted)


def package_weights(p):
    """Matrix of duration-neutral flattener packages, one per short maturity."""
    D = durations(p)
    K = D.size
    P = np.zeros((K - 1, K))
    for j in range(K - 1):
        P[j, j] = D[-1] / (D[-1] - D[j])
        P[j, -1] = -D[j] / (D[-1] - D[j])
    return P


def _moments(p):
    """Expected return and covariance of every flattener package, per period."""
    m, quoted, h = _curve(p)
    D = durations(p)
    P = package_weights(p)
    params = smooth_curve(p)
    smooth = _nelson_siegel(params, m)
    shorter = _nelson_siegel(params, np.maximum(m - h, 1e-6))
    residual = relative_value(p)
    rolldown = D * (smooth - shorter)
    hazard = average_hazards(p, smooth)
    maturity_return = quoted * h + rolldown - hazard * (1.0 - float(p.recovery)) * h
    loadings = np.vstack([np.ones(m.size), m / m[-1]]).T
    omega = np.diag([float(p.level_vol) ** 2, float(p.slope_vol) ** 2])
    cov = (D ** 2)[:, None] * (loadings @ omega @ loadings.T) * (D ** 2)[None, :]
    cov += np.diag((float(p.idio_vol) * D) ** 2)
    return P @ maturity_return, (P @ cov @ P.T) * h


def simulate(p, rng):
    """Simulate the curve factors, the roll-down and the defaults per package."""
    m, quoted, h = _curve(p)
    D = durations(p)
    P = package_weights(p)
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    K = m.size
    wb = np.full(K - 1, 1.0 / (K - 1))
    params = smooth_curve(p)
    smooth = _nelson_siegel(params, m)
    shorter = _nelson_siegel(params, np.maximum(m - h, 1e-6))
    carry = quoted * h + D * (smooth - shorter)
    hazard = average_hazards(p, smooth)
    loadings = np.vstack([np.ones(K), m / m[-1]]).T
    vols = np.array([float(p.level_vol), float(p.slope_vol)])
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        factors = rng.standard_normal((n, 2)) * vols[None, :] * np.sqrt(h)
        shock = (factors @ loadings.T) * D[None, :]
        shock += rng.standard_normal((n, K)) * float(p.idio_vol) * np.sqrt(h) * D[None, :]
        defaulted = (rng.random((n, K)) < hazard[None, :] * h).astype(float) * (1.0 - float(p.recovery))
        maturity_return = carry[None, :] + shock - defaulted
        package_return = maturity_return @ P.T
        r[t] = package_return @ w
        rb[t] = package_return @ wb
    maturity_weights = P.T @ w
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "net_duration": float(maturity_weights @ D),
            "rv_carry_weighted": float(w @ (P @ (quoted - smooth)) * p.ppy),
            "avg_hazard_10y": float(hazard[-1]),
            "max_package_leverage": float(np.abs(P).sum(axis=1).max()),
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
        "index": 15,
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
