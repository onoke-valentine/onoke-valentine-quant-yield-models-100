"""CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion

Runs the CDS–cash basis of ten names: buy the cash bond, buy CDS
protection and earn the asset-swap spread minus the CDS premium while the
basis mean-reverts. Each basis follows a correlated Ornstein–Uhlenbeck process,
so the expected return of a basis position is its carry plus the duration-scaled
reversion pull towards the long-run level, minus a small residual default loss.
The model concentrates on the names whose basis is furthest from its mean per
unit of basis volatility.

Model 25 of 100 in the ``Credit Derivative Optimization`` family of the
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

FAMILY = "credit"
SLUG = "credit-25-cds-cash-basis-ornstein-uhlenbeck"
TITLE = "CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 36,
    'basis_now': (1.2, -0.8, 1.6, -0.35, 2.1, -1.4, 0.9, 1.5, -0.6, 1.8),
    'basis_mean': (0.15, 0.2, 0.1, 0.25, 0.05, 0.15, 0.2, 0.1, 0.25, 0.15),
    'basis_kappa': (1.8, 2.6, 1.5, 3.2, 2.0, 3.0, 2.4, 1.6, 3.6, 2.2),
    'basis_vol': (0.42, 0.55, 0.38, 0.62, 0.48, 0.35, 0.5, 0.44, 0.58, 0.4),
    'basis_duration': (4.0, 5.5, 3.5, 6.0, 4.5, 3.0, 5.0, 3.8, 6.5, 4.2),
    'cds_spreads': (2.8, 1.1, 5.5, 1.6, 7.9, 0.8, 3.9, 1.4, 6.4, 2.2),
    'lgd': 0.45,
    'hedge_residual': 0.08,
    'correlation': 0.3,
    'mtm_vol': 0.004,
    'risk_aversion': 8.0,
    'max_weight': 0.3,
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

def _basis_arrays(p):
    """Current basis, long-run level, speed, volatility, duration and intensity of every name (decimals)."""
    b0 = np.asarray(p.basis_now, dtype=float) / 100.0
    theta = np.asarray(p.basis_mean, dtype=float) / 100.0
    kappa = np.asarray(p.basis_kappa, dtype=float)
    sigma = np.asarray(p.basis_vol, dtype=float) / 100.0
    duration = np.asarray(p.basis_duration, dtype=float)
    spread = np.asarray(p.cds_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    inner = np.clip((np.exp(-spread) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    hazard = -np.log(inner)
    return b0, theta, kappa, sigma, duration, hazard


def expected_basis_path(p):
    """Expected basis of every name at the start of each period, shape (T, K), and at the horizon."""
    b0, theta, kappa, _, _, _ = _basis_arrays(p)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    t = np.arange(T) * h
    path = theta[None, :] + (b0 - theta)[None, :] * np.exp(-kappa[None, :] * t[:, None])
    end = theta + (b0 - theta) * np.exp(-kappa * T * h)
    return path, end


def expected_reversion(p):
    """Total expected convergence gain of every basis over the horizon, D_k (E[b_k(T)] - b_k(0))."""
    b0, _, _, _, duration, _ = _basis_arrays(p)
    _, end = expected_basis_path(p)
    return duration * (end - b0)


def _moments(p):
    """Per-period moments of the basis book from the exact Ornstein–Uhlenbeck expectations.

    The carry is the average expected basis over the horizon; the convergence
    gain D (E[b(T)] - b(0)) is earned once and is spread over the periods.
    """
    b0, _, _, sigma, duration, hazard = _basis_arrays(p)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    path, _ = expected_basis_path(p)
    carry = path.mean(axis=0) * h
    reversion = expected_reversion(p) * h / (T * h)
    residual = float(p.hedge_residual) * float(p.lgd) * (-np.expm1(-hazard * h))
    mu = carry + reversion - residual
    s = duration * sigma * np.sqrt(h)
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2) + (p.mtm_vol ** 2) * h * np.eye(b0.size)
    return mu, S


def ou_step(p, b, rng):
    """One exact-in-moments Ornstein–Uhlenbeck step of every basis."""
    _, theta, kappa, sigma, _, _ = _basis_arrays(p)
    h = 1.0 / float(p.ppy)
    rho = float(p.correlation)
    eps = np.sqrt(rho) * rng.standard_normal((b.shape[0], 1)) + np.sqrt(1.0 - rho) * rng.standard_normal(b.shape)
    return b + kappa[None, :] * (theta[None, :] - b) * h + sigma[None, :] * np.sqrt(h) * eps


def simulate(p, rng):
    """Simulate the basis paths, the carry, the mark-to-market and the residual default losses."""
    w = optimal_weights(p)
    b0, _, _, _, duration, hazard = _basis_arrays(p)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    K = b0.size
    wb = np.full(K, 1.0 / K)
    residual_lgd = float(p.hedge_residual) * float(p.lgd)
    pd_period = -np.expm1(-hazard * h)
    b = np.tile(b0, (n, 1))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    reversion_realised = np.zeros(K)
    for t in range(T):
        b_next = ou_step(p, b, rng)
        defaulted = (rng.random((n, K)) < pd_period[None, :]).astype(float)
        ret = b * h + duration[None, :] * (b_next - b) - residual_lgd * defaulted
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t] = ret @ w + noise
        rb[t] = ret @ wb + noise
        reversion_realised += (duration[None, :] * (b_next - b)).mean(axis=0)
        b = b_next
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "current_basis_weighted": float(w @ b0),
            "expected_reversion_weighted": float(w @ expected_reversion(p)),
            "realised_reversion_weighted": float(w @ reversion_realised),
            "residual_pd_weighted": float(w @ pd_period),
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
        "index": 25,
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
