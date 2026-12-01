"""Leland Endogenous-Default-Barrier Credit Portfolio

Uses the Leland (1994) structural model in which the default barrier is
not a covenant but an optimal decision: equity holders service the perpetual
coupon as long as the equity has value and default when the firm value reaches
the barrier that satisfies value matching and smooth pasting. The barrier is a
closed-form function of the coupon, the tax rate, the payout rate and the
asset volatility, so firms with identical leverage but different coupons
default at different points. The market quotes spreads from the Merton model
(default only at maturity at face value); the model's first-passage
probabilities to the endogenous barrier are lower for moderately couponed
firms, and the mean-variance book buys the names where the Merton quote
overstates the default probability most.

Model 33 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-33-leland-endogenous-default-barrier"
TITLE = "Leland Endogenous-Default-Barrier Credit Portfolio"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'asset_vols': (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1),
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'coupon_rate': (0.0711, 0.0641, 0.0689, 0.0672, 0.0707, 0.0665, 0.0705, 0.068, 0.0688, 0.0649),
    'asset_drift': 0.04,
    'payout_rate': 0.04,
    'risk_free_rate': 0.04,
    'tax_rate': 0.25,
    'horizon': 1.0,
    'lgd': 0.45,
    'correlation': 0.18,
    'risk_premium': 0.25,
    'mtm_vol': 0.02,
    'risk_aversion': 6.0,
    'max_weight': 0.35,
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

def _moments(p):
    """Per-period mean vector and one-factor covariance of the default-risky book."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S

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

def _copula_losses(p, rng, pd_period, lgd, books, n, T):
    """Portfolio losses of several books on one shared copula draw.

    Obligor k defaults in a period when its standardised asset shock
    a_k = sqrt(rho) Z + sqrt(1-rho) eps_k falls below -Phi^-1(1 - pd_k).
    ``books`` maps a label to a weight vector; every book is evaluated on the
    same scenarios so that the model/benchmark comparison is fair.
    """
    K = pd_period.size
    threshold = norm.isf(pd_period)
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    z = rng.standard_normal((T, n))
    out = {label: np.zeros((T, n)) for label in books}
    for t in range(T):
        asset = a_rho * z[t][:, None] + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -threshold[None, :]).astype(float)
        for label, w in books.items():
            out[label][t] = defaulted @ (np.asarray(w, dtype=float) * lgd)
    return out

def simulate(p, rng):
    """Monte-Carlo of the default-risky bond book under a Gaussian copula."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted": float(w @ pd),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "UL_annual": float(losses["model"].std() * np.sqrt(p.ppy)),
            "spread_carry": float(w @ spread),
        },
    )

def root_exponent(p):
    """Positive root a1 of 1/2 sigma^2 a (a - 1) + (r - delta) a - r = 0 for every name."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    r, d = float(p.risk_free_rate), float(p.payout_rate)
    return 0.5 + (r - d) / sigma ** 2 + np.sqrt(((r - d) / sigma ** 2 - 0.5) ** 2 + 2.0 * r / sigma ** 2)


def coupon(p):
    """Annual coupon dollars of every name on a unit firm value."""
    return np.asarray(p.coupon_rate, dtype=float) * np.asarray(p.leverage, dtype=float)


def endogenous_barrier(p):
    """Leland smooth-pasting barrier V_B = a1 (1 - tau) C / (r (1 + a1)) of every name."""
    a1 = root_exponent(p)
    return a1 * (1.0 - float(p.tax_rate)) * coupon(p) / (float(p.risk_free_rate) * (1.0 + a1))


def equity_value(p, k, V):
    """Leland equity value of name k at firm value V (scalar or array)."""
    a1 = float(root_exponent(p)[k])
    r, tau = float(p.risk_free_rate), float(p.tax_rate)
    after_tax = (1.0 - tau) * float(coupon(p)[k]) / r
    v_b = float(endogenous_barrier(p)[k])
    V = np.asarray(V, dtype=float)
    return V - after_tax + (after_tax - v_b) * (V / v_b) ** (-a1)


def first_passage_survival(sigma, barrier, drift, t):
    """Black-Cox survival of a unit firm value above ``barrier`` for ``t`` years."""
    nu = drift - 0.5 * sigma ** 2
    b = np.log(barrier)
    hit = norm.cdf((b - nu * t) / (sigma * np.sqrt(t))) + np.exp(2.0 * nu * b / sigma ** 2) * norm.cdf((b + nu * t) / (sigma * np.sqrt(t)))
    return 1.0 - float(hit)


def annual_pd(p):
    """First-passage default probability over the horizon at the endogenous barrier."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    drift = float(p.asset_drift) - float(p.payout_rate)
    out = np.array([1.0 - first_passage_survival(s, b, drift, float(p.horizon))
                    for s, b in zip(sigma, endogenous_barrier(p))])
    return np.clip(out, 1e-10, 0.999)


def _hazard(p):
    return -np.log1p(-annual_pd(p)) / float(p.horizon)


def _period_pd(p):
    return -np.expm1(-_hazard(p) / float(p.ppy))


def market_pd(p):
    """Merton (default-at-maturity, at face value) probability used by the market."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return norm.cdf(-dd)


def quoted_spreads(p):
    return float(p.lgd) * market_pd(p) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted spreads (decimal), LGD and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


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
        "index": 33,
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
