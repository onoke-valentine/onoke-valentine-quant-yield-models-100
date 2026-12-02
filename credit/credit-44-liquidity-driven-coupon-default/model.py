"""Liquidity-Driven Coupon Default

Prices default risk on the ten-name universe with a liquidity-based
structural model in the spirit of Kim, Ramaswamy and Sundaresan: every
firm pays the coupon on its debt out of a cash buffer that its assets
replenish with a noisy cash flow, and it defaults the moment the buffer is
exhausted, even though its assets still exceed its debt; at maturity only
the asset value plus whatever buffer is left is available to repay the
face value. The model computes each name's default probability by
simulating the asset value and the buffer jointly; the market quotes every
name from the Merton distance to default, which ignores the liquidity
channel altogether. Firms with a coupon burden above their cash
generation and a thin buffer are far riskier than their distance to
default suggests, while cash-generative firms with large reserves are
safer, so the long-only mean-variance book underweights the former and
overweights the latter; the benchmark is the equal-weighted book on
identical Gaussian-copula scenarios.

Model 44 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-44-liquidity-driven-coupon-default"
TITLE = "Liquidity-Driven Coupon Default"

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
    'coupon_rate': (5.0, 4.0, 5.0, 6.0, 4.0, 5.0, 4.0, 4.0, 4.0, 4.0),
    'payout_ratio': (4.0, 4.0, 4.5, 3.3, 4.2, 2.6, 1.9, 2.1, 2.0, 2.3),
    'cash_buffer': (0.08, 0.08, 0.08, 0.08, 0.1, 0.07, 0.06, 0.06, 0.06, 0.06),
    'cashflow_vol': 0.02,
    'debt_maturity': 2.0,
    'liq_paths': 40000,
    'liq_seed': 11,
    'risk_premium': 0.5,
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

_PD_CACHE: dict = {}


def merton_default_probability(p, k):
    """Merton probability that the asset value is below face at maturity, the market's pricing model."""
    sigma, face = float(p.asset_vols[k]), float(p.leverage[k])
    mu = float(p.asset_drift)
    T = float(p.debt_maturity)
    b = (np.log(1.0 / face) + (mu - 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return float(norm.cdf(-b))


def liquidity_default_probability(p, k):
    """Probability that obligor k exhausts its cash buffer before maturity or cannot repay face at maturity.

    Returns the total probability and the share of it attributable to the liquidity event.
    """
    n, T, h = int(p.liq_paths), float(p.debt_maturity), 1.0 / 12.0
    steps = max(1, int(round(T / h)))
    sigma, face = float(p.asset_vols[k]), float(p.leverage[k])
    mu = float(p.asset_drift)
    delta, coupon, buf0, cf = (float(p.payout_ratio[k]) / 100.0, float(p.coupon_rate[k]) / 100.0,
                               float(p.cash_buffer[k]), float(p.cashflow_vol))
    rng = np.random.default_rng(int(p.liq_seed) + k)
    ln_v = np.zeros(n)
    buf = np.full(n, buf0)
    alive = np.ones(n, dtype=bool)
    illiquid = np.zeros(n, dtype=bool)
    for _ in range(steps):
        ln_v += (mu - 0.5 * sigma ** 2) * h + sigma * np.sqrt(h) * rng.standard_normal(n)
        cash = delta * np.exp(ln_v) - coupon * face                          # cash generation minus coupon
        buf = buf + cash * h + cf * np.sqrt(h) * rng.standard_normal(n)
        hit = alive & (buf < 0.0)
        illiquid |= hit
        alive &= ~hit
    insolvent = alive & (np.exp(ln_v) + np.maximum(buf, 0.0) < face)
    return float((illiquid | insolvent).mean()), float(illiquid.mean())


def _pd_key(p):
    return (tuple(map(float, p.asset_vols)), tuple(map(float, p.leverage)), tuple(map(float, p.coupon_rate)),
            tuple(map(float, p.payout_ratio)), tuple(map(float, p.cash_buffer)), float(p.cashflow_vol),
            float(p.debt_maturity), float(p.asset_drift), int(p.liq_paths), int(p.liq_seed))


def default_probabilities(p):
    """Liquidity-model and Merton default probabilities over the debt's life (cached), and the illiquid share."""
    key = _pd_key(p)
    if key not in _PD_CACHE:
        K = len(p.asset_vols)
        liq = np.array([liquidity_default_probability(p, k) for k in range(K)])
        _PD_CACHE[key] = (liq[:, 0], np.array([merton_default_probability(p, k) for k in range(K)]), liq[:, 1])
    return _PD_CACHE[key]


def liquidity_hazard(p):
    """Constant hazard that reproduces the liquidity-model default probability over the debt's life."""
    pd = np.clip(default_probabilities(p)[0], 1e-12, 0.999)
    return -np.log1p(-pd) / float(p.debt_maturity)


def merton_hazard(p):
    """Constant hazard that reproduces the Merton default probability over the debt's life."""
    pd = np.clip(default_probabilities(p)[1], 1e-12, 0.999)
    return -np.log1p(-pd) / float(p.debt_maturity)


def _period_pd(p):
    """Per-period default probability under the liquidity-model hazard."""
    return -np.expm1(-liquidity_hazard(p) / float(p.ppy))


def quoted_spreads(p):
    """Market quotes: LGD times the Merton annual default probability, times a flat premium."""
    return float(p.lgd) * (-np.expm1(-merton_hazard(p))) * (1.0 + float(p.risk_premium))


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under the liquidity-model hazards."""
    s = quoted_spreads(p)
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    pd = _period_pd(p)
    mu = s * h - pd * lgd
    v = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2) + (float(p.mtm_vol) ** 2) * h * np.eye(v.size)
    return mu, S


def simulate(p, rng):
    """Gaussian-copula simulation of liquidity-driven defaults; model vs equal weight."""
    spread = quoted_spreads(p)
    lgd, h = float(p.lgd), 1.0 / float(p.ppy)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * float(p.mtm_vol) * np.sqrt(h)
    liq, merton, illiq = default_probabilities(p)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "liquidity_PD_weighted": float(w @ liq),
            "merton_PD_weighted": float(w @ merton),
            "pd_ratio_weighted": float(w @ (liq / merton)),
            "illiquid_share_weighted": float(w @ illiq),
            "spread_carry": float(w @ spread),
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
        "index": 44,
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
