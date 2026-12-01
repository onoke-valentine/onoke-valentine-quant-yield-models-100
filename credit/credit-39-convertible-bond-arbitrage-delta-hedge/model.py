"""Convertible-Bond Arbitrage with Delta Hedging

Values ten convertible bonds as a risky straight bond plus a
conversion-ratio call on the stock (the Merton-Ingersoll decomposition), and
runs the classic convertible-arbitrage trade: buy the convertible, short the
model delta of the stock, finance at the risk-free rate. The hedged position
earns the credit spread on the bond floor net of the stock-borrow fee, plus
the gamma-scalping profit that arises because the market prices the embedded
option with a stale volatility that is too low for some issuers and too high
for others, minus default losses net of the short-stock gain and minus
credit-spread and realised-variance noise. A long-only mean-variance book
overweights the convertibles whose stale volatility is furthest below the
truth; the benchmark is the equal-weighted hedged book on identical stock and
default scenarios.

Model 39 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-39-convertible-bond-arbitrage-delta-hedge"
TITLE = "Convertible-Bond Arbitrage with Delta Hedging"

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
    'coupons': (5.0, 4.5, 4.0, 4.0, 3.5, 3.5, 3.0, 3.0, 2.5, 2.5),
    'conversion_premium': (0.25, 0.2, 0.3, 0.15, 0.2, 0.25, 0.1, 0.15, 0.2, 0.1),
    'face': 100.0,
    'spot': 100.0,
    'maturity': 4.0,
    'risk_free': 0.03,
    'dividend_yield': 0.0,
    'market_vol_multiple': (0.7, 0.95, 0.75, 1.1, 0.8, 1.05, 0.85, 1.15, 0.9, 1.0),
    'stale_scale': 1.0,
    'borrow_fee': 0.005,
    'recovery': 0.35,
    'default_stock_drop': 0.8,
    'spread_vol_mult': 0.25,
    'spread_floor_vol': 0.01,
    'spread_duration': 3.0,
    'hedge_noise_scale': 1.0,
    'correlation': 0.3,
    'default_correlation': 0.18,
    'risk_aversion': 4.0,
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

def _cb_inputs(p):
    """Static inputs of every convertible: conversion ratio, coupon, spread, volatility, stock, rates."""
    face, spot = float(p.face), float(p.spot)
    kappa = face / (spot * (1.0 + np.asarray(p.conversion_premium, dtype=float)))
    coupon = np.asarray(p.coupons, dtype=float) / 100.0 * face
    spread = np.asarray(p.spreads, dtype=float) / 100.0
    sigma = np.asarray(p.asset_vols, dtype=float)
    return face, spot, float(p.risk_free), float(p.maturity), float(p.dividend_yield), kappa, coupon, spread, sigma


def bond_floor(p):
    """Risky straight-bond value of every convertible: coupons and face discounted at r + s."""
    face, _, r, T, _, _, coupon, spread, _ = _cb_inputs(p)
    years = np.arange(1, int(round(T)) + 1, dtype=float)
    y = r + spread
    return (coupon[:, None] * np.exp(-y[:, None] * years[None, :])).sum(axis=1) + face * np.exp(-y * T)


def _d1_d2(S, K, sigma, r, T, q):
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol
    return d1, d1 - vol


def cb_price(p, S, sigma=None):
    """Model value of every convertible at stock price S (scalar or one price per convertible)."""
    face, _, r, T, q, kappa, _, _, sig = _cb_inputs(p)
    sigma = sig if sigma is None else np.asarray(sigma, dtype=float)
    S = np.broadcast_to(np.asarray(S, dtype=float), kappa.shape)
    K = face / kappa
    d1, d2 = _d1_d2(S, K, sigma, r, T, q)
    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return bond_floor(p) + kappa * call


def _default_hazard(p):
    """Annual default intensity implied by the Merton distance to default of the shared universe."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def hedged_moments(p):
    """Per-name carry, gamma-scalping alpha, noise volatilities and default loss of the hedged convertibles."""
    face, spot, r, T, q, kappa, _, spread, sigma = _cb_inputs(p)
    m = np.asarray(p.market_vol_multiple, dtype=float) * float(p.stale_scale)
    K = face / kappa
    d1, d2 = _d1_d2(spot, K, sigma, r, T, q)
    floor = bond_floor(p)
    value = floor + kappa * (spot * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    market = cb_price(p, spot, sigma * m)
    delta = kappa * norm.cdf(d1)
    gamma = kappa * norm.pdf(d1) / (spot * sigma * np.sqrt(T))
    unit = 0.5 * gamma * spot ** 2 / value                       # P&L per unit of variance gap, as a share of value
    carry = spread * floor / value - float(p.borrow_fee) * delta * spot / value
    volgap = unit * (sigma ** 2 - (sigma * m) ** 2)
    noise_vol = unit * sigma ** 2 * np.sqrt(2.0) * float(p.hedge_noise_scale)
    spread_vol = (np.maximum(float(p.spread_floor_vol), float(p.spread_vol_mult) * spread)
                  * float(p.spread_duration) * floor / value)
    hazard = _default_hazard(p)
    pd_annual = -np.expm1(-hazard)
    default_loss = (1.0 - float(p.recovery)) - float(p.default_stock_drop) * delta * spot / value
    return {
        "value": value, "market": market, "floor": floor, "delta": delta, "gamma": gamma,
        "mispricing": value / market - 1.0, "carry": carry, "volgap": volgap, "noise_vol": noise_vol,
        "spread_vol": spread_vol, "hazard": hazard, "pd_annual": pd_annual, "default_loss": default_loss,
    }


def _moments(p):
    """Per-period expected return and covariance of the hedged convertible book."""
    m = hedged_moments(p)
    h = 1.0 / float(p.ppy)
    rho = float(p.correlation)
    mu = m["carry"] + m["volgap"] - m["pd_annual"] * m["default_loss"]
    v = np.sqrt(m["noise_vol"] ** 2 + m["spread_vol"] ** 2)
    S = rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2)
    S += np.diag(m["pd_annual"] * (1.0 - m["pd_annual"]) * m["default_loss"] ** 2)
    return mu * h, S * h


def simulate(p, rng):
    """Delta-hedged convertible book versus the equal-weighted hedged book on identical scenarios."""
    m = hedged_moments(p)
    w = optimal_weights(p)
    K = m["carry"].size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    pd_period = -np.expm1(-m["hazard"] * h)
    threshold = norm.isf(pd_period)
    rho, rho_d = float(p.correlation), float(p.default_correlation)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        a = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
        a_s = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
        asset = np.sqrt(rho_d) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho_d) * rng.standard_normal((n, K))
        defaulted = (asset < -threshold[None, :]).astype(float)
        pnl = (m["volgap"] * h + m["noise_vol"] * np.sqrt(h) * a
               - m["spread_vol"] * np.sqrt(h) * a_s
               - m["default_loss"] * defaulted + m["carry"] * h)
        r[t] = pnl @ w
        rb[t] = pnl @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "model_value": float(w @ m["value"]),
            "market_price": float(w @ m["market"]),
            "mispricing": float(w @ m["mispricing"]),
            "delta": float(w @ m["delta"]),
            "credit_carry": float(w @ m["carry"]),
            "volgap_alpha": float(w @ m["volgap"]),
            "PD_annual": float(w @ m["pd_annual"]),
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
        "index": 39,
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
