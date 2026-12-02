"""Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing

The mirror image of model 90: a signal-driven book that *sells* at-the-money calls on the equal-weighted benchmark when the GARCH forecast of benchmark volatility is below the constant implied volatility, collecting the premium and paying max(r_b, 0).  Selling insurance when it is expensive earns the variance risk premium in calm periods and gives it back in rallies; the short call is also a short-delta position that hedges part of the book's benchmark exposure, so the overlay adds the premium to the expected return and lowers the volatility, and the Sharpe ratio rises sharply - the benchmark is Gaussian and implied volatility is constant, so the short calls are never surprised by a fat tail - at the price of a negatively skewed return distribution.  The model reports the overlay P&L in the best five percent of benchmark months, where the short calls hurt most.

Model 98 of 100 in the ``Portfolio Optimization`` family of the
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


FAMILY = "portfolio"
SLUG = "portfolio-98-covered-call-variance-risk-premium-overlay"
TITLE = "Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 2000,
    'seed': 7,
    'ppy': 12,
    'T': 36,
    'mus': (0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028),
    'vols': (0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045),
    'betas': (1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1),
    'factor_vol': 0.15,
    'risk_aversion': 8.0,
    'max_weight': 0.4,
    'drift_persistence': 0.9,
    'drift_sd': 0.04,
    'signal_snr': 1.5,
    'garch_alpha': 0.06,
    'garch_beta': 0.88,
    'implied_vol_premium': 0.1,
    'hedge_scale': 1.0,
    'hedge_trigger': 0.25,
    'max_hedge': 1.0,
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

def _asset_inputs(p):
    """Expected returns, volatilities, factor betas and idiosyncratic volatilities."""
    mu = np.asarray(p.mus, dtype=float)
    vols = np.asarray(p.vols, dtype=float)
    betas = np.asarray(p.betas, dtype=float)
    idio = np.sqrt(np.maximum(vols ** 2 - (betas * float(p.factor_vol)) ** 2, 1e-10))
    return mu, vols, betas, idio


def _covariance(p):
    """Annual one-factor covariance matrix of the asset classes."""
    _, _, betas, idio = _asset_inputs(p)
    b = betas * float(p.factor_vol)
    return np.outer(b, b) + np.diag(idio ** 2)


def _moments(p):
    """Per-period moments implied by the one-factor model."""
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    return mu * h, _covariance(p) * h

def _project_capped_simplex(W, cap, iters=48):
    """Project each row of ``W`` onto {sum w = 1, 0 <= w <= cap}.

    The projection is min(max(v + tau, 0), cap) where tau is the unique root of
    sum_k min(max(v_k + tau, 0), cap) = 1; the shifted-and-clipped sum increases
    continuously from 0 (tau = -max v) to K cap (tau = cap - min v), so that
    interval brackets the root for every row and bisection converges to it.
    """
    lo, hi = -W.max(axis=1), cap - W.min(axis=1)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = np.clip(W + mid[:, None], 0.0, cap).sum(axis=1)
        under = s < 1.0
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return np.clip(W + (0.5 * (lo + hi))[:, None], 0.0, cap)

def _mv_rows(mu, S, gamma, cap, iters=80):
    """Vectorised capped long-only mean-variance: one row of ``mu`` per scenario.

    Projected gradient with step 1/L, L = gamma * lambda_max(S), run for ``iters``
    iterations on all rows simultaneously; every row is projected onto the capped
    simplex at every step, so the result is feasible row by row.
    """
    n, K = mu.shape
    W = np.full((n, K), 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        G = -(mu - gamma * (Y @ S))
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W

def _dynamic_outcome(p, r, rb, w, extra):
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    mu, *_ = _asset_inputs(p)
    wb = np.full(mu.size, 1.0 / mu.size)
    extra = dict(extra)
    extra.setdefault("active_share", float(np.abs(w - wb).sum()))
    extra["sharpe_uplift"] = float(stats["sharpe"] - bench["sharpe"])
    return Outcome(r=r, rb=rb, w=w, extra=extra)

def _risky_book(p, signal):
    """The signal-driven capped mean-variance book on the unconditional covariance (the risky leg)."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))

from scipy.stats import norm


def atm_forward_option_premium(sigma, tau, drift):
    """Black price of an at-the-forward call or put per unit of notional (zero rates, strike = forward).

    With forward F = 1 + drift * tau and strike K = 1, d1 = [ln F + sigma^2 tau / 2] / (sigma sqrt(tau)),
    d2 = d1 - sigma sqrt(tau); the call is F N(d1) - N(d2) and the put is N(-d2) - F N(-d1).  Pricing on
    the forward removes the benchmark's expected return from the comparison, so the implied volatility
    is the only difference between the option's price and its expected payoff under the model.
    """
    F = 1.0 + float(drift) * float(tau)
    sd = float(sigma) * np.sqrt(float(tau))
    d1 = (np.log(F) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return float(F * norm.cdf(d1) - norm.cdf(d2)), float(norm.cdf(-d2) - F * norm.cdf(-d1))


def benchmark_volatility(p):
    """Unconditional annual volatility of the equal-weighted benchmark."""
    S = _covariance(p)
    K = S.shape[0]
    wb = np.full(K, 1.0 / K)
    return float(np.sqrt(wb @ S @ wb))


def call_notional(forecast_vol, implied_vol, trigger, max_hedge):
    """Notional of calls sold per unit of wealth: zero above implied vol, rising linearly to ``max_hedge``."""
    shortfall = implied_vol / forecast_vol - 1.0
    return max_hedge * np.clip(shortfall / trigger, 0.0, 1.0)


def _simulate_overlay(p, rng, weights_fn):
    """GARCH factor simulation with a covered-call overlay on the benchmark.

    At the start of each period the model sells h_t at-the-money calls on the equal-weighted
    benchmark at the (constant) implied volatility, collects the premium, and pays
    max(r_b, 0) per unit notional at the end; the book earns its asset return plus the overlay.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    sigma_f = float(p.factor_vol)
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    z = rng.standard_normal((T, n))
    e_idio = rng.standard_normal((T, n, K))
    x = np.zeros((n, K))
    q = np.ones(n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    w_prev = np.full((n, K), 1.0 / K)
    W_path = np.zeros((T, n, K))
    H_path = np.zeros((T, n))
    overlay = np.zeros((T, n))
    sigma_b = benchmark_volatility(p)
    implied = sigma_b * (1.0 + float(p.implied_vol_premium))
    premium, _ = atm_forward_option_premium(implied, h, float(wb @ mu))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = _project_capped_simplex(weights_fn(p, t, hist[:t], signal, q, w_prev), float(p.max_weight))
        W_path[t] = W
        H = call_notional(sigma_b * np.sqrt(q), implied, float(p.hedge_trigger), float(p.max_hedge)) * float(p.hedge_scale)
        H_path[t] = H
        F = sigma_f * np.sqrt(q * h) * z[t]
        R = (mu + x) * h + betas[None, :] * F[:, None] + e_idio[t] * idio_h
        rb[t] = R @ wb
        overlay[t] = H * (premium - np.maximum(rb[t], 0.0))
        r[t] = (R * W).sum(axis=1) + overlay[t]
        hist[t] = R
        q = (1.0 - a - b) + a * z[t] ** 2 + b * q
        w_prev = W
    return r, rb, W_path, q, overlay, H_path


def _weights(p, t, hist, signal, q, w_prev):
    """Signal-driven capped mean-variance book; the overlay is sized separately from the GARCH variance."""
    return _risky_book(p, signal)


def simulate(p, rng):
    """Signal book with a covered-call overlay versus the equal-weighted book."""
    r, rb, w, q, overlay, H = _simulate_overlay(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    tail = rb >= np.quantile(rb, 0.95)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu),
                             "mean_call_notional": float(H.mean()),
                             "overlay_pnl_annual": float(overlay.mean() * float(p.ppy)),
                             "overlay_pnl_in_best_benchmark_months": float(overlay[tail].mean() * float(p.ppy)),
                             "mean_factor_variance": float(q.mean())})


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
        "index": 98,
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
