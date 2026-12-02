"""Option-Based Portfolio Insurance (OBPI)

Replicates a protective put on the risky signal book with the Black-Scholes delta: the exposure is the call delta on the book's wealth with the floor as strike and a rolling horizon, and the balance sits in cash.  Unlike CPPI's fixed multiplier, the OBPI exposure depends on moneyness, volatility and time to maturity, so the insurance tightens as the horizon approaches and when volatility rises.  The model needs scipy's normal CDF and reports drawdowns alongside the Sharpe ratio.

Model 84 of 100 in the ``Portfolio Optimization`` family of the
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
from scipy.stats import norm

FAMILY = "portfolio"
SLUG = "portfolio-84-option-based-portfolio-insurance"
TITLE = "Option-Based Portfolio Insurance (OBPI)"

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
    'cost_bps': 5.0,
    'protection_level': 0.9,
    'insurance_horizon': 1.0,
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

def _simulate_wealth_cash(p, rng, weights_fn):
    """Latent-drift signal with strategy-wealth feedback, proportional costs and an explicit cash leg.

    Unlike `_simulate_wealth`, the book returned by `weights_fn` is NOT re-projected onto the capped
    simplex: each rule returns risky weights that already respect the cap and a cash balance
    1 - exposure, so sum(W) == 1 still holds and cash earns nothing.

    wealth_{t} = wealth_{t-1} (1 + r_t - cost_bps * sum_k |w_{t,k} - w_{t-1,k}| / 2); the
    benchmark pays no costs and is equal-weighted on the same shocks and drift.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    cost = float(p.cost_bps) / 1e4
    S = _covariance(p)
    L = np.linalg.cholesky(S * h)
    shocks = rng.standard_normal((T, n, K)) @ L.T
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    wb = np.full(K, 1.0 / K)
    x = np.zeros((n, K))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    turnover = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    W_path = np.zeros((T, n, K))
    wealth_path = np.zeros((T, n))
    peak_path = np.zeros((T, n))
    w_prev = np.full((n, K), 1.0 / K)
    wealth = np.ones(n)
    peak = np.ones(n)
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = np.asarray(weights_fn(p, t, hist[:t], signal, wealth, peak, w_prev), dtype=float)
        W_path[t] = W
        turnover[t] = 0.5 * np.abs(W - w_prev).sum(axis=1)
        R = (mu + x) * h + shocks[t]
        gross = (R * W).sum(axis=1)
        r[t] = gross - cost * turnover[t]
        rb[t] = R @ wb
        hist[t] = R
        wealth = wealth * (1.0 + r[t])
        peak = np.maximum(peak, wealth)
        wealth_path[t] = wealth
        peak_path[t] = peak
        w_prev = W
    return r, rb, W_path, wealth_path, peak_path, turnover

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
    """The unscaled signal-driven capped mean-variance book (the risky leg of every rule here)."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))


def _blend(W_risky, exposure):
    """Scale the risky leg by the exposure; the balance 1 - exposure sits in zero-return cash.

    The returned book has K columns summing to the exposure, and the simulator applies the
    asset returns only to the risky part (`gross = R @ W`), so cash earns exactly nothing.
    """
    return W_risky * exposure[:, None]


def exposure_of(W):
    """Risky exposure of a blended book: the sum of its weights (the rest is cash)."""
    return W.sum(axis=1)

def obpi_exposure(wealth, peak, level, years_to_maturity, sigma):
    """Option-based portfolio insurance exposure: the Black-Scholes delta of a call on the risky book.

    With floor F = level * peak and risky value S = wealth, the insured payoff is
    max(S_T, F) + max(S_T - F, 0) = F + call(S, K = F); the replicating portfolio holds
    N(d1) units of the risky asset per unit of wealth, with d1 = [ln(S/F) + (sigma^2/2) tau] / (sigma sqrt(tau)).
    """
    tau = max(float(years_to_maturity), 1e-6)
    F = float(level) * peak
    moneyness = np.log(np.maximum(wealth, 1e-12) / np.maximum(F, 1e-12))
    d1 = (moneyness + 0.5 * sigma ** 2 * tau) / (sigma * np.sqrt(tau))
    return np.clip(norm.cdf(d1), 0.0, 1.0)


def _weights(p, t, hist, signal, wealth, peak, w_prev, cache=None):
    """OBPI allocation: hold the Black-Scholes delta of the implicit call, the rest in cash."""
    W_risky = _risky_book(p, signal)
    mu, vols, betas, idio = _asset_inputs(p)
    sigma = np.sqrt(float(p.factor_vol) ** 2 * (betas @ W_risky[0]) ** 2 + (idio ** 2) @ (W_risky[0] ** 2))
    remaining = float(p.insurance_horizon) * (1.0 - t / float(p.T))
    exposure = obpi_exposure(wealth, peak, float(p.protection_level), max(remaining, 0.05), sigma)
    if cache is not None:
        cache.append(float(exposure.mean()))
    return _blend(W_risky, exposure)


def simulate(p, rng):
    """OBPI-insured signal strategy, net of costs, versus the equal-weighted book."""
    cache = []
    r, rb, w, wealth, peak, turnover = _simulate_wealth_cash(p, rng, lambda p, t, h, s, wl, pk, wp: _weights(p, t, h, s, wl, pk, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    path = np.cumprod(1.0 + r, axis=0)
    dd = 1.0 - path / np.maximum.accumulate(path, axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_exposure": float(np.mean(cache)),
                             "mean_drawdown": float(dd.mean()), "max_drawdown_mean": float(dd.max(axis=0).mean()),
                             "annual_turnover": float(turnover.mean() * float(p.ppy))})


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
        "index": 84,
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
