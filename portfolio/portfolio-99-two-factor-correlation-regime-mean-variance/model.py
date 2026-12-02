"""Two-Factor Correlation-Regime Mean-Variance Allocation

Adds a second common factor - a growth/credit cycle factor loaded by EM equity, high yield, commodities and REITs - with its own GARCH(1,1) variance, so that the correlations *between* groups of assets move over time instead of only the overall level of risk.  The signal-updated mean-variance book is re-solved every month on each scenario's two-factor covariance: when the second factor's variance is high the four sensitive assets become more correlated with each other and the optimiser diversifies away from them, lowering the book's exposure to that factor.  The model reports the exposure to each factor and both variance paths.

Model 99 of 100 in the ``Portfolio Optimization`` family of the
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
SLUG = "portfolio-99-two-factor-correlation-regime-mean-variance"
TITLE = "Two-Factor Correlation-Regime Mean-Variance Allocation"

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
    'second_factor_vol': 0.08,
    'betas_second': (0.0, 0.6, 0.7, 0.3, 0.5, 0.4, 0.0, 0.0),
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

def _asset_inputs_two_factor(p):
    """Expected returns, factor loadings on both factors and idiosyncratic volatilities of the two-factor universe."""
    mu = np.asarray(p.mus, dtype=float)
    vols = np.asarray(p.vols, dtype=float)
    b1 = np.asarray(p.betas, dtype=float)
    b2 = np.asarray(p.betas_second, dtype=float)
    idio = np.sqrt(np.maximum(vols ** 2 - (b1 * float(p.factor_vol)) ** 2 - (b2 * float(p.second_factor_vol)) ** 2, 1e-10))
    return mu, vols, b1, b2, idio


def two_factor_covariance_rows(b1, b2, idio, q1, q2, sigma1, sigma2):
    """Scenario covariances Sigma_n = q1_n sigma1^2 b1 b1' + q2_n sigma2^2 b2 b2' + diag(idio^2), shape (n, K, K)."""
    K = b1.size
    S = (q1 * sigma1 ** 2)[:, None, None] * np.outer(b1, b1)[None, :, :]
    S = S + (q2 * sigma2 ** 2)[:, None, None] * np.outer(b2, b2)[None, :, :]
    S[:, np.arange(K), np.arange(K)] += idio ** 2
    return S


def _simulate_two_factor(p, rng, weights_fn):
    """Latent drift + signal + two GARCH factor variances (q1, q2), re-optimised every period.

    Asset returns are r_k = h (mu_k + x_k) + b1_k F1 + b2_k F2 + eps_k with F_i = sigma_i sqrt(q_i h) z_i
    and q_i following independent GARCH(1,1) recursions; the model observes (q1, q2) before choosing the book.
    ``weights_fn(p, t, hist, signal, q1, q2, w_prev) -> (n, K)``.
    """
    mu, vols, b1, b2, idio = _asset_inputs_two_factor(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    s1, s2 = float(p.factor_vol), float(p.second_factor_vol)
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    z1 = rng.standard_normal((T, n))
    z2 = rng.standard_normal((T, n))
    e_idio = rng.standard_normal((T, n, K))
    x = np.zeros((n, K))
    q1, q2 = np.ones(n), np.ones(n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    w_prev = np.full((n, K), 1.0 / K)
    W_path = np.zeros((T, n, K))
    Q1_path, Q2_path = np.zeros((T, n)), np.zeros((T, n))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = _project_capped_simplex(np.asarray(weights_fn(p, t, hist[:t], signal, q1, q2, w_prev), dtype=float), float(p.max_weight))
        W_path[t] = W
        Q1_path[t], Q2_path[t] = q1, q2
        F1 = s1 * np.sqrt(q1 * h) * z1[t]
        F2 = s2 * np.sqrt(q2 * h) * z2[t]
        R = (mu + x) * h + b1[None, :] * F1[:, None] + b2[None, :] * F2[:, None] + e_idio[t] * idio_h
        r[t] = (R * W).sum(axis=1)
        rb[t] = R @ wb
        hist[t] = R
        q1 = (1.0 - a - b) + a * z1[t] ** 2 + b * q1
        q2 = (1.0 - a - b) + a * z2[t] ** 2 + b * q2
        w_prev = W
    return r, rb, W_path, Q1_path, Q2_path


def _mv_rows_cov(forecast, S, gamma, cap, iters=150):
    """Capped long-only mean-variance (FISTA) when every scenario has its own covariance S_n."""
    n, K = forecast.shape
    W = np.full((n, K), 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        SY = np.einsum("nij,nj->ni", S, Y)
        G = -(forecast - gamma * SY)
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W

def _weights(p, t, hist, signal, q1, q2, w_prev, cache=None):
    """Signal-updated mean-variance on the two-factor GARCH covariance of each scenario."""
    mu, vols, b1, b2, idio = _asset_inputs_two_factor(p)
    forecast = (mu[None, :] + signal) / float(p.ppy)
    h = 1.0 / float(p.ppy)
    S = two_factor_covariance_rows(b1, b2, idio, q1, q2, float(p.factor_vol), float(p.second_factor_vol)) * h
    if cache is not None:
        cache.append(float(np.mean(q2)))
    return _mv_rows_cov(forecast, S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Two-factor GARCH mean-variance with a signal forecast versus the equal-weighted book."""
    cache = []
    r, rb, w, q1, q2 = _simulate_two_factor(p, rng, lambda p, t, h_, s, a_, b_, wp: _weights(p, t, h_, s, a_, b_, wp, cache))
    mu, vols, b1, b2, idio = _asset_inputs_two_factor(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "first_factor_exposure": float(w_avg @ b1),
                             "second_factor_exposure": float(w_avg @ b2),
                             "mean_second_factor_variance": float(q2.mean()), "mean_first_factor_variance": float(q1.mean())})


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
        "index": 99,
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
