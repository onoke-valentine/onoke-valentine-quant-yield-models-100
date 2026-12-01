"""Saddlepoint Credit-VaR Tail-Aware Allocation

Allocates a credit book on a tail-risk budget instead of variance.
The portfolio loss is a Bernoulli mixture: defaults are driven by a one-factor
Gaussian model with obligor-specific factor loadings, so the cumulant
generating function of the loss is a one-dimensional Gauss-Hermite integral
with closed-form derivatives. The Lugannani-Rice saddlepoint approximation
turns it into tail probabilities and a 99.5% expected shortfall at a
fraction of the cost of a Monte Carlo, and that expected shortfall is the
risk term of the allocation. The market quotes each obligor at its (possibly stale) ratings-based
probability of default times a flat premium, while the model knows both the
true Merton probabilities and the tail clustering that the factor loadings
imply; the saddlepoint book buys the names whose quotes overstate their
default risk, shuns the stale-optimistic names and keeps its 99.5% expected
shortfall in check, and is compared with the equal-weighted book on identical
simulated scenarios.

Model 37 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp
from scipy.stats import norm

FAMILY = "credit"
SLUG = "credit-37-saddlepoint-credit-var-tail-allocation"
TITLE = "Saddlepoint Credit-VaR Tail-Aware Allocation"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'asset_vols': (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1),
    'asset_drift': 0.04,
    'horizon': 1.0,
    'name_lgd': (0.6, 0.57, 0.54, 0.51, 0.48, 0.45, 0.42, 0.39, 0.36, 0.33),
    'lgd_vol': 0.25,
    'factor_loading': (0.25, 0.24, 0.22, 0.2, 0.18, 0.16, 0.14, 0.12, 0.1, 0.08),
    'loading_scale': 1.0,
    'market_pd_multiple': (1.5, 0.5, 1.3, 0.6, 1.6, 0.8, 1.4, 0.7, 1.8, 0.9),
    'tail_alpha': 0.995,
    'risk_premium': 0.8,
    'mtm_vol': 0.01,
    'risk_aversion': 0.1,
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

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(48)
GH_W = GH_W / GH_W.sum()
GL_X, GL_W = np.polynomial.legendre.leggauss(32)
_LGD_VOL = [0.25]


def set_lgd_vol(value):
    """Rebuild the recovery quadrature nodes for a recovery coefficient of variation ``value``."""
    _LGD_VOL[0] = float(value)
    global R_NODES, R_WEIGHTS
    R_NODES = np.exp(float(value) * GH_X - 0.5 * float(value) ** 2)   # mean-one lognormal nodes
    R_WEIGHTS = GH_W


set_lgd_vol(_LGD_VOL[0])
_WEIGHT_CACHE: dict = {}


def _hazard(p):
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def _period_pd(p):
    return -np.expm1(-_hazard(p) / float(p.ppy))


def loadings(p):
    """Factor loadings of every obligor, scaled by ``loading_scale`` and kept strictly below one."""
    base = np.asarray(p.factor_loading, dtype=float) * float(p.loading_scale)
    return np.clip(base, 0.0, 0.95)


def conditional_pd(p, z):
    """Default probability of every obligor given the factor z (z broadcasts along the first axis), shape (..., K)."""
    pd = _period_pd(p)
    rho = loadings(p)
    z = np.asarray(z, dtype=float)[..., None]
    return norm.cdf((norm.ppf(pd) - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))


def loss_sizes(p, w):
    """Expected loss per unit of portfolio notional when obligor k defaults: delta_k * w_k."""
    return np.asarray(p.name_lgd, dtype=float) * np.asarray(w, dtype=float)


def _sync_recovery(p):
    if float(p.lgd_vol) != _LGD_VOL[0]:
        set_lgd_vol(float(p.lgd_vol))


def support_upper(p, w):
    """Loss level above which the recovery-shocked tail mass is negligible."""
    return float(loss_sizes(p, w).sum()) * np.exp(4.0 * float(p.lgd_vol))


def cgf_terms(p, w, t):
    """K(t), K'(t), K''(t) of the loss L = sum_k D_k ell_k R_k for weights w; t may be a 1-D array."""
    ell = loss_sizes(p, w)
    pdz = conditional_pd(p, GH_X)[None, :, :]                           # (1, Z, K)
    scalar = np.ndim(t) == 0
    tt = np.asarray(t, dtype=float).reshape(-1)                          # (m,)
    y = (ell[:, None] * R_NODES)[None, None, :, :]                       # (1, 1, K, M)
    a = tt[:, None, None, None] * y + np.log(R_WEIGHTS)                  # (m, 1, K, M)
    lm = logsumexp(a, axis=-1)                                           # log M_k(t)      (m, 1, K)
    pi = np.exp(a - lm[..., None])
    m1 = (pi * y).sum(axis=-1)                                           # M'/M
    m2 = (pi * y * y).sum(axis=-1)                                       # M''/M
    e = np.exp(-np.abs(lm))                                              # e^{-|log M|}, always finite
    pos = lm >= 0.0
    denom_pos = pdz + (1.0 - pdz) * e
    denom_neg = (1.0 - pdz) + pdz * e
    log_denom = np.where(pos, lm, 0.0) + np.log(np.where(pos, denom_pos, denom_neg))
    ratio = np.where(pos, pdz / denom_pos, pdz * e / denom_neg)         # p_k M_k / (1 - p_k + p_k M_k)
    k_j = log_denom.sum(axis=-1)                                         # conditional CGF per factor node
    k1_j = (ratio * m1).sum(axis=-1)
    k2_j = (ratio * m2 - (ratio * m1) ** 2).sum(axis=-1)
    log_pi = np.log(GH_W) + k_j
    nrm = logsumexp(log_pi, axis=-1, keepdims=True)
    pi_z = np.exp(log_pi - nrm)
    k = nrm[..., 0]
    k1 = (pi_z * k1_j).sum(axis=-1)
    k2 = (pi_z * (k2_j + k1_j ** 2)).sum(axis=-1) - k1 ** 2
    if scalar:
        return float(k[0]), float(k1[0]), float(k2[0])
    return k, k1, k2


def t_bracket(p, w):
    """Saddlepoint search interval: K' is monotone, and K'(+-t_max) brackets every loss of interest."""
    ell = loss_sizes(p, w)
    t_max = 40.0 / max(float(ell.max()), 1e-12)
    return -t_max, t_max


def _lr_cdf(p, w, t):
    """Lugannani-Rice cdf at the saddlepoint t (array), together with K'(t) = the matching loss level."""
    k, k1, k2 = cgf_terms(p, w, t)
    w_stat = np.sign(t) * np.sqrt(np.maximum(2.0 * (t * k1 - k), 0.0))
    v = t * np.sqrt(np.maximum(k2, 1e-18))
    with np.errstate(divide="ignore", invalid="ignore"):
        cdf = np.where(np.abs(w_stat) < 1e-8, 0.5, norm.cdf(w_stat) + norm.pdf(w_stat) * (1.0 / w_stat - 1.0 / v))
    return np.clip(np.nan_to_num(cdf, nan=0.5), 0.0, 1.0), k1


def _solve_k1(p, w, x):
    """Saddlepoints t for an array of loss levels x: K'(t) = x, safeguarded Newton (K'' is available)."""
    lo, hi = t_bracket(p, w)
    x = np.asarray(x, dtype=float)
    lo = np.full(x.shape, lo)
    hi = np.full(x.shape, hi)
    t = 0.5 * (lo + hi)
    for it in range(60):
        _, k1, k2 = cgf_terms(p, w, t)
        g = k1 - x
        lo = np.where(g < 0.0, t, lo)
        hi = np.where(g >= 0.0, t, hi)
        if np.all(hi - lo < 1e-9 * np.maximum(1.0, np.abs(t))):
            break
        step = np.where(k2 > 0.0, g / np.maximum(k2, 1e-300), 0.0)
        t_new = t - step
        inside = (t_new > lo) & (t_new < hi)
        t = np.where(inside & (it >= 6), t_new, 0.5 * (lo + hi))
    return t


def saddlepoint_cdf(p, w, x):
    """Lugannani-Rice saddlepoint approximation of P(L <= x) for a scalar loss level x."""
    _sync_recovery(p)
    x = float(x)
    if x <= 0.0:
        return 0.0
    if x >= support_upper(p, w):
        return 1.0
    t = _solve_k1(p, w, np.array([x]))[0]
    return float(_lr_cdf(p, w, np.atleast_1d(t))[0][0])


def saddlepoint_var(p, w, alpha):
    """Saddlepoint value-at-risk for alpha >= 0.5: invert the Lugannani-Rice cdf for the saddlepoint t, return K'(t).

    Below the median the loss is zero in the no-default state, which the continuous
    Lugannani-Rice curve cannot represent, so the VaR is reported as zero.
    """
    _sync_recovery(p)
    alpha = float(alpha)
    if alpha < 0.5:
        return 0.0
    ell = loss_sizes(p, w)
    mean = float(ell @ _period_pd(p))
    upper = support_upper(p, w)
    _, t_hi = _solve_k1(p, w, np.array([mean, upper]))

    def g(t):
        return float(_lr_cdf(p, w, np.array([t]))[0][0]) - alpha

    if g(t_hi) <= 0.0:
        return upper
    t = brentq(g, 0.0, float(t_hi), xtol=1e-8, maxiter=200)
    return float(min(max(cgf_terms(p, w, t)[1], 0.0), upper))


def saddlepoint_es(p, w, alpha):
    """Saddlepoint expected shortfall: VaR plus the integrated saddlepoint tail above it (Gauss-Legendre)."""
    _sync_recovery(p)
    alpha = float(alpha)
    var = saddlepoint_var(p, w, alpha)
    upper = support_upper(p, w)
    if upper <= var:
        return var
    nodes = 0.5 * (upper - var) * GL_X + 0.5 * (upper + var)
    weights = 0.5 * (upper - var) * GL_W
    tail = 1.0 - _lr_cdf(p, w, _solve_k1(p, w, nodes))[0]
    return float(var + (weights @ tail) / (1.0 - alpha))


def optimal_weights(p):
    """Long-only weights maximising carry minus a saddlepoint expected-shortfall penalty."""
    key = (float(p.risk_aversion), float(p.tail_alpha), float(p.loading_scale), float(p.risk_premium))
    if key in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[key]
    spread, _, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - loss_sizes(p, np.ones(pd.size)) * pd
    K = mu.size
    gamma = float(p.risk_aversion)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * saddlepoint_es(p, w, float(p.tail_alpha)))

    res = minimize(neg_utility, np.full(K, 1.0 / K), method="SLSQP",
                   bounds=[(0.0, float(p.max_weight))] * K,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 60, "ftol": 1e-8})
    w = res.x if res.success or res.nit > 0 else np.full(K, 1.0 / K)
    w = np.clip(np.nan_to_num(w, nan=0.0), 0.0, None)
    w = w / w.sum()
    _WEIGHT_CACHE[key] = w
    return w


def quoted_spreads(p):
    """Market quotes: ratings-based probability of default (Merton PD times a stale multiple) times a flat premium."""
    pd = _period_pd(p) * float(p.ppy) * np.asarray(p.market_pd_multiple, dtype=float)
    return float(np.mean(p.name_lgd)) * pd * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted annual spreads (decimal), average LGD and the period length."""
    return quoted_spreads(p), float(np.mean(p.name_lgd)), 1.0 / float(p.ppy)


def _moments(p):
    """Carry vector and the analytic one-factor covariance (for reporting)."""
    spread, _, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    rho = loadings(p)
    s = loss_sizes(p, np.ones(pd.size)) * norm.pdf(norm.ppf(pd))
    S = np.outer(s * np.sqrt(rho), s * np.sqrt(rho)) + np.diag(s ** 2 * (1.0 - rho))
    S += (float(p.mtm_vol) ** 2) * h * np.eye(pd.size)
    return spread * h - loss_sizes(p, np.ones(pd.size)) * pd, S


def simulate(p, rng):
    """Factor-model simulation of the saddlepoint book and the equal-weighted benchmark on identical scenarios."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    rho = loadings(p)
    threshold = norm.ppf(_period_pd(p))
    _sync_recovery(p)
    lgd = loss_sizes(p, np.ones(K))
    rec_vol = float(p.lgd_vol)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z = rng.standard_normal((n, 1))
        asset = np.sqrt(rho)[None, :] * z + np.sqrt(1.0 - rho)[None, :] * rng.standard_normal((n, K))
        recovery = np.exp(rec_vol * rng.standard_normal((n, K)) - 0.5 * rec_vol ** 2)   # mean-one lognormal
        loss = (asset < threshold[None, :]).astype(float) * lgd[None, :] * recovery
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "ES_995_book": saddlepoint_es(p, w, float(p.tail_alpha)),
            "VaR_99_book": saddlepoint_var(p, w, 0.99),
            "ES_995_equal_weight": saddlepoint_es(p, wb, float(p.tail_alpha)),
            "EL_annual": float(w @ (_period_pd(p) * float(p.ppy) * lgd)),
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
        "index": 37,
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
