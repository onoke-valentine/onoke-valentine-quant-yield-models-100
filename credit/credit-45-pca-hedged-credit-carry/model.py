"""PCA-Hedged Credit Carry

Runs a long/short credit carry book on the ten-name universe and
hedges it against the principal component of spread changes. The market
quotes every name at its expected loss times a risk premium times a
name-specific multiple of the model's default probability, so some names
pay more than their default risk warrants and others less; the relative
change of every spread is a common credit level factor with a
name-specific loading plus idiosyncratic noise, and the model estimates
the loadings and the explained variance of the first principal component
from a simulated history of monthly spread changes. The mean-variance
book owns the names quoted too wide, buys protection on the names quoted
too tight, and shorts the credit index by the amount that cancels the
book's exposure to the estimated level factor, so it keeps the carry
differential of the relative-value tilt while shedding the systematic
spread risk that an equal-weighted long-only carry book bears in full;
the benchmark is that equal-weighted book on identical scenarios.

Model 45 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-45-pca-hedged-credit-carry"
TITLE = "PCA-Hedged Credit Carry"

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
    'risk_aversion': 3.0,
    'max_weight': 0.35,
    'factor_loadings': (1.25, 1.15, 1.05, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65),
    'factor_vol': 0.4,
    'idio_vol': 0.04,
    'durations': (4.5, 4.2, 4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6),
    'index_duration': 3.5,
    'index_cap': 4.0,
    'mean_reversion': 0.5,
    'market_pd_multiple': (1.7, 0.6, 1.4, 0.7, 0.8, 1.6, 0.7, 1.5, 1.3, 0.9),
    'risk_premium': 0.5,
    'history_months': 120,
    'history_seed': 99,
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

_WEIGHT_CACHE: dict = {}


def spread_inputs(p):
    """Quoted spreads (decimal, the market quote), durations and the period length."""
    pd_annual = -np.expm1(-_hazard(p))
    s = float(p.lgd) * pd_annual * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)
    return s, np.asarray(p.durations, dtype=float), 1.0 / float(p.ppy)


def cheapness(p):
    """Carry of every name net of the model's expected loss, per year."""
    s, _, _ = spread_inputs(p)
    return s - float(p.lgd) * (-np.expm1(-_hazard(p)))


def true_loadings(p):
    """Relative sensitivity of each name's spread to the level factor."""
    return np.asarray(p.factor_loadings, dtype=float)


def spread_history(p):
    """Simulated history of monthly relative spread changes under the true factor model.

    Returns an ``(M, K)`` array with rows dS/S = beta * dx + sigma_eps * eps, drawn with
    a seed that does not depend on ``seed`` so the estimated loadings are the same in
    every simulation.
    """
    rng = np.random.default_rng(int(p.history_seed))
    M = int(p.history_months)
    loadings = true_loadings(p)
    x = rng.standard_normal((M, 1)) * float(p.factor_vol)
    e = rng.standard_normal((M, loadings.size)) * float(p.idio_vol)
    return loadings[None, :] * x + e


def pca_loadings(p):
    """First principal component of the spread-change history and the variance it explains.

    Returns ``(beta_hat, share)`` with ``beta_hat`` the first eigenvector of the sample
    covariance, sign-normalised and scaled so that the average loading is one (the credit
    index has a relative loading of one), and ``share`` its fraction of the total variance.
    """
    R = spread_history(p)
    cov = np.cov(R, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    beta = evecs[:, -1]
    if beta.sum() < 0:
        beta = -beta
    beta = beta / beta.mean()                                                   # average loading one: the index has relative loading 1
    share = float(evals[-1] / evals.sum())
    return beta, share


def index_sensitivity(p):
    """Mark-to-market sensitivity of the credit index to the level factor: duration x average quoted spread."""
    s, _, _ = spread_inputs(p)
    return float(p.index_duration) * float(np.mean(s))


def factor_sensitivity(p):
    """Factor sensitivity of every instrument: the names through their estimated loadings, then the index."""
    s, d, _ = spread_inputs(p)
    beta, _ = pca_loadings(p)
    return np.append(d * s * beta, index_sensitivity(p))


def _moments(p):
    """Per-period expected return and covariance of the names plus the index under the factor model."""
    s, d, h = spread_inputs(p)
    pd = _period_pd(p)
    lgd = float(p.lgd)
    K = s.size
    mu = np.append(s * h - lgd * pd, 0.0)                                    # carry net of the expected default loss; the index carries none
    fac = factor_sensitivity(p) * float(p.factor_vol)
    S = h * np.outer(fac, fac)
    S[:K, :K] += h * np.diag((d * s * float(p.idio_vol)) ** 2)                    # idiosyncratic mtm: var ~ h
    v = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S[:K, :K] += rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2)
    return mu, S


def optimal_weights(p):
    """Mean-variance weights over the names and the index: dollar-neutral names, zero factor exposure.

    max_w  w'mu - (gamma/2) w'Sigma w  subject to sum_k w_k = 0 (the long and short name legs are matched
    in notional), w'sens = 0 (no exposure to the estimated level factor, with the index absorbing it),
    |w_k| <= max_weight for the names and |w_I| <= index_cap for the index. A positive name weight owns
    the bond, a negative one buys protection. Solved with SLSQP from a feasible start.
    """
    key = (float(p.risk_aversion), float(p.max_weight), float(p.index_cap), float(p.factor_vol), float(p.idio_vol),
           float(p.mean_reversion), float(p.risk_premium), int(p.history_months), int(p.history_seed))
    if key in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[key]
    mu, S = _moments(p)
    sens = factor_sensitivity(p)
    K = mu.size
    gamma = float(p.risk_aversion)
    cap, icap = float(p.max_weight), float(p.index_cap)
    A = np.vstack([sens, np.append(np.ones(K - 1), 0.0)])
    b = np.zeros(2)
    base = np.append(np.r_[np.full(K // 2, 0.1), np.full(K - 1 - K // 2, -0.1)], 0.0)
    w0 = base + np.linalg.pinv(A) @ (b - A @ base)
    bounds = [(-cap, cap)] * (K - 1) + [(-icap, icap)]

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * (w @ S @ w))

    def grad(w):
        return -(mu - gamma * (S @ w))

    res = minimize(
        neg_utility,
        np.clip(w0, [-bd[0] for bd in bounds], [bd[1] for bd in bounds]),
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: A @ w - b, "jac": lambda w: A}],
        options={"maxiter": 600, "ftol": 1e-12},
    )
    w = res.x if res.success else np.clip(w0, [-bd[0] for bd in bounds], [bd[1] for bd in bounds])
    w = np.nan_to_num(w, nan=0.0)
    if not np.isfinite(w).all() or abs(w @ A[1]) > 1e-6:
        w = base + np.linalg.pinv(A) @ (b - A @ base)                                   # fall back to the feasible start
    _WEIGHT_CACHE[key] = w
    return w


def simulate(p, rng):
    """Simulate the hedged book and the equal-weighted benchmark on the same scenarios."""
    s, d, h = spread_inputs(p)
    pd = _period_pd(p)
    lgd = float(p.lgd)
    w = optimal_weights(p)
    K = s.size
    w_names, w_index = w[:K], float(w[K])
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w_names, "bench": wb}, n, T)
    beta, share = pca_loadings(p)
    sx, se, kappa = float(p.factor_vol), float(p.idio_vol), float(p.mean_reversion)
    loadings = true_loadings(p)
    index_mtm = index_sensitivity(p)                                         # per unit of relative factor move
    spread = np.tile(s, (n, 1))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        x = rng.standard_normal(n) * sx * np.sqrt(h)
        e = rng.standard_normal((n, K)) * se * np.sqrt(h)
        ds = spread * (loadings[None, :] * x[:, None] + e) + kappa * (s[None, :] - spread) * h
        mtm = ds * d[None, :]
        r[t] = (spread @ w_names) * h - mtm @ w_names - losses["model"][t] - w_index * index_mtm * x
        rb[t] = (spread @ wb) * h - mtm @ wb - losses["bench"][t]
        spread = spread + ds
    sens = factor_sensitivity(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "pc1_variance_share": share,
            "loading_cosine": float(abs(beta @ loadings) / (np.linalg.norm(beta) * np.linalg.norm(loadings))),
            "loading_scale": float(beta.mean() / loadings.mean()),
            "factor_exposure_model": float(w @ sens),
            "factor_exposure_bench": float(np.append(wb, 0.0) @ sens),
            "index_hedge_weight": w_index,
            "carry_net_of_EL": float(w_names @ cheapness(p)),
            "gross_name_exposure": float(np.abs(w_names).sum()),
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
        "index": 45,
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
