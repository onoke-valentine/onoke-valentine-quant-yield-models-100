"""Kalman-Filtered Credit Cycle

Runs a high-yield bond book that is rebalanced every month against a
latent credit cycle. Every name's default intensity rises and falls with
a common unobserved cycle, an Ornstein-Uhlenbeck process that the model
never observes directly; what it sees is the monthly default count of a
large rated panel, a Poisson signal whose mean moves with the cycle,
and it nowcasts the cycle with a Kalman filter. Ratings, and therefore
spreads, are reviewed once a year on a staggered calendar, so at any
time some quotes are fresh and others are up to eleven months stale.
Each month the long-only mean-variance book is rebuilt from the quotes
and the filtered default probabilities: it leans towards the names whose
stale quotes still pay for a risk that has since faded and away from
those whose quotes have fallen behind a deteriorating cycle. The
benchmark is the equal-weighted book on the same quotes and defaults.

Model 50 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-50-kalman-filtered-credit-cycle"
TITLE = "Kalman-Filtered Credit Cycle"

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
    'asset_drift': 0.04,
    'horizon': 1.0,
    'lgd': 0.45,
    'correlation': 0.18,
    'mtm_vol': 0.03,
    'risk_aversion': 4.0,
    'max_weight': 0.35,
    'cycle_kappa': 3.0,
    'cycle_sd': 0.8,
    'cycle_beta': 1.5,
    'pool_size': 10000,
    'review_month': (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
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

def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def _neutral_hazard(p):
    """Annual default intensity implied by the Merton distance to default."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    pd_annual = np.clip(norm.cdf(-dd), 1e-10, 0.999)
    return -np.log1p(-pd_annual) / tau


def _period_pd(p):
    """Per-period default probability under the implied constant hazard."""
    return -np.expm1(-_neutral_hazard(p) / float(p.ppy))

def _neutral_period_pd(p):
    """Per-period default probability at a neutral cycle (c = 0)."""
    return -np.expm1(-_neutral_hazard(p) / float(p.ppy))


def cycle_step(c, p, rng, n):
    """One period of the latent credit cycle: an Ornstein-Uhlenbeck process with stationary sd ``cycle_sd``."""
    kappa, h = float(p.cycle_kappa), 1.0 / float(p.ppy)
    sigma = float(p.cycle_sd) * np.sqrt(2.0 * kappa)
    return c * (1.0 - kappa * h) + sigma * np.sqrt(h) * rng.standard_normal(n)


def cycle_hazard(p, c):
    """Annual default intensity of every name at cycle level ``c``: lambda_k(0) exp(beta c), ``c`` broadcastable."""
    c = np.asarray(c, dtype=float)
    base = _neutral_hazard(p)
    if c.ndim == 1:
        return base[None, :] * np.exp(float(p.cycle_beta) * c)[:, None]
    return base * np.exp(float(p.cycle_beta) * c)


def cycle_period_pd(p, c):
    """Per-period default probability at cycle level ``c`` (same broadcasting as ``cycle_hazard``)."""
    return -np.expm1(-cycle_hazard(p, c) / float(p.ppy))


def pool_default_count(p, c):
    """Expected monthly default count of the rating panel at cycle level ``c`` (the filter's observation mean)."""
    return float(p.pool_size) * cycle_period_pd(p, c).mean(axis=-1)


def kalman_update(c_est, var, y, p):
    """One extended Kalman step of the cycle from the panel's default count ``y`` (Poisson observation).

    The observation is non-linear in the cycle, so the update uses the local slope of the expected
    count and the Poisson variance (equal to the mean) as the observation noise. Vectorised over paths.
    """
    eps = 1e-4
    m = pool_default_count(p, c_est)
    slope = (pool_default_count(p, c_est + eps) - pool_default_count(p, c_est - eps)) / (2.0 * eps)
    noise = np.maximum(m, 1e-9)
    gain = var * slope / (slope * slope * var + noise)
    c_new = np.clip(c_est + gain * (y - m), -4.0 * float(p.cycle_sd), 4.0 * float(p.cycle_sd))
    return c_new, (1.0 - gain * slope) * var


def kalman_track(p, rng, n, T):
    """Run the filter on a simulated cycle without any bond book; returns (estimate, truth, variance)."""
    h = 1.0 / float(p.ppy)
    kappa = float(p.cycle_kappa)
    sigma = float(p.cycle_sd) * np.sqrt(2.0 * kappa)
    c = np.zeros(n)
    c_est, var = np.zeros(n), np.ones(n) * float(p.cycle_sd) ** 2
    truth = np.zeros((T, n))
    est = np.zeros((T, n))
    for t in range(T):
        c = cycle_step(c, p, rng, n)
        y = rng.poisson(pool_default_count(p, c))
        c_est = c_est * (1.0 - kappa * h)
        var = var * (1.0 - kappa * h) ** 2 + sigma * sigma * h
        c_est, var = kalman_update(c_est, var, y, p)
        truth[t], est[t] = c, c_est
    return est, truth, var


def review_quotes(p, c_review):
    """Annual spreads quoted for every name from the cycle level at its last rating review."""
    pd_annual = -np.expm1(-cycle_hazard(p, c_review))
    return float(p.lgd) * pd_annual * (1.0 + float(p.risk_premium))


def _project_capped_simplex(w, cap, iters=30):
    """Project every row of ``w`` onto {sum w = 1, 0 <= w <= cap} by bisection on the shift.

    The shifted-and-clipped sum increases continuously from 0 (shift = -max w) to K cap
    (shift = cap - min w), so that interval brackets the root for every row.
    """
    lo, hi = -w.max(axis=1), cap - w.min(axis=1)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        total = np.clip(w + mid[:, None], 0.0, cap).sum(axis=1)
        lo = np.where(total < 1.0, mid, lo)
        hi = np.where(total < 1.0, hi, mid)
    mid = 0.5 * (lo + hi)
    return np.clip(w + mid[:, None], 0.0, cap)


def path_weights(mu, pd_hat, p, iters=48):
    """Long-only mean-variance weights for every path at once.

    max_w  w'mu - (gamma/2) w'Sigma w   s.t.  sum w = 1, 0 <= w <= max_weight, with
    Sigma = rho v v' + (1 - rho) diag(v^2) + s^2 I and v = lgd sqrt(pd (1 - pd)) the per-path default
    volatilities. Solved by accelerated projected gradient (FISTA) with the projection onto the capped
    simplex; the factor structure gives Sigma w and a Lipschitz bound without forming any matrix.
    """
    mu, pd_hat = np.asarray(mu, dtype=float), np.asarray(pd_hat, dtype=float)
    n, K = mu.shape
    h = 1.0 / float(p.ppy)
    rho, gamma, cap = float(p.correlation), float(p.risk_aversion), float(p.max_weight)
    lgd = float(p.lgd)
    v = lgd * np.sqrt(np.clip(pd_hat, 1e-12, None) * (1.0 - pd_hat))
    diag = (1.0 - rho) * v * v + (float(p.mtm_vol) ** 2) * h
    lipschitz = gamma * (rho * (v * v).sum(axis=1) + diag.max(axis=1)) + 1e-12
    w = np.full((n, K), 1.0 / K)
    y, tk = w.copy(), 1.0
    for _ in range(iters):
        sigma_y = rho * v * (v * y).sum(axis=1, keepdims=True) + diag * y
        grad = -(mu - gamma * sigma_y)
        w_new = _project_capped_simplex(y - grad / lipschitz[:, None], cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        y = w_new + ((tk - 1.0) / t_new) * (w_new - w)
        w, tk = w_new, t_new
    return w


def simulate(p, rng):
    """Simulate the cycle, the rating panel, the filter and the rebalanced book; model vs equal weight."""
    K = len(p.asset_vols)
    n, T = int(p.n_paths), int(p.T)
    h, kappa = 1.0 / float(p.ppy), float(p.cycle_kappa)
    sigma = float(p.cycle_sd) * np.sqrt(2.0 * kappa)
    review = np.asarray(p.review_month, dtype=int)
    rho, lgd = float(p.correlation), float(p.lgd)
    wb = np.full(K, 1.0 / K)

    c = np.zeros(n)
    c_est, var = np.zeros(n), np.ones(n) * float(p.cycle_sd) ** 2
    c_review = np.zeros((n, K))                                                # cycle level at each name's last review
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    w_sum = np.zeros(K)
    tilt = 0.0
    err = 0.0
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    for t in range(T):
        c = cycle_step(c, p, rng, n)
        pd_true = cycle_period_pd(p, c)                                        # (n, K)
        z = rng.standard_normal((n, 1))
        asset = a_rho * z + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -norm.isf(pd_true)).astype(float)
        y = rng.poisson(pool_default_count(p, c))
        c_est = c_est * (1.0 - kappa * h)
        var = var * (1.0 - kappa * h) ** 2 + sigma * sigma * h
        c_est, var = kalman_update(c_est, var, y, p)
        reviewed = (t % 12) == review                                           # names whose rating is reviewed this month
        c_review[:, reviewed] = c[:, None]
        spread = review_quotes(p, c_review)                                    # (n, K) annual quotes
        pd_hat = cycle_period_pd(p, c_est)                                     # (n, K) filtered probabilities
        w = path_weights(spread * h - lgd * pd_hat, pd_hat, p)
        losses = defaulted * lgd
        r[t] = ((spread * h - losses) * w).sum(axis=1)
        rb[t] = ((spread * h - losses) * wb).sum(axis=1)
        w_sum += w.mean(axis=0)
        tilt += float(np.abs(w - wb[None, :]).sum(axis=1).mean())
        err += float(np.mean((c_est - c) ** 2))
    w_avg = w_sum / T
    return Outcome(
        r=r,
        rb=rb,
        w=w_avg,
        extra={
            "cycle_sd": float(p.cycle_sd),
            "filter_rmse": float(np.sqrt(err / T)),
            "filter_corr": _filter_correlation(p, np.random.default_rng(12345)),
            "avg_turnover": tilt / T,
            "max_weight_hit": float(w_avg.max()),
        },
    )


def _filter_correlation(p, rng, n=2000, T=120):
    """Correlation between the filtered and the true cycle on a long simulated history (diagnostic)."""
    est, truth, _ = kalman_track(p, rng, n, T)
    a, b = est.ravel(), truth.ravel()
    return float(np.corrcoef(a, b)[0, 1])


def _period_pd(p):
    return _neutral_period_pd(p)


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
        "index": 50,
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
