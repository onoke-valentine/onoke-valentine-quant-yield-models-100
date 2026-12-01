"""Shot-Noise Default-Intensity Credit Book

Prices ten bonds when default is the first jump of a Cox process
whose intensity is a shot-noise process: a long-run level plus the decaying
memory of macro-news and idiosyncratic shocks that arrive as Poisson events
and die out exponentially. Because the intensity is random, the survival
probability is the Laplace transform of the integrated intensity, which has a
closed form in terms of a one-dimensional integral, and the stationary
shot-noise state is a gamma random variable. By Jensen's inequality the
random intensity lowers the one-year default probability below the value
implied by the mean intensity, because defaults cluster in time; the market
quotes every name at a stale estimate of its long-run mean intensity and
ignores this clustering discount, while the model prices the full survival
curve and simulates the shot-noise paths. A long-only mean-variance
book overweights the names whose quote overstates their default intensity
and underweights the shot-sensitive ones; the benchmark is the equal-weighted
book on identical shot-noise scenarios.

Model 42 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import norm

FAMILY = "credit"
SLUG = "credit-42-shot-noise-default-intensity"
TITLE = "Shot-Noise Default-Intensity Credit Book"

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
    'shot_share': (0.3, 0.25, 0.22, 0.35, 0.2, 0.25, 0.18, 0.18, 0.15, 0.15),
    'idio_loading_scale': 0.5,
    'market_intensity_multiple': (1.4, 0.7, 1.2, 0.8, 1.5, 0.9, 1.3, 0.7, 1.6, 1.0),
    'common_shot_rate': 1.5,
    'idiosyncratic_shot_rate': 2.0,
    'shot_decay': 3.0,
    'lgd': 0.45,
    'risk_premium': 0.5,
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

def _hazard(p):
    """Long-run mean default intensity of every name (Merton distance to default of the shared universe)."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def loadings(p):
    """Common and idiosyncratic shot-noise sensitivities of every name (intensity per unit shot state)."""
    a = np.asarray(p.shot_share, dtype=float) * _hazard(p)
    return a, a * float(p.idio_loading_scale)


def base_intensity(p):
    """Baseline intensity of every name: the long-run mean minus the stationary shot-noise mean."""
    a, b = loadings(p)
    delta = float(p.shot_decay)
    return _hazard(p) - (float(p.common_shot_rate) * a + float(p.idiosyncratic_shot_rate) * b) / delta


def shot_laplace(a, nu, delta, t):
    """log L(t): log Laplace transform of the integrated shot noise over [0, t] with rate nu and loading a."""
    if a <= 0.0 or t <= 0.0:
        return 0.0
    g = lambda u: (1.0 - np.exp(-delta * u)) / delta
    integral, _ = quad(lambda s: 1.0 - 1.0 / (1.0 + a * g(t - s)), 0.0, t, limit=200)
    return -nu * integral


def survival(p, k, t):
    """Survival probability of name k over t years from the stationary shot-noise state."""
    a, b = loadings(p)
    lam0 = base_intensity(p)[k]
    delta = float(p.shot_decay)
    c = (1.0 - np.exp(-delta * t)) / delta                            # integrated weight of the current state
    stat = lambda u, nu: -float(nu) / delta * np.log1p(u)
    return float(np.exp(-lam0 * t + stat(a[k] * c, p.common_shot_rate) + stat(b[k] * c, p.idiosyncratic_shot_rate)
                        + shot_laplace(a[k], float(p.common_shot_rate), delta, t)
                        + shot_laplace(b[k], float(p.idiosyncratic_shot_rate), delta, t)))


def stationary_laplace(nu, delta, u):
    """Laplace transform E[e^{-u X}] of the stationary shot-noise state: (1 + u)^(-nu / delta), a Gamma(nu/delta, 1) law."""
    return (1.0 + float(u)) ** (-float(nu) / float(delta))


def stationary_sample(rng, nu, delta, n):
    """Exact draws of the stationary shot-noise state: a Poisson sum of decaying exponential marks."""
    out = np.zeros(n)
    for i in range(n):
        x, clock = 0.0, 0.0
        while True:
            clock += rng.exponential(1.0 / float(nu))
            weight = np.exp(-float(delta) * clock)
            if weight < 1e-12:
                break
            x += rng.exponential() * weight
        out[i] = x
    return out


def mean_intensity(p):
    """Long-run mean intensity of every name (baseline plus the stationary shot-noise mean)."""
    a, b = loadings(p)
    return base_intensity(p) + (float(p.common_shot_rate) * a + float(p.idiosyncratic_shot_rate) * b) / float(p.shot_decay)


def quoted_spreads(p):
    """Market quotes: LGD times the market's (stale) long-run intensity estimate, times a flat premium."""
    return float(p.lgd) * mean_intensity(p) * np.asarray(p.market_intensity_multiple, dtype=float) * (1.0 + float(p.risk_premium))


def period_default_probability(p):
    """Unconditional one-period default probability of every name (closed form)."""
    a, b = loadings(p)
    h = 1.0 / float(p.ppy)
    lam0 = base_intensity(p)
    delta = float(p.shot_decay)
    c = (1.0 - np.exp(-delta * h)) / delta
    stat_c = (1.0 + a * c) ** (-float(p.common_shot_rate) / delta)
    stat_i = (1.0 + b * c) ** (-float(p.idiosyncratic_shot_rate) / delta)
    log_s = -lam0 * h + np.log(stat_c) + np.log(stat_i)
    log_s += np.array([shot_laplace(a[k], float(p.common_shot_rate), delta, h) for k in range(a.size)])
    log_s += np.array([shot_laplace(b[k], float(p.idiosyncratic_shot_rate), delta, h) for k in range(a.size)])
    return -np.expm1(log_s)


def _moments(p):
    """Per-period moments: carry minus expected loss, one-factor covariance from the common shot state."""
    h = 1.0 / float(p.ppy)
    lgd = float(p.lgd)
    a, _ = loadings(p)
    pd = period_default_probability(p)
    mu = quoted_spreads(p) * h - lgd * pd
    var_x = float(p.common_shot_rate) / float(p.shot_decay)
    diag = lgd ** 2 * pd * (1.0 - pd) + (float(p.mtm_vol) ** 2) * h
    S = lgd ** 2 * h ** 2 * var_x * np.outer(a, a) + np.diag(diag)
    return mu, S


def simulate(p, rng):
    """Shot-noise Cox-process simulation with the exact integrated intensity over each period."""
    w = optimal_weights(p)
    K = w.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    lgd = float(p.lgd)
    delta = float(p.shot_decay)
    a, b = loadings(p)
    lam0 = base_intensity(p)
    spread = quoted_spreads(p)
    nu_c, nu_i = float(p.common_shot_rate), float(p.idiosyncratic_shot_rate)
    # stationary states: Gamma(nu / delta, 1)
    x_c = rng.gamma(nu_c / delta, 1.0, size=n)
    x_i = rng.gamma(nu_i / delta, 1.0, size=(n, K))
    alive = np.ones((n, K), dtype=bool)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        # new shots: counts, arrival times within the period, exponential marks
        n_c = rng.poisson(nu_c * h, size=n)
        n_i = rng.poisson(nu_i * h, size=(n, K))
        int_c = np.zeros(n)
        int_i = np.zeros((n, K))
        for j in range(int(n_c.max())):
            mask = n_c > j
            times = rng.random(int(mask.sum())) * h
            marks = rng.exponential(size=int(mask.sum()))
            int_c[mask] += marks * (1.0 - np.exp(-delta * (h - times))) / delta
        for j in range(int(n_i.max())):
            mask = n_i > j
            idx = np.argwhere(mask)
            times = rng.random(len(idx)) * h
            marks = rng.exponential(size=len(idx))
            int_i[idx[:, 0], idx[:, 1]] += marks * (1.0 - np.exp(-delta * (h - times))) / delta
        carry = (1.0 - np.exp(-delta * h)) / delta
        intensity = lam0[None, :] * h + (a[None, :] * x_c[:, None] + b[None, :] * x_i) * carry
        intensity += a[None, :] * int_c[:, None] + b[None, :] * int_i
        pd = -np.expm1(-intensity)
        defaulted = alive & (rng.random((n, K)) < pd)
        pnl = np.where(alive, spread[None, :] * h, 0.0)
        pnl -= np.where(defaulted, lgd, 0.0)
        pnl += np.where(alive, float(p.mtm_vol) * np.sqrt(h) * rng.standard_normal((n, K)), 0.0)
        r[t] = pnl @ w
        rb[t] = pnl @ wb
        alive &= ~defaulted
        x_c = x_c * np.exp(-delta * h) + int_c
        x_i = x_i * np.exp(-delta * h) + int_i
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_1y": float(w @ (1.0 - np.array([survival(p, k, 1.0) for k in range(K)]))),
            "market_PD_1y": float(w @ (-np.expm1(-mean_intensity(p)))),
            "intensity_vol": float(w @ (a * np.sqrt(nu_c / delta))),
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
        "index": 42,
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
