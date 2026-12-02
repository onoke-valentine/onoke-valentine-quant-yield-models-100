"""Variance-Gamma Structural Default

Runs a structural default model in which asset returns follow a
variance-gamma Lévy process instead of a geometric Brownian motion. A
gamma time change scales the Gaussian increment, giving asset returns a
kurtosis of 3(1+nu) and a symmetric fat-tailed law whose default
probability is a gamma mixture of normal return probabilities. Fat tails
move probability mass both towards the mean and into the tails, so the
variance-gamma default probability sits below Merton's for names close to
their barrier and above it, by a wide margin, for names far from it. The
market quotes every name on the Merton probability with a name-specific
error, so it underprices the safe names and overprices the distressed
ones; the model's mean-variance book is built on the variance-gamma
probabilities. Periods are annual so that the one-year law is the
one-period law, and defaults are simulated with a common gamma time
change so that they cluster. The benchmark is the equal-weighted book on
the same scenarios.

Model 48 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.special import roots_genlaguerre, gamma as gamma_fn

FAMILY = "credit"
SLUG = "credit-48-variance-gamma-structural-default"
TITLE = "Variance-Gamma Structural Default"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 1,
    'T': 5,
    'asset_vols': (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1),
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'asset_drift': 0.04,
    'horizon': 1.0,
    'lgd': 0.45,
    'correlation': 0.18,
    'mtm_vol': 0.03,
    'risk_aversion': 4.0,
    'max_weight': 0.35,
    'vg_nu': 0.75,
    'vg_nodes': 64,
    'market_pd_multiple': (1.5, 0.7, 1.4, 0.8, 1.2, 1.3, 0.7, 1.4, 1.3, 0.9),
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

def merton_distance_to_default(p, tau=None):
    """Distance to default of every obligor at horizon ``tau``: (ln(A/F) + (mu - sigma^2/2) tau) / (sigma sqrt(tau))."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    if tau is None:
        tau = float(p.horizon)
    return (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))


def _vg_nodes(p):
    """Nodes and weights of the gamma subordinator G ~ Gamma(1/nu, nu) of the variance-gamma law.

    Generalised Gauss-Laguerre quadrature with weight x^(a-1) e^-x, a = 1/nu, integrates the gamma
    density up to the quadrature order once the nodes are rescaled by ``nu`` and the weights by
    Gamma(a); the returned weights sum to one so the mixture is a proper expectation.
    """
    a = 1.0 / float(p.vg_nu)
    x, w = roots_genlaguerre(int(p.vg_nodes), a - 1.0)
    return x * float(p.vg_nu), w / gamma_fn(a)


def vg_default_probability(p, dd):
    """Default probability of a variance-gamma asset return: a gamma mixture of normal return probabilities.

    X = (mu - sigma^2/2) tau + sigma sqrt(G) Z with G ~ Gamma(1/nu, nu) (mean tau) and Z standard
    normal, so P(X < -dd sigma sqrt(tau) | G) = Phi(-dd / sqrt(G / tau)) and, with tau the horizon
    of ``dd``, the unconditional probability is the gamma expectation of that quantity.
    """
    if float(p.vg_nu) < 1e-2:                                                    # Gaussian limit (quadrature ill-conditioned)
        return merton_default_probability(dd)
    g, w = _vg_nodes(p)
    return norm.cdf(-np.asarray(dd, dtype=float)[:, None] / np.sqrt(g)[None, :]) @ (w / w.sum())


def merton_default_probability(dd):
    """Merton default probability for a distance to default ``dd`` (Gaussian asset returns)."""
    return norm.cdf(-np.asarray(dd, dtype=float))


def normal_cdf(x):
    """Standard normal CDF (exposed for the tests, which do not import scipy)."""
    return norm.cdf(np.asarray(x, dtype=float))


def normal_ppf(q):
    """Standard normal quantile (exposed for the tests, which do not import scipy)."""
    return norm.ppf(np.asarray(q, dtype=float))


def default_probabilities(p):
    """One-year default probabilities under the variance-gamma law and under Merton."""
    dd = merton_distance_to_default(p)
    return vg_default_probability(p, dd), merton_default_probability(dd)


def _hazard(p):
    """Annual default intensity implied by the variance-gamma one-year default probability."""
    pd_vg, _ = default_probabilities(p)
    return -np.log1p(-np.clip(pd_vg, 1e-10, 0.999)) / float(p.horizon)


def merton_hazard(p):
    """Annual default intensity the market uses (Gaussian asset returns)."""
    pd_merton = merton_default_probability(merton_distance_to_default(p))
    return -np.log1p(-np.clip(pd_merton, 1e-10, 0.999)) / float(p.horizon)


def quoted_spreads(p):
    """Annual spreads quoted by a Merton-pricing market with a name-specific error."""
    pd_merton_annual = -np.expm1(-merton_hazard(p))
    return float(p.lgd) * pd_merton_annual * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)


def _spread_lgd_h(p):
    """Annual quoted spreads (decimal), loss given default and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def _period_pd(p):
    """Per-period (annual) default probability: the one-year variance-gamma mixture.

    Periods are annual (``ppy = 1``) and the horizon is one year. A variance-gamma process has no
    constant intensity and a barrier crossing at a shorter horizon is a first-passage problem that
    the end-of-period law does not describe, so the one-year gamma mixture is taken as the
    one-period probability; this keeps the model, the quotes and the simulation exactly consistent.
    """
    return default_probabilities(p)[0]


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under variance-gamma defaults."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def _copula_losses(p, rng, dd_period, lgd, books, n, T):
    """Portfolio losses of several books on one shared variance-gamma copula draw.

    Each period draws a common gamma subordinator G ~ Gamma(h/nu, nu) (mean h) that scales the
    Gaussian one-factor shocks with correlation ``correlation``; every obligor defaults when its
    time-changed shock falls below minus its distance to default over the period, which is exactly
    the event whose probability the gamma mixture prices.
    """
    dd_period = np.asarray(dd_period, dtype=float)
    K = dd_period.size
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    h = 1.0 / float(p.ppy)
    shape = h / float(p.vg_nu)
    g = rng.gamma(shape, float(p.vg_nu), size=(T, n))
    z = rng.standard_normal((T, n)) * np.sqrt(g)
    out = {label: np.zeros((T, n)) for label in books}
    for t in range(T):
        eps = rng.standard_normal((n, K)) * np.sqrt(g[t])[:, None]
        asset = a_rho * z[t][:, None] + b_rho * eps
        defaulted = (asset < -dd_period[None, :] * np.sqrt(h)).astype(float)       # shock scale sqrt(G), E[G] = h
        for label, w in books.items():
            out[label][t] = defaulted @ (np.asarray(w, dtype=float) * lgd)
    return out


def simulate(p, rng):
    """Monte-Carlo of the bond book under variance-gamma defaults; model vs equal weight."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    dd_period = merton_distance_to_default(p, tau=h)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, dd_period, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    pd_vg, pd_merton = default_probabilities(p)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted_vg": float(w @ pd_vg),
            "PD_weighted_merton": float(w @ pd_merton),
            "PD_ratio_weighted": float(w @ (pd_vg / pd_merton)),
            "EL_annual": float(losses["model"].mean() * p.ppy),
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
        "index": 48,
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
