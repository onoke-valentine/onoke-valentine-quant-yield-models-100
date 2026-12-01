"""Eisenberg-Noe Clearing Contagion Credit Portfolio

Prices a book of bank bonds with the Eisenberg-Noe (2001) clearing
mechanism: every bank's external assets are random, its interbank claims are
contractual, and the clearing payment vector is the fixed point of
p = min(nominal, external assets + relative-liability matrix times p), so a
bank defaults when even its inflows cannot cover its obligations and its
creditors recover the cleared fraction. Fire-sale shocks to external assets
trigger cascades that the stand-alone PD x LGD rule the market uses cannot
see. The model's expected loss and loss covariance come from the clearing
simulation; the mean-variance book underweights the cascade-exposed banks and
is benchmarked against equal weights on the same clearing scenarios.

Model 36 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-36-eisenberg-noe-interbank-clearing"
TITLE = "Eisenberg-Noe Clearing Contagion Credit Portfolio"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 8000,
    'seed': 7,
    'ppy': 4,
    'T': 20,
    'nominal': (1.0, 1.2, 0.9, 1.5, 1.1, 1.3, 0.8, 1.0),
    'exposure_matrix': ((0.0, 0.05, 0.1, 0.1, 0.05, 0.1, 0.05, 0.05), (0.05, 0.0, 0.05, 0.5, 0.05, 0.05, 0.05, 0.05), (0.1, 0.05, 0.0, 0.1, 0.1, 0.1, 0.05, 0.05), (0.05, 0.05, 0.05, 0.0, 0.05, 0.05, 0.05, 0.05), (0.1, 0.05, 0.1, 0.05, 0.0, 0.1, 0.05, 0.05), (0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 0.05, 0.05), (0.05, 0.05, 0.05, 0.05, 0.1, 0.4, 0.0, 0.1), (0.05, 0.05, 0.05, 0.05, 0.1, 0.4, 0.1, 0.0)),
    'external_asset_ratio': (0.7174, 0.9954, 0.5678, 0.5187, 0.7083, 0.1732, 0.6063, 0.8303),
    'asset_vol': (0.15, 0.18, 0.1, 0.22, 0.12, 0.2, 0.15, 0.18),
    'factor_loading': 0.7,
    'shock_probability': (0.005, 0.01, 0.005, 0.03, 0.005, 0.02, 0.01, 0.01),
    'shock_severity': 0.25,
    'market_lgd': 0.12,
    'risk_premium': 1.0,
    'mtm_vol': 0.01,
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

_MC_CACHE: dict = {}


def nominal(p):
    return np.asarray(p.nominal, dtype=float)


def relative_liabilities(p):
    """Relative-liability matrix Pi (creditor i, debtor j): L_ij / pbar_j."""
    return np.asarray(p.exposure_matrix, dtype=float)


def external_asset_mean(p):
    return np.asarray(p.external_asset_ratio, dtype=float) * nominal(p)


def asset_draws(p, rng, n):
    """External assets of every bank on n scenarios, shape (n, N)."""
    sigma = np.asarray(p.asset_vol, dtype=float)
    lam = float(p.factor_loading)
    z = rng.standard_normal((n, 1))
    eps = rng.standard_normal((n, sigma.size))
    mild = np.exp(sigma[None, :] * (lam * z + np.sqrt(1.0 - lam ** 2) * eps) - 0.5 * sigma[None, :] ** 2)
    shock = np.where(rng.random((n, sigma.size)) < np.asarray(p.shock_probability, dtype=float)[None, :],
                     float(p.shock_severity), 1.0)
    return external_asset_mean(p)[None, :] * mild * shock


def clearing_payments(p, e):
    """Eisenberg-Noe clearing payment vector for external assets e of shape (n, N) or (N,)."""
    pbar = nominal(p)
    Pi = relative_liabilities(p)
    e = np.atleast_2d(np.asarray(e, dtype=float))
    pay = np.zeros_like(e)
    for _ in range(400):
        new = np.minimum(pbar[None, :], e + pay @ Pi)
        if np.max(np.abs(new - pay)) < 1e-11:
            pay = new
            break
        pay = new
    return pay


def clearing_losses(p, e):
    """Bond loss 1 - p_i / pbar_i of every bank, shape (n, N)."""
    return 1.0 - clearing_payments(p, e) / nominal(p)[None, :]


def funding_gap(p):
    """Fraction of its nominal obligations that every bank must cover with external assets."""
    return 1.0 - relative_liabilities(p).T @ nominal(p) / nominal(p)


def standalone_pd(p):
    """Stand-alone probability of default of every bank (interbank inflows at face value).

    External assets are lognormal, so the default probability is a normal CDF in
    each of the two shock states (mild and severe).
    """
    sigma = np.asarray(p.asset_vol, dtype=float)
    q = np.asarray(p.shock_probability, dtype=float)
    a = np.asarray(p.external_asset_ratio, dtype=float)
    gap = funding_gap(p)

    def hit(multiplier):
        return norm.cdf((np.log(gap / (multiplier * a)) + 0.5 * sigma ** 2) / sigma)

    return (1.0 - q) * hit(1.0) + q * hit(float(p.shock_severity))


def network_statistics(p, seed=3636, n=60000):
    """Fixed-seed clearing simulation: expected loss (N,), default probabilities (N,) and loss covariance (N, N)."""
    key = (seed, n, tuple(p.nominal), tuple(map(tuple, p.exposure_matrix)), tuple(p.external_asset_ratio),
           tuple(p.asset_vol), float(p.factor_loading), tuple(p.shock_probability), float(p.shock_severity))
    if key not in _MC_CACHE:
        loss = clearing_losses(p, asset_draws(p, np.random.default_rng(seed), n))
        _MC_CACHE[key] = (loss.mean(axis=0), (loss > 1e-12).mean(axis=0), np.cov(loss, rowvar=False))
    return _MC_CACHE[key]


def quoted_spreads(p):
    return float(p.market_lgd) * standalone_pd(p) * float(p.ppy) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted annual spreads (decimal), unit loss fraction (recoveries are endogenous) and the period length."""
    return quoted_spreads(p), 1.0, 1.0 / float(p.ppy)


def _period_pd(p):
    return network_statistics(p)[1]


def _moments(p):
    spread, _, h = _spread_lgd_h(p)
    el, _, S = network_statistics(p)
    mu = spread * h - el
    S = S + (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Quarterly clearing of the bank book: model weights against equal weights on identical external-asset draws."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    systemic = 0.0
    for t in range(T):
        loss = clearing_losses(p, asset_draws(p, rng, n))
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
        if t == 0:
            systemic = float(np.mean((loss > 1e-12).sum(axis=1) >= 3))
    el, pd_net, _ = network_statistics(p)
    pd_solo = standalone_pd(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ pd_net) * float(p.ppy),
            "EL_annual": float(w @ el) * float(p.ppy),
            "cascade_uplift": float(w @ (pd_net - pd_solo)) / max(float(w @ pd_net), 1e-12),
            "systemic_default_probability": systemic,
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
        "index": 36,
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
