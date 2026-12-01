"""Altman Z'-Score Loss Model

Prices a ten-firm high-yield book with the Altman Z' score as the
default model. Each firm's Z' combines five ratios (working capital,
retained earnings, EBIT and sales over assets, book equity over
liabilities) with the published private-firm weights, and a logistic
mapping turns the score into a one-year default probability. The market,
rating-style, prices every firm on leverage alone, so its probability is
the best linear function of one ratio and is wrong name by name wherever
the other four carry information: firms with strong earnings and
liquidity but high leverage are overcharged, firms with weak ones and
moderate leverage are undercharged. Defaults follow a one-factor Gaussian
copula on the Z' probabilities, and the long-only mean-variance book is
built on them. The benchmark is the equal-weighted book on the same
scenarios.

Model 47 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-47-altman-z-score-loss-model"
TITLE = "Altman Z'-Score Loss Model"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'lgd': 0.45,
    'correlation': 0.18,
    'mtm_vol': 0.03,
    'risk_aversion': 4.0,
    'max_weight': 0.35,
    'x1_working_capital': (0.12, 0.05, 0.18, 0.08, 0.02, 0.15, -0.02, 0.1, 0.04, 0.2),
    'x2_retained_earnings': (0.15, 0.05, 0.2, 0.0, -0.05, 0.12, 0.08, 0.18, 0.02, 0.25),
    'x3_ebit': (0.05, 0.04, 0.055, 0.045, 0.035, 0.05, 0.045, 0.05, 0.04, 0.06),
    'x5_sales': (0.9, 0.6, 1.2, 0.5, 0.4, 1.0, 0.8, 1.1, 0.7, 1.3),
    'z_weights': (0.717, 0.847, 3.107, 0.42, 0.998),
    'logit_slope': -1.674,
    'logit_scale': 1.0,
    'pd_anchor_z': 1.8,
    'pd_anchor': 0.07,
    'market_pd_multiple': (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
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

def z_scores(p):
    """Altman Z' of every firm from its five ratios (x4 = book equity / total liabilities = (1 - leverage) / leverage)."""
    x4 = (1.0 - np.asarray(p.leverage, dtype=float)) / np.asarray(p.leverage, dtype=float)
    ratios = np.vstack([
        np.asarray(p.x1_working_capital, dtype=float),
        np.asarray(p.x2_retained_earnings, dtype=float),
        np.asarray(p.x3_ebit, dtype=float),
        x4,
        np.asarray(p.x5_sales, dtype=float),
    ])
    return np.asarray(p.z_weights, dtype=float) @ ratios


def _logit(q):
    q = np.clip(np.asarray(q, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(q / (1.0 - q))


def logit_coefficients(p):
    """Intercept and slope of logit(PD) on Z' for the current ``logit_scale``, anchored at (pd_anchor_z, pd_anchor)."""
    b = float(p.logit_slope) * float(p.logit_scale)
    a = float(_logit(p.pd_anchor)) - b * float(p.pd_anchor_z)
    return a, b


def default_probabilities(p, z=None):
    """One-year default probability of a Z' score under the logistic mapping (defaults to the firms' scores)."""
    a, b = logit_coefficients(p)
    if z is None:
        z = z_scores(p)
    return 1.0 / (1.0 + np.exp(-(a + b * np.asarray(z, dtype=float))))


def market_default_probability(p):
    """Default probability the market uses: the Z' probabilities regressed on leverage alone.

    The rating-style view prices a firm off a single trigger, its leverage ratio x4; the fitted
    logit line is the best linear function of x4 for the true logit(PD), so the market is right on
    average and wrong name by name wherever the other four ratios carry information.
    """
    x4 = (1.0 - np.asarray(p.leverage, dtype=float)) / np.asarray(p.leverage, dtype=float)
    design = np.vstack([np.ones_like(x4), x4]).T
    coef = np.linalg.lstsq(design, _logit(default_probabilities(p)), rcond=None)[0]
    return 1.0 / (1.0 + np.exp(-(design @ coef)))


def _hazard(p):
    """Annual default intensity implied by the Z' default probability."""
    return -np.log1p(-np.clip(default_probabilities(p), 1e-10, 0.999))


def market_hazard(p):
    """Annual default intensity the market uses (leverage-only probability)."""
    return -np.log1p(-np.clip(market_default_probability(p), 1e-10, 0.999))


def quoted_spreads(p):
    """Annual spreads quoted by the leverage-only market, with a name-specific error and a risk premium."""
    return float(p.lgd) * market_default_probability(p) * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)


def _spread_lgd_h(p):
    """Annual quoted spreads (decimal), loss given default and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def _period_pd(p):
    """Per-period default probability under the Z' implied constant hazard."""
    return -np.expm1(-_hazard(p) / float(p.ppy))


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under the Z' default probabilities."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the bond book under Z' default probabilities; model vs equal weight."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    pd_z, pd_mkt = default_probabilities(p), market_default_probability(p)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted_z": float(w @ pd_z),
            "PD_weighted_market": float(w @ pd_mkt),
            "PD_ratio_spread": float((pd_z / pd_mkt).max() / (pd_z / pd_mkt).min()),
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
        "index": 47,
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
