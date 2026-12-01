"""First-to-Default Basket Premium Allocation

Sells first-to-default protection on six overlapping baskets of five
obligors. The fair premium of every basket is obtained from the survival
function of the minimum of the obligors' default times under a one-factor
Gaussian copula (Gauss–Hermite quadrature); quoted premiums are the fair
value times a basket-specific multiple. The model concentrates on the baskets
whose premium most exceeds the expected first-default loss per unit of
risk, accounting for the obligors the baskets share.

Model 24 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-24-first-to-default-basket-premium"
TITLE = "First-to-Default Basket Premium Allocation"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 1,
    'T': 3,
    'obligor_spreads': (3.2, 1.45, 6.8, 2.1, 9.4, 0.95, 4.6, 1.8, 7.5, 2.6),
    'lgd': 0.55,
    'correlation': 0.25,
    'baskets': ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (0, 2, 4, 6, 8), (1, 3, 5, 7, 9), (0, 1, 5, 6, 7), (2, 3, 4, 8, 9)),
    'premium_multiple': (1.3, 0.9, 1.6, 0.85, 1.45, 1.0),
    'mtm_vol': 0.005,
    'risk_aversion': 8.0,
    'max_weight': 0.4,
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

GH_NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(96)
GH_WEIGHTS = GH_WEIGHTS / np.sqrt(2.0 * np.pi)


def _hazard(p):
    """Default intensity of every obligor implied by its CDS spread (recovery of par)."""
    spread = np.asarray(p.obligor_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    inner = np.clip((np.exp(-spread) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    return -np.log(inner)


def obligor_survival(p, t):
    """Survival probability of every obligor at the times t, shape (len(t), m)."""
    return np.exp(-_hazard(p)[None, :] * np.asarray(t, dtype=float)[:, None])


def basket_survival(p, basket, t):
    """Survival probability of the first-to-default event of one basket at the times t."""
    rho = float(p.correlation)
    q = np.clip(obligor_survival(p, t)[:, list(basket)], 1e-15, 1.0 - 1e-15)  # (T, m)
    trigger = norm.ppf(q)
    cond = norm.cdf((trigger[:, None, :] - np.sqrt(rho) * GH_NODES[None, :, None]) / np.sqrt(1.0 - rho))
    joint = np.exp(np.log(cond).sum(axis=-1))                          # (T, N)
    return joint @ GH_WEIGHTS


def fair_premiums(p):
    """Fair first-to-default premium of every basket and its expected premium duration."""
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    lgd = float(p.lgd)
    grid_prev = np.arange(T) * h                                       # t_{j-1}
    fair = np.zeros(len(p.baskets))
    duration = np.zeros_like(fair)
    for b, basket in enumerate(p.baskets):
        surv_prev = basket_survival(p, basket, grid_prev)
        surv_T = basket_survival(p, basket, np.array([T * h]))[0]
        pv_premium = h * surv_prev.sum()
        fair[b] = lgd * (1.0 - surv_T) / pv_premium
        duration[b] = pv_premium / (T * h)
    return fair, duration


def quoted_premiums(p):
    """Market premium of every basket: fair value times the basket multiple."""
    fair, _ = fair_premiums(p)
    return fair * np.asarray(p.premium_multiple, dtype=float)


def _default_time_draws(p, rng, n):
    """Default times (in years) of every obligor under the Gaussian copula, shape (n, m)."""
    hazard = _hazard(p)
    rho = float(p.correlation)
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, hazard.size))
    uniform = np.clip(norm.cdf(shock), 1e-12, 1.0 - 1e-12)
    return -np.log1p(-uniform) / hazard[None, :]


def basket_period_returns(p, first_default):
    """Per-period return of every basket for given first-default times, shape (n, T, B).

    The quoted premium is earned in every period that starts with the basket
    alive; the loss given default is paid in the period of the first default.
    """
    n = first_default.shape[0]
    T = int(p.T)
    h = 1.0 / float(p.ppy)
    lgd = float(p.lgd)
    quoted = quoted_premiums(p)
    periods = np.arange(1, T + 1) * h
    fd = first_default[:, None, :]                                      # (n, 1, B)
    alive = fd > (periods[None, :, None] - h)                            # (n, T, B)
    hit = alive & (fd <= periods[None, :, None])
    return quoted[None, None, :] * h * alive - lgd * hit


def _moments(p):
    """Per-period moments of the basket book from a fixed-seed copula simulation."""
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    tau = _default_time_draws(p, np.random.default_rng(8080), 40000)
    first_default = np.stack([tau[:, list(b)].min(axis=1) for b in p.baskets], axis=1)
    ret = basket_period_returns(p, first_default)                        # (n, T, B)
    mu = ret.mean(axis=(0, 1))
    cov = np.zeros((len(p.baskets), len(p.baskets)))
    for t in range(T):
        cov += np.cov(ret[:, t, :], rowvar=False) / T
    S = cov + (p.mtm_vol ** 2) * h * np.eye(len(p.baskets))
    return mu, S


def simulate(p, rng):
    """Simulate the copula default times and the resulting basket premiums and losses."""
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(len(p.baskets), 1.0 / len(p.baskets))
    tau = _default_time_draws(p, rng, n)
    first_default = np.stack([tau[:, list(b)].min(axis=1) for b in p.baskets], axis=1)
    ret = basket_period_returns(p, first_default)                        # (n, T, B)
    noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal((T, n))
    r = np.einsum("ntb,b->tn", ret, w) + noise
    rb = np.einsum("ntb,b->tn", ret, wb) + noise
    fair, duration = fair_premiums(p)
    quoted = quoted_premiums(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "quoted_premium_weighted": float(w @ quoted),
            "fair_premium_weighted": float(w @ fair),
            "premium_duration_weighted": float(w @ duration),
            "expected_first_default_loss_weighted": float(w @ (fair * duration)),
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
        "index": 24,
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
