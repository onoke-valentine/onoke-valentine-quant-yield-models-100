"""Frye-Jacobs Systematic Loss-Given-Default Book

Prices a book of ten bonds when the loss given default is
systematic, as in Frye and Jacobs (2012): every name's LGD is a linear
function of the same factor that drives defaults, clipped to [0, 1], so
losses are largest exactly when defaults cluster. The one-factor Gaussian
copula then gives conditional default probabilities and conditional LGDs, and
Gauss-Hermite quadrature over the factor delivers the expected loss, the full
loss covariance and the stressed LGD and loss in closed form. The market
quotes every name at a flat premium over its own recovery-study LGD times the
Merton probability of default, ignoring the systematic component, so the
names whose LGD is most cycle-sensitive are the most underpriced for their
tail. The model's long-only mean-variance book is compared with the
equal-weighted book on identical annual scenarios.

Model 40 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-40-frye-jacobs-systematic-lgd"
TITLE = "Frye-Jacobs Systematic Loss-Given-Default Book"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 1,
    'T': 10,
    'asset_vols': (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1),
    'leverage': (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    'asset_drift': 0.04,
    'horizon': 1.0,
    'lgd_intercept': (0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45),
    'lgd_sensitivity': (0.25, 0.2, 0.15, 0.3, 0.1, 0.25, 0.2, 0.15, 0.3, 0.1),
    'lgd_scale': 1.0,
    'correlation': 0.18,
    'market_lgd': (0.6, 0.3, 0.55, 0.3, 0.6, 0.38, 0.58, 0.32, 0.56, 0.4),
    'risk_premium': 1.5,
    'mtm_vol': 0.03,
    'risk_aversion': 8.0,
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

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(96)
GH_W = GH_W / GH_W.sum()


def _hazard(p):
    """Annual default intensity implied by the Merton distance to default of the shared universe."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def annual_pd(p):
    """One-year default probability of every name."""
    return -np.expm1(-_hazard(p))


def period_pd(p):
    """Per-period default probability of every name."""
    return -np.expm1(-_hazard(p) / float(p.ppy))


def sensitivities(p):
    """LGD sensitivities b_k, scaled by ``lgd_scale``."""
    return np.asarray(p.lgd_sensitivity, dtype=float) * float(p.lgd_scale)


def conditional_pd(p, z):
    """Default probability of every name given the systematic factor z (z broadcasts along the first axis)."""
    rho = float(p.correlation)
    z = np.asarray(z, dtype=float)[..., None]
    return norm.cdf((norm.ppf(period_pd(p)) - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))


def conditional_lgd(p, z):
    """Loss given default of every name given the systematic factor z, clipped to [0, 1]."""
    a = np.asarray(p.lgd_intercept, dtype=float)
    z = np.asarray(z, dtype=float)[..., None]
    return np.clip(a - sensitivities(p) * z, 0.0, 1.0)


def expected_lgd(p):
    """Unconditional mean loss given default of every name."""
    return GH_W @ conditional_lgd(p, GH_X)


def expected_loss(p):
    """Expected loss per unit of notional per period, including the systematic-LGD premium."""
    return GH_W @ (conditional_pd(p, GH_X) * conditional_lgd(p, GH_X))


def independent_loss(p):
    """Expected loss an independent-LGD model computes: PD times mean LGD."""
    return period_pd(p) * expected_lgd(p)


def closed_form_loss(p):
    """Expected loss without the [0, 1] clipping: a p + b sqrt(rho) phi(Phi^-1(p))."""
    rho = float(p.correlation)
    pd = period_pd(p)
    a = np.asarray(p.lgd_intercept, dtype=float)
    return a * pd + sensitivities(p) * np.sqrt(rho) * norm.pdf(norm.ppf(pd))


def loss_moments(p):
    """Per-name expected loss and the full loss covariance (per unit of notional, per period)."""
    pdz, lgdz = conditional_pd(p, GH_X), conditional_lgd(p, GH_X)
    m = pdz * lgdz
    mu = GH_W @ m
    centred = m - mu
    cov = centred.T @ (centred * GH_W[:, None])
    cov += np.diag(GH_W @ (pdz * (1.0 - pdz) * lgdz ** 2))
    return mu, 0.5 * (cov + cov.T)


def stress_weights(alpha):
    """Gauss-Hermite weights re-normalised on the worst alpha tail of the factor.

    The indicator of the tail region is integrated by the same quadrature, so the
    stressed expectations are accurate to a fraction of a percent rather than to
    machine precision.
    """
    c = norm.ppf(float(alpha))
    tail = np.where(GH_X <= c, GH_W, 0.0)
    return tail / tail.sum()


def stress_lgd(p, alpha=0.05):
    """Expected loss given default of every name in the worst alpha tail of the systematic factor."""
    return stress_weights(alpha) @ conditional_lgd(p, GH_X)


def stress_loss(p, alpha=0.05):
    """Expected loss of every name in the worst alpha tail of the systematic factor."""
    return stress_weights(alpha) @ (conditional_pd(p, GH_X) * conditional_lgd(p, GH_X))


def quoted_spreads(p):
    """Market quotes: recovery-study LGD times the Merton PD, times a flat premium."""
    return np.asarray(p.market_lgd, dtype=float) * annual_pd(p) * (1.0 + float(p.risk_premium))


def _moments(p):
    """Per-period expected excess return and covariance of the default-risky book."""
    h = 1.0 / float(p.ppy)
    mu = (quoted_spreads(p) * h - expected_loss(p))
    _, cov = loss_moments(p)
    cov = cov + (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, cov


def simulate(p, rng):
    """Annual one-factor simulation of the book: defaults and LGDs share the systematic factor."""
    w = optimal_weights(p)
    K = w.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    spread = quoted_spreads(p)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z = rng.standard_normal(n)                                    # one systematic factor per scenario
        pdz = conditional_pd(p, z)
        loss = (rng.random((n, K)) < pdz).astype(float) * conditional_lgd(p, z)
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "EL": float(w @ expected_loss(p)),
            "EL_independent": float(w @ independent_loss(p)),
            "systematic_share": float(1.0 - (w @ independent_loss(p)) / (w @ expected_loss(p))),
            "stress_LGD_95": float(w @ stress_lgd(p, 0.05)),
            "stress_loss_95": float(w @ stress_loss(p, 0.05)),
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
        "index": 40,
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
