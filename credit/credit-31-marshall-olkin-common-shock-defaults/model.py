"""Marshall-Olkin Common-Shock Default Dependence

Models default dependence with the Marshall-Olkin shock model: every
name carries an idiosyncratic Poisson default clock, but sector and economy-wide
shocks arrive on their own Poisson processes and trigger several names at once,
so default times share a singular component. The model knows each name's
probability of being carried away by a shock, while the market prices every
name on its sector's average susceptibility plus a premium. The mean-variance
book therefore tilts towards names that are overcharged for shock risk they
do not actually carry, and is compared with an equal-weighted book on the same
shock paths.

Model 31 of 100 in the ``Credit Derivative Optimization`` family of the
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

FAMILY = "credit"
SLUG = "credit-31-marshall-olkin-common-shock-defaults"
TITLE = "Marshall-Olkin Common-Shock Default Dependence"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'idiosyncratic_intensity': (0.01, 0.012, 0.008, 0.02, 0.015, 0.011, 0.018, 0.006, 0.025, 0.03),
    'shock_susceptibility': (0.95, 0.85, 0.75, 0.15, 0.1, 0.9, 0.7, 0.5, 0.2, 0.1),
    'sector_of_name': (0, 0, 0, 0, 1, 1, 1, 1, 1, 1),
    'sector_shock_rate': (0.06, 0.045),
    'global_shock_rate': 0.02,
    'global_susceptibility': 0.25,
    'market_susceptibility': (0.56, 0.48),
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

def sector_of(p):
    return np.asarray(p.sector_of_name, dtype=int)


def market_intensity(p):
    """Default intensity the market attributes to every name (sector-average susceptibility)."""
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)[sec]
    pi_bar = np.asarray(p.market_susceptibility, dtype=float)[sec]
    return (np.asarray(p.idiosyncratic_intensity, dtype=float) + lam_s * pi_bar
            + float(p.global_shock_rate) * float(p.global_susceptibility))


def total_intensity(p):
    """True Marshall-Olkin default intensity of every name: own clock + sector shock + global shock."""
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)[sec]
    return (np.asarray(p.idiosyncratic_intensity, dtype=float)
            + lam_s * np.asarray(p.shock_susceptibility, dtype=float)
            + float(p.global_shock_rate) * float(p.global_susceptibility))


def pair_intensity(p, k, j):
    """Exponent of the joint survival exp(-Lambda_kj t) of names k and j."""
    lam = np.asarray(p.idiosyncratic_intensity, dtype=float)
    pi = np.asarray(p.shock_susceptibility, dtype=float)
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)
    pi_g = float(p.global_susceptibility)
    out = lam[k] + lam[j] + float(p.global_shock_rate) * (2.0 * pi_g - pi_g ** 2)
    if sec[k] == sec[j]:
        out += lam_s[sec[k]] * (pi[k] + pi[j] - pi[k] * pi[j])
    else:
        out += lam_s[sec[k]] * pi[k] + lam_s[sec[j]] * pi[j]
    return float(out)


def _period_pd(p):
    """Per-period default probability of every name under its total intensity."""
    return -np.expm1(-total_intensity(p) / float(p.ppy))


def _spread_lgd_h(p):
    """Quoted par spreads (decimal), LGD and the period length."""
    quoted = float(p.lgd) * market_intensity(p) * (1.0 + float(p.risk_premium))
    return quoted, float(p.lgd), 1.0 / float(p.ppy)


def loss_draws(p, rng, n):
    """Per-period losses of every name on n scenarios, shape (n, K), with common shocks."""
    h = 1.0 / float(p.ppy)
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)
    pi = np.asarray(p.shock_susceptibility, dtype=float)
    pi_g = float(p.global_susceptibility)
    shocks_s = rng.poisson(lam_s * h, size=(n, lam_s.size))[:, sec]
    shocks_g = rng.poisson(float(p.global_shock_rate) * h, size=(n, 1))
    idio = rng.random((n, pi.size)) < -np.expm1(-np.asarray(p.idiosyncratic_intensity, dtype=float) * h)
    via_sector = rng.random((n, pi.size)) < -np.expm1(np.log1p(-pi)[None, :] * shocks_s)
    via_global = rng.random((n, pi.size)) < -np.expm1(np.log1p(-pi_g) * shocks_g)
    return float(p.lgd) * (idio | via_sector | via_global)


def _moments(p):
    """Per-period mean and covariance of the book; the covariance embeds the co-default spikes."""
    spread, lgd, h = _spread_lgd_h(p)
    mu = spread * h - lgd * _period_pd(p)
    S = np.cov(loss_draws(p, np.random.default_rng(3131), 40000), rowvar=False)
    S += (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the shock-exposed book: model weights against equal weights on identical shocks."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    co_default = 0.0
    for t in range(T):
        loss = loss_draws(p, rng, n)
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
        if t == 0:
            co_default = float(np.mean((loss[:, 0] > 0.0) & (loss[:, 1] > 0.0)) * float(p.ppy))
    pd = _period_pd(p) * float(p.ppy)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ pd),
            "EL_annual": float(w @ (float(p.lgd) * pd)),
            "spread_carry": float(w @ spread),
            "co_default_probability_01": co_default,
            "shock_share_of_EL": float(w @ (total_intensity(p) - np.asarray(p.idiosyncratic_intensity, dtype=float))) / max(float(w @ total_intensity(p)), 1e-12),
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
        "index": 31,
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
