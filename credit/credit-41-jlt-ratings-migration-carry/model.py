"""Jarrow-Lando-Turnbull Ratings-Migration Carry Book

Models ten bonds as a continuous-time Markov chain across seven
rating classes and default, as in Jarrow, Lando and Turnbull (1997): the
generator combines class default intensities with one-notch upgrade and
downgrade rates, every name's own default intensities deviate from its class
average, and the risk-neutral chain is the actual chain run faster by the
risk premium (a deterministic time change). The risk premium is calibrated
tranche by tranche so that the risk-neutral survival curve of every name
reproduces the survival curve implied by the market's class spreads. The
market quotes every bond at its class spread - class default intensity times
loss given default times a flat premium - and reprices it at the new class
spread whenever it migrates, while the simulation lets names migrate and
default through a Gaussian-copula Markov chain. A long-only mean-variance
book overweights the names whose within-class intensity is below the class
average and underweights the downgrade-prone low classes; the benchmark is
the equal-weighted book on identical migration scenarios.

Model 41 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.linalg import expm
from scipy.optimize import brentq, minimize
from scipy.stats import norm

FAMILY = "credit"
SLUG = "credit-41-jlt-ratings-migration-carry"
TITLE = "Jarrow-Lando-Turnbull Ratings-Migration Carry Book"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'class_default_intensity': (0.0005, 0.002, 0.006, 0.015, 0.04, 0.09, 0.2),
    'upgrade_rate': (0.0, 0.03, 0.06, 0.08, 0.1, 0.12, 0.1),
    'downgrade_rate': (0.03, 0.05, 0.07, 0.09, 0.12, 0.15, 0.0),
    'name_rating': (5, 5, 5, 6, 4, 4, 3, 3, 2, 2),
    'within_class': (0.25, 0.6, 0.05, -0.3, 0.25, 0.6, 0.6, 0.8, 0.5, 1.0),
    'lgd': 0.45,
    'risk_premium': 1.5,
    'duration': 2.5,
    'correlation': 0.3,
    'mtm_vol': 0.02,
    'risk_aversion': 4.0,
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

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
N_CLASSES = len(RATINGS)
DEFAULT_STATE = N_CLASSES


def generator(p, k=None):
    """Generator matrix of the ratings chain of name k (or of the class-average chain if k is None)."""
    h = np.asarray(p.class_default_intensity, dtype=float)
    if k is not None:
        h = h * (1.0 + float(np.asarray(p.within_class, dtype=float)[k]))
    up, down = np.asarray(p.upgrade_rate, dtype=float), np.asarray(p.downgrade_rate, dtype=float)
    lam = np.zeros((N_CLASSES + 1, N_CLASSES + 1))
    for j in range(N_CLASSES):                                   # index 0 = AAA: upgrade = j -> j - 1
        if j > 0:
            lam[j, j - 1] = up[j]
        if j + 1 < N_CLASSES:
            lam[j, j + 1] = down[j]
        lam[j, DEFAULT_STATE] = h[j]
        lam[j, j] = -(up[j] + down[j] + h[j])
    return lam


def transition_matrix(p, k, years):
    """Transition matrix of name k over ``years`` (rows sum to one; default is absorbing)."""
    return expm(generator(p, k) * float(years))


def class_spreads(p):
    """Market spread of every rating class (decimal, annual): LGD x intensity x (1 + premium)."""
    return float(p.lgd) * np.asarray(p.class_default_intensity, dtype=float) * (1.0 + float(p.risk_premium))


def survival(p, k, years):
    """Actual survival probability of name k over ``years`` (scalar or array) from its current rating."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    r = int(np.asarray(p.name_rating)[k])
    return np.array([transition_matrix(p, k, t)[r, :N_CLASSES].sum() for t in years])


def market_survival(p, k, years):
    """Survival curve the market implies for name k: the class-average chain (no within-class deviation)."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    r = int(np.asarray(p.name_rating)[k])
    return np.array([transition_matrix(p, None, t)[r, :N_CLASSES].sum() for t in years])


def time_change(p, k, years):
    """JLT time change M(t): the actual time at which name k's survival equals the market's at t."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    r = int(np.asarray(p.name_rating)[k])
    target = market_survival(p, k, years)
    out = []
    for t, s in zip(years, target):
        f = lambda m: transition_matrix(p, k, m)[r, :N_CLASSES].sum() - s
        out.append(brentq(f, 1e-9, 50.0 * max(t, 0.1), xtol=1e-10) if s < 1.0 - 1e-12 else t)
    return np.array(out)


def risk_premium(p, k, years):
    """JLT risk premium mu_k(t) = M'(t) implied by the market curve (finite differences on the grid)."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    m = time_change(p, k, years)
    eps = 1e-4
    bump = time_change(p, k, years + eps)
    return (bump - m) / eps


def chain_moments(p):
    """Per-name per-period expected return and variance of the migration book under the model's chain."""
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    s = class_spreads(p)
    lgd, dur = float(p.lgd), float(p.duration)
    K = len(p.name_rating)
    mu = np.zeros(K)
    var = np.zeros(K)
    ret = np.zeros((N_CLASSES, N_CLASSES + 1))                        # one-step return from state j to state l
    for j in range(N_CLASSES):
        ret[j, :N_CLASSES] = s[j] * h - dur * (s - s[j])
        ret[j, DEFAULT_STATE] = -lgd
    for k in range(K):
        q = transition_matrix(p, k, h)
        mean_j = (q[:N_CLASSES] * ret).sum(axis=1)
        var_j = (q[:N_CLASSES] * (ret - mean_j[:, None]) ** 2).sum(axis=1)
        pi = np.zeros(N_CLASSES + 1)
        pi[int(np.asarray(p.name_rating)[k])] = 1.0
        acc_mu, acc_var = 0.0, 0.0
        for _ in range(T):
            acc_mu += pi[:N_CLASSES] @ mean_j
            acc_var += pi[:N_CLASSES] @ var_j
            pi = pi @ q
        mu[k] = acc_mu / T
        var[k] = acc_var / T + (float(p.mtm_vol) ** 2) * h
    return mu, var


def _moments(p):
    """Per-period mean vector and one-factor covariance of the migration book."""
    mu, var = chain_moments(p)
    v = np.sqrt(var)
    rho = float(p.correlation)
    S = rho * np.outer(v, v) + (1.0 - rho) * np.diag(var)
    return mu, S


def chain_paths(p, rng):
    """Per-name period returns of the Gaussian-copula Markov chain, shape (T, n, K)."""
    K = len(p.name_rating)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    s = class_spreads(p)
    lgd, dur = float(p.lgd), float(p.duration)
    rho = float(p.correlation)
    q = np.array([transition_matrix(p, k, h) for k in range(K)])
    cum = np.cumsum(q, axis=2)
    state = np.tile(np.asarray(p.name_rating, dtype=int), (n, 1))
    s_ext = np.append(s, 0.0)
    paths = np.zeros((T, n, K))
    for t in range(T):
        alive = state < DEFAULT_STATE
        u = norm.cdf(np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K)))
        new_state = np.empty_like(state)
        for k in range(K):
            thresholds = cum[k][state[:, k]]                            # (n, states)
            new_state[:, k] = np.minimum((thresholds < u[:, k][:, None]).sum(axis=1), DEFAULT_STATE)
        defaulted = (new_state == DEFAULT_STATE) & alive
        pnl = np.where(alive, s_ext[state] * h, 0.0)
        pnl -= np.where(defaulted, lgd, 0.0)
        pnl -= np.where(alive & ~defaulted, dur * (s_ext[new_state] - s_ext[state]), 0.0)
        pnl += np.where(alive, float(p.mtm_vol) * np.sqrt(h) * rng.standard_normal((n, K)), 0.0)
        paths[t] = pnl
        state = new_state
    return paths


def simulate(p, rng):
    """Gaussian-copula Markov-chain simulation of migrations and defaults; model vs equal weight."""
    w = optimal_weights(p)
    K = w.size
    wb = np.full(K, 1.0 / K)
    paths = chain_paths(p, rng)
    r, rb = paths @ w, paths @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_1y": float(w @ (1.0 - np.array([survival(p, k, 1.0)[0] for k in range(K)]))),
            "market_PD_1y": float(w @ (1.0 - np.array([market_survival(p, k, 1.0)[0] for k in range(K)]))),
            "class_spread": float(w @ class_spreads(p)[np.asarray(p.name_rating)]),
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
        "index": 41,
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
