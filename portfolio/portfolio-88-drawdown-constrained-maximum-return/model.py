"""Drawdown-Constrained Maximum-Return Linear Program

Maximises the expected return subject to a hard limit on the worst peak-to-trough loss observed on a set of training paths - the allocation counterpart of the Calmar ratio and the drawdown-modified VaR of Chekhlov, Kogan and Uryasev.  On scenario paths the running peak is a set of linear inequalities in the weights, so the whole problem is a linear program solved with HiGHS.  The resulting book cuts the drawdown of the equal-weighted benchmark sharply on fresh paths at the cost of some expected return; tightening the budget trades return for drawdown protection.

Model 88 of 100 in the ``Portfolio Optimization`` family of the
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


FAMILY = "portfolio"
SLUG = "portfolio-88-drawdown-constrained-maximum-return"
TITLE = "Drawdown-Constrained Maximum-Return Linear Program"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'mus': (0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028),
    'vols': (0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045),
    'betas': (1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1),
    'factor_vol': 0.15,
    'max_weight': 0.4,
    'n_train': 60,
    'train_periods': 24,
    'drawdown_budget': 0.2,
    'history_seed': 3,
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

def _asset_inputs(p):
    """Expected returns, volatilities, factor betas and idiosyncratic volatilities."""
    mu = np.asarray(p.mus, dtype=float)
    vols = np.asarray(p.vols, dtype=float)
    betas = np.asarray(p.betas, dtype=float)
    idio = np.sqrt(np.maximum(vols ** 2 - (betas * float(p.factor_vol)) ** 2, 1e-10))
    return mu, vols, betas, idio


def _covariance(p):
    """Annual one-factor covariance matrix of the asset classes."""
    _, _, betas, idio = _asset_inputs(p)
    b = betas * float(p.factor_vol)
    return np.outer(b, b) + np.diag(idio ** 2)


def _moments(p):
    """Per-period moments implied by the one-factor model."""
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    return mu * h, _covariance(p) * h

def _project_capped_simplex(W, cap, iters=48):
    """Project each row of ``W`` onto {sum w = 1, 0 <= w <= cap}.

    The projection is min(max(v + tau, 0), cap) where tau is the unique root of
    sum_k min(max(v_k + tau, 0), cap) = 1; the shifted-and-clipped sum increases
    continuously from 0 (tau = -max v) to K cap (tau = cap - min v), so that
    interval brackets the root for every row and bisection converges to it.
    """
    lo, hi = -W.max(axis=1), cap - W.min(axis=1)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = np.clip(W + mid[:, None], 0.0, cap).sum(axis=1)
        under = s < 1.0
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return np.clip(W + (0.5 * (lo + hi))[:, None], 0.0, cap)

def _mv_rows(mu, S, gamma, cap, iters=80):
    """Vectorised capped long-only mean-variance: one row of ``mu`` per scenario.

    Projected gradient with step 1/L, L = gamma * lambda_max(S), run for ``iters``
    iterations on all rows simultaneously; every row is projected onto the capped
    simplex at every step, so the result is feasible row by row.
    """
    n, K = mu.shape
    W = np.full((n, K), 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        G = -(mu - gamma * (Y @ S))
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W

from scipy.optimize import linprog
from scipy.sparse import csr_matrix

def training_paths(p, rng):
    """``n_train`` paths of ``train_periods`` monthly returns from the true process."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    T, N = int(p.train_periods), int(p.n_train)
    factor = rng.standard_normal((T, N))
    common = float(p.factor_vol) * np.sqrt(h) * factor
    R = (mu * h)[None, None, :] + betas[None, None, :] * common[:, :, None]
    R = R + idio[None, None, :] * np.sqrt(h) * rng.standard_normal((T, N, K))
    return R


def pathwise_max_drawdown(R, w):
    """Mean over paths of the largest peak-to-trough loss of the cumulative-return path of book ``w``."""
    cum = np.cumsum(R @ w, axis=0)
    peak = np.maximum.accumulate(np.vstack([np.zeros((1, R.shape[1])), cum]), axis=0)
    return float((peak[1:] - cum).max(axis=0).mean()), float((peak[1:] - cum).max())


def drawdown_book(R, mu_period, cap, budget):
    """Maximum-return linear program with a pathwise drawdown budget (Chekhlov, Kogan and Uryasev, 2005).

    With cumulative returns c_t(w) = sum_{s<=t} R_s w and running peak m_t >= c_s(w) for all s <= t
    (including the initial level c_0 = 0), the drawdown of a path at t is m_t - c_t(w), so the constraint
    "drawdown <= budget on every path and every date" is linear in (w, m):

        max   mu' w
        s.t.  m_{t,n} >= m_{t-1,n},   m_{t,n} >= c_{t,n}(w),   m_{t,n} - c_{t,n}(w) <= budget,
              sum w = 1,  0 <= w <= cap,  m_{0,n} >= 0.

    The program maximises the per-period expected return subject to a hard limit on the worst drawdown
    observed over the training paths - the allocation counterpart of the Calmar ratio.  If the budget is
    infeasible the minimum-variance book is returned.
    """
    T, N, K = R.shape
    cum = np.cumsum(R, axis=0)                       # (T, N, K), linear in w
    n_m = T * N
    c = np.concatenate([-mu_period, np.zeros(n_m)])
    rows, cols, vals, b = [], [], [], []
    row = 0
    # m_{t,n} >= c_{t,n}(w)           ->  cum_{t,n} w - m_{t,n} <= 0
    for t in range(T):
        for n in range(N):
            j = t * N + n
            for k in range(K):
                rows.append(row); cols.append(k); vals.append(cum[t, n, k])
            rows.append(row); cols.append(K + j); vals.append(-1.0)
            b.append(0.0)
            row += 1
    # m_{t,n} - c_{t,n}(w) <= budget  (the drawdown at t is the running peak minus the current level)
    for t in range(T):
        for n in range(N):
            j = t * N + n
            for k in range(K):
                rows.append(row); cols.append(k); vals.append(-cum[t, n, k])
            rows.append(row); cols.append(K + j); vals.append(1.0)
            b.append(budget)
            row += 1
    # m_{t,n} >= m_{t-1,n}  (t >= 1); m_{0,n} >= 0 through the bounds (the initial level 0 is a peak candidate)
    for t in range(1, T):
        for n in range(N):
            rows.append(row); cols.append(K + (t - 1) * N + n); vals.append(1.0)
            rows.append(row); cols.append(K + t * N + n); vals.append(-1.0)
            b.append(0.0)
            row += 1
    A_ub = csr_matrix((vals, (rows, cols)), shape=(row, K + n_m))
    A_eq = csr_matrix(([1.0] * K, ([0] * K, list(range(K)))), shape=(1, K + n_m))
    bounds = [(0.0, cap)] * K + [(0.0, None)] * n_m
    res = linprog(c, A_ub=A_ub, b_ub=np.array(b), A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        return None
    w = np.clip(res.x[:K], 0.0, None)
    return w / w.sum()


def optimal_weights(p):
    """Maximum-return book whose drawdown on every training path is within the budget."""
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    R = training_paths(p, np.random.default_rng(int(p.history_seed)))
    w = drawdown_book(R, mu * h, float(p.max_weight), float(p.drawdown_budget))
    if w is None:
        S = _covariance(p) * h
        w = _mv_rows(np.zeros((1, mu.size)), S, 1.0, float(p.max_weight), iters=400)[0]
    return w


def _diagnostics(p, w):
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    R = training_paths(p, np.random.default_rng(int(p.history_seed)))
    dd_mean, dd_max = pathwise_max_drawdown(R, w)
    wb = np.full(mu.size, 1.0 / mu.size)
    ew_mean, ew_max = pathwise_max_drawdown(R, wb)
    return {"training_max_drawdown": dd_max, "training_mean_drawdown": dd_mean,
            "ew_training_max_drawdown": ew_max, "ew_training_mean_drawdown": ew_mean,
            "expected_return": float(w @ mu)}

def simulate(p, rng):
    """Monte-Carlo of the model book and the equal-weighted benchmark on identical asset shocks."""
    mu, vols, betas, idio = _asset_inputs(p)
    w = optimal_weights(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    factor = rng.standard_normal((T, n))
    common = float(p.factor_vol) * np.sqrt(h) * factor
    r = (w @ mu) * h + (w @ betas) * common
    rb = (wb @ mu) * h + (wb @ betas) * common
    for k in range(K):
        shock = idio[k] * np.sqrt(h) * rng.standard_normal((T, n))
        r += w[k] * shock
        rb += wb[k] * shock
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    S = _covariance(p)
    extra = {
        "expected_return": float(w @ mu),
        "portfolio_vol": float(np.sqrt(w @ S @ w)),
        "active_share": float(np.abs(w - wb).sum()),
        "effective_n": float(1.0 / np.sum(w ** 2)),
        "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
    }
    extra.update(_diagnostics(p, w))
    return Outcome(r=r, rb=rb, w=w, extra=extra)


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
        "index": 88,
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
