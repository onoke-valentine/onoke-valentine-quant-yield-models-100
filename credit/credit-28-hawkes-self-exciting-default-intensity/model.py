"""Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation

Models default contagion with a multivariate Hawkes process: every default
permanently raises the baseline intensity of the defaulting name and of its
sector peers, with an exponential decay. The stationary intensity is the
linear system (I − Α)⁻¹μ, the quoted spreads are set on it and the model sells
protection on the names whose spread most exceeds their stationary expected
loss per unit of clustered-loss volatility.

Model 28 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-28-hawkes-self-exciting-default-intensity"
TITLE = "Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'baseline_intensity': (0.02894, 0.05781, 0.0145, 0.10594, 0.01894, 0.14406, 0.04781, 0.0045),
    'excitation_self': 0.6,
    'excitation_cross': 0.3,
    'excitation_decay': 8.0,
    'sector_of_name': (0, 0, 0, 0, 1, 1, 1, 1),
    'lgd': 0.45,
    'quoted_spreads': (4.06, 2.305, 2.8, 3.34, 2.935, 3.7, 5.5, 0.64),
    'substeps': 4,
    'mtm_vol': 0.01,
    'risk_aversion': 5.0,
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

def excitation_matrix(p):
    """Alpha_{kj}: intensity added to name k by a default of name j, shape (K, K)."""
    sector = np.asarray(p.sector_of_name, dtype=int)
    K = sector.size
    same = (sector[:, None] == sector[None, :])
    A = np.where(np.eye(K, dtype=bool), float(p.excitation_self),
                 np.where(same, float(p.excitation_cross), 0.0))
    return A


def branching_ratio(p):
    """Spectral radius of A / beta: the process is stable when it is below one."""
    return float(np.max(np.abs(np.linalg.eigvals(excitation_matrix(p) / float(p.excitation_decay)))))


def stationary_intensity(p):
    """Long-run default intensity of every name, (I - A/beta)^-1 mu."""
    mu = np.asarray(p.baseline_intensity, dtype=float)
    K = mu.size
    A = excitation_matrix(p) / float(p.excitation_decay)
    return np.linalg.solve(np.eye(K) - A, mu)


def _loss_draws(p, rng, n):
    """Monthly loss counts of every name on n scenarios, shape (n, T, K), from the Hawkes simulation."""
    mu = np.asarray(p.baseline_intensity, dtype=float)
    K = mu.size
    T = int(p.T)
    h = 1.0 / float(p.ppy)
    m = int(p.substeps)
    dt = h / m
    beta = float(p.excitation_decay)
    alpha = excitation_matrix(p)
    jump_scale = (1.0 - np.exp(-beta * dt)) / (beta * dt)   # keeps the discrete stationary intensity exact
    lam = np.broadcast_to(mu, (n, K)).copy()
    counts = np.zeros((n, T, K))
    intensity_sum = np.zeros(K)
    for t in range(T):
        for _ in range(m):
            events = (rng.random((n, K)) < -np.expm1(-lam * dt)).astype(float)
            lam = mu[None, :] + (lam - mu[None, :]) * np.exp(-beta * dt) + events @ (alpha * jump_scale).T
            counts[:, t, :] += events
        intensity_sum += lam.mean(axis=0)
    return counts, intensity_sum / T


def _moments(p):
    """Per-period moments of the protection book under Hawkes clustering."""
    spread = np.asarray(p.quoted_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    lam = stationary_intensity(p)
    mu = (spread - lgd * lam) * h
    counts, _ = _loss_draws(p, np.random.default_rng(5151), 20000)
    losses = lgd * counts
    cov = np.zeros((spread.size, spread.size))
    for t in range(T):
        cov += np.cov(losses[:, t, :], rowvar=False) / T
    S = cov + (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def simulate(p, rng):
    """Simulate the self-exciting intensities, the default counts and the protection-seller returns."""
    w = optimal_weights(p)
    spread = np.asarray(p.quoted_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    n, T = int(p.n_paths), int(p.T)
    K = spread.size
    wb = np.full(K, 1.0 / K)
    counts, intensity_mean = _loss_draws(p, rng, n)                  # (n, T, K)
    ret = spread[None, None, :] * h - lgd * counts
    noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal((T, n))
    r = np.einsum("ntk,k->tn", ret, w) + noise
    rb = np.einsum("ntk,k->tn", ret, wb) + noise
    lam = stationary_intensity(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "stationary_intensity_weighted": float(w @ lam),
            "simulated_intensity_weighted": float(w @ intensity_mean),
            "branching_ratio": branching_ratio(p),
            "expected_loss_weighted": float(w @ (lgd * lam)),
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
        "index": 28,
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
