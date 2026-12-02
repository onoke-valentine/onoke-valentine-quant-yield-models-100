"""Dynamic Risk-Aversion Allocation

Lets the risk aversion itself move with the market: the
trailing volatility of the equal-weight book scales the mean-variance penalty
exponentially, so the book de-risks automatically when turbulence rises and
re-riskens when it fades — a volatility-responsive version of the
mean-variance rule executed path-wise on the simulated scenarios.
Benchmarked against the equal-weighted naive book on the same scenarios.

Model 97 of 100 in the ``Portfolio Optimization`` family of the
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

FAMILY = "portfolio"
SLUG = "portfolio-97-dynamic-risk-aversion"
TITLE = "Dynamic Risk-Aversion Allocation"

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
    'risk_aversion': 4.0,
    'max_weight': 0.4,
    'vol_window': 6,
    'gamma_sensitivity': 2.0,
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

def _slsqp_weights(fun, jac, K, lower, upper, constraints=(), x0=None):
    """Solve a bounded weight problem with sum(w) = 1 by SLSQP."""
    x0 = np.full(K, 1.0 / K) if x0 is None else np.asarray(x0, dtype=float)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}]
    cons = cons + list(constraints)
    res = minimize(
        fun, x0, jac=jac, method="SLSQP", bounds=[(lower, upper)] * K,
        constraints=cons, options={"maxiter": 400, "ftol": 1e-12},
    )
    w = res.x if res.success else x0
    w = np.clip(np.nan_to_num(np.asarray(w, dtype=float), nan=0.0), lower, upper)
    total = w.sum()
    return w / total if abs(total) > 1e-12 else np.asarray(x0, dtype=float)

def _asset_paths(p, rng, S):
    """(S, T, K) per-period returns of the K asset classes on common + idio shocks."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    T = int(p.T)
    h = 1.0 / float(p.ppy)
    common = float(p.factor_vol) * np.sqrt(h) * rng.standard_normal((S, T))
    P = mu[None, None, :] * h + betas[None, None, :] * common[:, :, None]
    for k in range(K):
        P[:, :, k] += idio[k] * np.sqrt(h) * rng.standard_normal((S, T))
    return P


def _outcome_paths(p, rng, W, extra=None):
    """Outcome for static (K,) or per-scenario (S, T, K) weights vs equal-weight benchmark."""
    P = _asset_paths(p, rng, int(p.n_paths))
    K = P.shape[2]
    wb = np.full(K, 1.0 / K)
    W0 = np.asarray(W, dtype=float)
    Wb = np.broadcast_to(W0, P.shape) if W0.ndim == 1 else W0
    r = np.einsum("ijk,ijk->ij", P, Wb)
    rb = P.mean(axis=2)
    w0 = W0 if W0.ndim == 1 else W0[0, 0]
    e = {
        "expected_return": float(w0 @ _asset_inputs(p)[0]),
        "portfolio_vol": float(np.sqrt(w0 @ _covariance(p) @ w0)),
        "active_share": float(np.abs(w0 - wb).sum()),
    }
    if extra:
        e.update({k: float(v) for k, v in extra.items()})
    return Outcome(r=r.T.copy(), rb=rb.T.copy(), w=np.array(w0, dtype=float), extra=e)

def _mv_book(p, gamma):
    """Long-only mean-variance weights at risk aversion ``gamma``."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    h = 1.0 / float(p.ppy)
    mu_h, S_h = mu * h, S * h
    K = mu.size

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def _gmv_book(p):
    """Long-only global minimum-variance weights."""
    S = _covariance(p)
    K = S.shape[0]
    return _slsqp_weights(
        lambda w: float(w @ S @ w), lambda w: 2.0 * (S @ w), K, 0.0, float(p.max_weight)
    )


def _erc_book(p):
    """Equal-risk-contribution weights via the log-barrier formulation."""
    S = _covariance(p)
    K = S.shape[0]

    def f(w):
        return 0.5 * float(w @ S @ w) - np.log(np.maximum(w, 1e-12)).sum() / K

    def g(w):
        return S @ w - 1.0 / (K * np.maximum(w, 1e-12))

    return _slsqp_weights(f, g, K, 1e-6, 10.0)


def _inverse_vol_book(p):
    """Weights proportional to inverse volatility."""
    vols = _asset_inputs(p)[1]
    w = 1.0 / np.maximum(vols, 1e-12)
    return w / w.sum()


def _max_div_book(p):
    """Long-only weights maximising the diversification ratio."""
    vols = _asset_inputs(p)[1]
    S = _covariance(p)
    K = vols.size

    def neg_dr(w):
        var = max(float(w @ S @ w), 1e-18)
        return -float(w @ vols) / np.sqrt(var)

    return _slsqp_weights(neg_dr, None, K, 0.0, float(p.max_weight))

def simulate(p, rng):
    """Path-wise allocation with volatility-scaled risk aversion."""
    P = _asset_paths(p, rng, int(p.n_paths))
    S, T, K = P.shape
    gamma0 = float(p.risk_aversion)
    kappa = float(p.gamma_sensitivity)
    window = max(1, int(p.vol_window))
    rb_all = P.mean(axis=2)
    vol_bar = float(np.sqrt(float(p.ppy) * np.mean(rb_all[:, :12] ** 2)))

    grid = gamma0 * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    books = np.array([_mv_book(p, g) for g in grid])

    W = np.empty((S, T, K))
    r = np.zeros((T, S))
    for t in range(T):
        lo = max(0, t - window)
        hist = rb_all[:, lo:t] if t > 0 else np.zeros((S, 1))
        vol = np.sqrt(float(p.ppy) * np.mean(hist ** 2, axis=1))
        gamma_t = gamma0 * (vol / max(vol_bar, 1e-12)) ** kappa
        idx = np.argmin(np.abs(gamma_t[:, None] - grid[None, :]), axis=1)
        W[:, t, :] = books[idx]
        r[t] = np.einsum("sk,sk->s", P[:, t, :], W[:, t, :])

    return Outcome(
        r=r, rb=rb_all.T.copy(), w=books[2].copy(),
        extra={"base_gamma": float(gamma0)},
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
        "index": 97,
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
