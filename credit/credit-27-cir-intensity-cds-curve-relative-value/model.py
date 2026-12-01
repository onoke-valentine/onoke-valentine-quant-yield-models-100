"""Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value

Fits a Cox–Ingersoll–Ross default intensity to the 1-year and 3-year CDS
quotes of every name with the affine survival probability, prices the 5-year
premium off the fitted curve and sells protection where the quoted 5-year
spread is richest relative to the model. Defaults are simulated from the
exact non-central chi-square transition of the intensity, so the realised
losses come from the same stochastic-intensity world the model prices.

Model 27 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.optimize import least_squares, minimize, root
from scipy.stats import norm

FAMILY = "credit"
SLUG = "credit-27-cir-intensity-cds-curve-relative-value"
TITLE = "Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'kappa': 1.2,
    'sigma': 0.15,
    'lgd': 0.45,
    'intensity_now': (0.012, 0.045, 0.02, 0.07, 0.008, 0.11, 0.03, 0.15),
    'intensity_mean': (0.015, 0.03, 0.025, 0.05, 0.01, 0.08, 0.03, 0.12),
    'quoted_1y': (0.595, 1.759, 0.982, 2.828, 0.389, 4.43, 1.334, 6.186),
    'quoted_3y': (0.642, 1.514, 1.058, 2.442, 0.432, 3.931, 1.357, 5.774),
    'quoted_5y': (1.342, 1.814, 2.12, 2.539, 1.105, 3.569, 2.245, 5.579),
    'correlation': 0.15,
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

GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def cir_survival(kappa, sigma, r0, r_mean, t):
    """Affine CIR survival probability exp(A(t) - B(t) r0); r0 and r_mean broadcast against t."""
    gamma = np.sqrt(kappa ** 2 + 2.0 * sigma ** 2)
    t = np.asarray(t, dtype=float)
    e = np.exp(gamma * t) - 1.0
    denom = (gamma + kappa) * e + 2.0 * gamma
    B = 2.0 * e / denom
    A = (2.0 * kappa * np.asarray(r_mean, dtype=float)) / sigma ** 2 \
        * np.log(2.0 * gamma * np.exp((kappa + gamma) * t / 2.0) / denom)
    return np.exp(np.asarray(A) - np.asarray(B) * np.asarray(r0, dtype=float))


def par_spread(kappa, sigma, r0, r_mean, maturity, lgd):
    """Par CDS spread of a given maturity for scalar intensity parameters."""
    nodes = 0.5 * maturity * (GL_NODES + 1.0)
    weights = 0.5 * maturity * GL_WEIGHTS
    q = cir_survival(kappa, sigma, r0, r_mean, nodes)
    q_T = float(cir_survival(kappa, sigma, r0, r_mean, np.array([maturity]))[0])
    return lgd * (1.0 - q_T) / (weights @ q)


def calibrate(p, k):
    """Fit (r0, r_mean) of name k to its 1-year and 3-year quotes.

    A two-dimensional root solve in log-parameters; the quoted spreads are
    monotone in both parameters, so the system has a unique solution.
    """
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    q1 = float(p.quoted_1y[k]) / 100.0
    q3 = float(p.quoted_3y[k]) / 100.0

    def residual(log_params):
        r0, r_mean = np.exp(log_params)
        return [par_spread(kappa, sigma, r0, r_mean, 1.0, lgd) - q1,
                par_spread(kappa, sigma, r0, r_mean, 3.0, lgd) - q3]

    sol = root(residual, np.log([0.5 * (q1 + q3) / lgd, 0.5 * (q1 + q3) / lgd]), method="hybr", tol=1e-14)
    if not sol.success or not np.all(np.isfinite(sol.x)):
        sol = least_squares(lambda x: residual(x), np.log([0.02, 0.03]), bounds=(np.log([1e-7, 1e-6]), np.log([5.0, 3.0])), xtol=1e-15, ftol=1e-15)
    return float(np.exp(sol.x[0])), float(np.exp(sol.x[1]))


def fair_5y(p):
    """Model 5-year fair spread of every name from the calibrated curve."""
    out = np.zeros(len(p.quoted_5y))
    for k in range(out.size):
        r0, r_mean = calibrate(p, k)
        out[k] = par_spread(float(p.kappa), float(p.sigma), r0, r_mean, 5.0, float(p.lgd))
    return out


def richness(p):
    """Quoted minus model 5-year spread of every name (positive = rich)."""
    return np.asarray(p.quoted_5y, dtype=float) / 100.0 - fair_5y(p)


def _intensity_step(p, r, rng):
    """Exact non-central chi-square transition of every intensity over one period."""
    kappa, sigma = float(p.kappa), float(p.sigma)
    h = 1.0 / float(p.ppy)
    c = sigma ** 2 * (1.0 - np.exp(-kappa * h)) / (4.0 * kappa)
    df = 4.0 * kappa * np.asarray(p.intensity_mean, dtype=float) / sigma ** 2
    nonc = r * 4.0 * kappa * np.exp(-kappa * h) / (sigma ** 2 * (1.0 - np.exp(-kappa * h)))
    return c * rng.noncentral_chisquare(df[None, :], nonc)


def _default_draws(p, r, rng):
    """Default indicators given the intensities: Gaussian copula on the conditional PDs."""
    rho = float(p.correlation)
    h = 1.0 / float(p.ppy)
    K = r.shape[1]
    pd = -np.expm1(-r * h)
    shock = np.sqrt(rho) * rng.standard_normal((r.shape[0], 1)) + np.sqrt(1.0 - rho) * rng.standard_normal(r.shape)
    return norm.cdf(shock) < pd


def period_return_draws(p, n, T, seed):
    """Per-period returns of every name on n fixed-seed scenarios, shape (n, T, K)."""
    rng = np.random.default_rng(seed)
    quoted = np.asarray(p.quoted_5y, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    r_now = np.broadcast_to(np.asarray(p.intensity_now, dtype=float), (n, quoted.size)).copy()
    out = np.zeros((n, T, quoted.size))
    for t in range(T):
        defaulted = _default_draws(p, r_now, rng).astype(float)
        out[:, t, :] = quoted[None, :] * h - lgd * defaulted
        r_now = _intensity_step(p, r_now, rng)
    return out


def _moments(p):
    """Per-period moments of the 5-year protection book."""
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    ret = period_return_draws(p, 20000, T, 4141)
    mu = richness(p) * h
    cov = np.zeros((mu.size, mu.size))
    for t in range(T):
        cov += np.cov(ret[:, t, :], rowvar=False) / T
    S = cov + (p.mtm_vol ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Simulate the CIR intensities, the copula defaults and the protection-seller returns."""
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    K = len(p.quoted_5y)
    wb = np.full(K, 1.0 / K)
    quoted = np.asarray(p.quoted_5y, dtype=float) / 100.0
    lgd = float(p.lgd)
    r_now = np.broadcast_to(np.asarray(p.intensity_now, dtype=float), (n, K)).copy()
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    intensity_sum = np.zeros(K)
    for t in range(T):
        defaulted = _default_draws(p, r_now, rng).astype(float)
        ret = quoted[None, :] * h - lgd * defaulted
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t] = ret @ w + noise
        rb[t] = ret @ wb + noise
        intensity_sum += r_now.mean(axis=0)
        r_now = _intensity_step(p, r_now, rng)
    rich = richness(p)
    fair = fair_5y(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "quoted_5y_weighted": float(w @ quoted),
            "fair_5y_weighted": float(w @ fair),
            "richness_weighted": float(w @ rich),
            "average_intensity_weighted": float(w @ (intensity_sum / T)),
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
        "index": 27,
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
