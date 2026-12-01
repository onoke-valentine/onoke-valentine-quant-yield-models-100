"""Wrong-Way-Risk CVA Portfolio

Charges CVA under *wrong-way risk*: the exposure of each contract is driven
by the same factor that drives the counterparty's default probability, so
exposure is largest exactly when the counterparty is most likely to fail.
The model quantifies how much WWR adds to the CVA charge relative to the
independent-exposure case and re-optimises the book accordingly.

Model 18 of 100 in the ``Credit Derivative Optimization`` family of the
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
SLUG = "credit-18-wrong-way-risk-cva"
TITLE = "Wrong-Way-Risk CVA Portfolio"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 12,
    'T': 60,
    'horizon': 1.0,
    'counterparty_spreads': (3.2, 1.45, 6.8, 2.1, 9.4, 0.95, 4.6, 1.8),
    'exposure_vols': (0.18, 0.11, 0.25, 0.15, 0.32, 0.07, 0.21, 0.13),
    'contract_yields': (1.85, 1.05, 3.4, 1.4, 4.1, 0.7, 2.3, 1.2),
    'cva_lgd': 0.6,
    'correlation': 0.2,
    'mtm_vol': 0.01,
    'risk_aversion': 10.0,
    'max_weight': 0.3,
    'wwr_beta': 0.65,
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

def _spread_lgd_h(p):
    """Counterparty spreads (decimal), loss given default and the period length."""
    return np.asarray(p.counterparty_spreads, dtype=float) / 100.0, float(p.cva_lgd), 1.0 / float(p.ppy)


def _hazard(p):
    """Risk-neutral default intensity implied by each counterparty's CDS spread."""
    spread, lgd, _ = _spread_lgd_h(p)
    tau = float(p.horizon)
    inner = np.clip((np.exp(-spread * tau) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    return -np.log(inner) / tau


def _period_pd(p):
    """Probability that a counterparty defaults within one period."""
    hazard = _hazard(p)
    return -np.expm1(-hazard / float(p.ppy))


def expected_exposure(p, t):
    """Expected exposure of every contract at time t, EE_k(t) = min(sigma_k sqrt(t), 1)."""
    sigma = np.asarray(p.exposure_vols, dtype=float)
    t = np.asarray(t, dtype=float)
    # (K,) or (T, K); a netting set's exposure is bounded by its notional
    return np.minimum(np.sqrt(t)[..., None] * sigma, 1.0)


def cva(p, exposure_fn=None):
    """Unilateral CVA per unit of notional of every counterparty, shape (K,)."""
    spread, lgd, h = _spread_lgd_h(p)
    K = spread.size
    grid = np.arange(1, int(p.T) + 1) * h
    hazard = _hazard(p)
    survival = np.exp(-hazard[None, :] * grid[:, None])
    prev = np.concatenate([np.ones((1, K)), survival[:-1]], axis=0)
    increment = prev - survival                     # default probability of each period
    exposure = expected_exposure(p, grid) if exposure_fn is None else exposure_fn(p, grid)
    return lgd * np.sum(increment * exposure, axis=0)


def survival_fraction(p):
    """Expected fraction of the horizon over which a counterparty is alive,

    E[min(tau_k, T)] / T = (1 - exp(-lambda_k T)) / (lambda_k T).
    """
    hazard = _hazard(p)
    horizon = float(p.T) / float(p.ppy)
    return -np.expm1(-hazard * horizon) / (hazard * horizon)


def net_yield(p):
    """CVA-adjusted annual yield of every contract, y_k E[min(tau_k, T)]/T - CVA_k / T."""
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0
    return fee * survival_fraction(p) - cva(p) / (float(p.T) / float(p.ppy))


def _loss_scale(p, exposure_fn=None):
    """Per-period standard deviation of the default loss of every contract."""
    spread, lgd, h = _spread_lgd_h(p)
    hazard = _hazard(p)
    horizon = float(p.T) * h
    p_bar = -np.expm1(-hazard * horizon) / int(p.T)          # average default probability per period
    exposure = expected_exposure(p, horizon) if exposure_fn is None else exposure_fn(p, horizon)
    return lgd * exposure * np.sqrt(p_bar)


def _moments(p):
    """Moments of the per-period return of the defaultable book.

    A contract pays its fee while the counterparty is alive and loses
    delta * EE(tau) at default, so its expected annual yield is
    y_k E[min(tau_k, T)]/T - CVA_k / T.  The loss standard deviation uses the
    end-of-horizon exposure and the average default probability per period,
    combined through the one-factor Gaussian copula with correlation rho.
    """
    s = _loss_scale(p)
    h = 1.0 / float(p.ppy)
    mu = net_yield(p) * h
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def default_times(p, rng, n):
    """Default times (in periods) of every counterparty, shape (n, K).

    The one-factor Gaussian copula x_k = sqrt(rho) y + sqrt(1 - rho) e_k gives
    the uniform u_k = Phi(x_k) and the default time tau_k = -log(1 - u_k) / lambda_k,
    so that P(tau_k <= t) = 1 - exp(-lambda_k t) for every counterparty.
    """
    hazard = _hazard(p)
    K = hazard.size
    rho = float(p.correlation)
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    uniform = np.clip(norm.cdf(shock), 1e-12, 1.0 - 1e-12)
    return -np.log1p(-uniform) / (hazard[None, :] / float(p.ppy))


def simulate(p, rng):
    """Simulate the default times, the fees earned while alive and the losses at default.

    The CVA charge of :func:`_moments` is the expectation of the losses that
    are realised here, so each loss is deducted exactly once, when it occurs.
    """
    spread, lgd, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0 * h
    tau = default_times(p, rng, n)                                   # (n, K), in periods
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(1, T + 1):
        exposure = expected_exposure(p, t * h)
        alive = tau > (t - 1)                                        # alive at the start of the period
        defaulted = alive & (tau <= t)                                # defaults within the period
        income = alive @ (w * fee)
        income_b = alive @ (wb * fee)
        loss = defaulted @ (w * lgd * exposure)
        loss_b = defaulted @ (wb * lgd * exposure)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t - 1] = income - loss + noise
        rb[t - 1] = income_b - loss_b + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "CVA_weighted": float(w @ cva(p)),
            "fee_weighted": float(w @ (np.asarray(p.contract_yields, dtype=float) / 100.0)),
            "net_yield_weighted": float(w @ net_yield(p)),
        },
    )

def wwr_cva(p, n=200000, seed=4242):
    """CVA under wrong-way risk, integrated over the common factor by simulation.

    One standard normal Z per scenario drives both the exposure,
    EE(t) * exp(beta Z - beta^2 / 2) capped at the notional, and the default
    trigger through a one-factor Gaussian copula,

        tau_k <= t   <=>   beta Z + sqrt(1 - beta^2) eps_k >= Phi^{-1}(1 - PD_k(t)).

    The marginal default distribution is preserved, so the whole difference to
    the independent CVA comes from exposure and default time being comonotone
    in Z: defaults concentrate on the scenarios in which the exposure is high.
    """
    rng = np.random.default_rng(seed)
    spread, lgd, h = _spread_lgd_h(p)
    K = spread.size
    T = int(p.T)
    hazard = _hazard(p)
    beta = float(p.wwr_beta)
    grid = np.arange(1, T + 1) * h
    exposure = expected_exposure(p, grid)                                 # (T, K)
    trigger = norm.isf(-np.expm1(-hazard[None, :] * grid[:, None]))       # (T, K)
    z = rng.standard_normal((n, 1))
    scaling = np.exp(beta * z - 0.5 * beta ** 2)
    survival_prev = np.ones((n, K))
    total = np.zeros(K)
    for j in range(T):
        survival = norm.cdf((trigger[j][None, :] - beta * z) / np.sqrt(1.0 - beta ** 2))
        ee = np.minimum(exposure[j][None, :] * scaling, 1.0)
        total += lgd * np.sum((survival_prev - survival) * ee, axis=0)
        survival_prev = survival
    return total / n


def independent_cva(p):
    """CVA with exposure independent of the default time (the wrong-way-free case)."""
    return cva(p)


def wwr_multiplier(p):
    """Wrong-way CVA divided by the independent CVA of every counterparty."""
    return wwr_cva(p) / np.maximum(cva(p), 1e-12)


def _moments(p):
    """Moments of the per-period return of the book under wrong-way risk."""
    spread, lgd, h = _spread_lgd_h(p)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0
    horizon = float(p.T) * h
    mu = (fee * survival_fraction(p) - wwr_cva(p) / horizon) * h
    rho = float(p.correlation)
    s = _loss_scale(p) * wwr_multiplier(p)                # exposure at default is inflated
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def wwr_default_times(p, rng, n):
    """Default times (in periods) and exposure scaling under the wrong-way copula.

    x_k = beta Z + sqrt(1 - beta^2) (sqrt(rho) y + sqrt(1 - rho) e_k) shares the
    factor Z with the exposure scaling exp(beta Z - beta^2 / 2); marginally
    x_k is standard normal, so every counterparty keeps its own default distribution.
    """
    hazard = _hazard(p)
    K = hazard.size
    beta = float(p.wwr_beta)
    rho = float(p.correlation)
    rest = np.sqrt(1.0 - beta ** 2)
    z = rng.standard_normal((n, 1))
    idio = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    uniform = np.clip(norm.cdf(beta * z + rest * idio), 1e-12, 1.0 - 1e-12)
    tau = -np.log1p(-uniform) / (hazard[None, :] / float(p.ppy))     # periods
    scaling = np.exp(beta * z - 0.5 * beta ** 2)
    return tau, scaling


def simulate(p, rng):
    """Simulate the common factor, the default times it triggers and the exposure at default.

    The exposure at default is E_k(tau_k) = min(EE_k(tau_k) e^{beta Z - beta^2/2}, 1) and
    the fee accrues while the counterparty is alive, so the expected simulated loss
    equals the wrong-way CVA charge of :func:`_moments`.
    """
    spread, lgd, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0 * h
    tau, scaling = wwr_default_times(p, rng, n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(1, T + 1):
        exposure = np.minimum(expected_exposure(p, t * h)[None, :] * scaling, 1.0)
        alive = tau > (t - 1)
        defaulted = alive & (tau <= t)
        income = alive @ (w * fee)
        income_b = alive @ (wb * fee)
        loss = np.sum(defaulted * exposure * (w * lgd)[None, :], axis=1)
        loss_b = np.sum(defaulted * exposure * (wb * lgd)[None, :], axis=1)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t - 1] = income - loss + noise
        rb[t - 1] = income_b - loss_b + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "CVA_wwr_weighted": float(w @ wwr_cva(p)),
            "CVA_independent_weighted": float(w @ independent_cva(p)),
            "wwr_addon_weighted": float(w @ (wwr_cva(p) - independent_cva(p))),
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
        "index": 18,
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
