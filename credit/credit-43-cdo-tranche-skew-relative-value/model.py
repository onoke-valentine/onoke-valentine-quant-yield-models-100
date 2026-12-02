"""CDO Tranche-Skew Relative Value

Prices the four standard tranches (0-3, 3-6, 6-9 and 9-15%) of a
five-year collateralised debt obligation on an investment-grade ten-name
universe with a one-factor Student-t copula, computing the loss
distribution of every tranche exactly by enumerating the default subsets of
the pool under a quadrature over the common factor and the chi-square
mixing variable. The market quotes the same pool with the Gaussian copula
at the same asset correlation plus a premium that is large in the equity
tranche and small in the senior one; the base correlation implied by each
quote through the large-pool Vasicek formula is the market's skew, and
inverting the same formula on the model's fair spreads gives the skew the
model believes in. Heavy default clustering makes equity protection
cheaper and senior protection dearer than the Gaussian market thinks, so
a mean-variance book sells protection on the tranches whose quotes exceed
the model's expected loss the most per unit of risk and buys the senior
tranche, whose quote is below its expected loss, as the tail hedge; the
benchmark is an equal-weighted position in the four tranches on identical
default scenarios.

Model 43 of 100 in the ``Credit Derivative Optimization`` family of the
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
from scipy.optimize import brentq, minimize
from scipy.special import gamma as gamma_fn, roots_genlaguerre
from scipy.stats import norm, t as student_t

FAMILY = "credit"
SLUG = "credit-43-cdo-tranche-skew-relative-value"
TITLE = "CDO Tranche-Skew Relative Value"

#: Default model parameters.  ``n_paths`` Monte-Carlo scenarios are simulated
#: over ``T`` periods of ``1 / ppy`` years each; ``seed`` makes a run
#: reproducible.
DEFAULTS: dict = {
    'n_paths': 10000,
    'seed': 7,
    'ppy': 4,
    'T': 20,
    'asset_vols': (0.3, 0.28, 0.26, 0.24, 0.22, 0.2, 0.18, 0.16, 0.14, 0.12),
    'leverage': (0.37, 0.42, 0.48, 0.52, 0.58, 0.63, 0.68, 0.73, 0.78, 0.83),
    'asset_drift': 0.04,
    'horizon': 1.0,
    'exposure': (0.14, 0.13, 0.12, 0.11, 0.1, 0.1, 0.09, 0.08, 0.07, 0.06),
    'attach': (0.0, 0.03, 0.06, 0.09),
    'detach': (0.03, 0.06, 0.09, 0.15),
    'correlation': 0.3,
    'nu': 5.0,
    'lgd': 0.45,
    'risk_premium': (2.0, 1.0, 0.5, 0.25),
    'risk_free': 0.03,
    'risk_aversion': 3.0,
    'max_weight': 0.6,
    'pilot_paths': 4000,
    'pilot_seed': 4242,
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

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()
LP_X, LP_W = np.polynomial.hermite_e.hermegauss(160)                          # finer rule for the kinked large-pool loss
LP_W = LP_W / LP_W.sum()
K_NAMES = 10
SUBSETS = ((np.arange(2 ** K_NAMES)[:, None] >> np.arange(K_NAMES)) & 1).astype(float)   # (1024, K)
GAUSSIAN_NU = 2000.0                                                           # t-copula with this nu is the Gaussian copula


def _hazard(p):
    """Annual default intensity of every obligor (Merton distance to default of the pool)."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def tranche_bounds(p):
    """Attachment and detachment points of every tranche."""
    return np.asarray(p.attach, dtype=float), np.asarray(p.detach, dtype=float)


def tranche_payoffs(p, loss):
    """Loss of every tranche for pool losses ``loss`` (array), shape (..., n_tranches), in pool-notional units."""
    a, d = tranche_bounds(p)
    loss = np.asarray(loss, dtype=float)[..., None]
    return np.clip(loss, a, d) - a


def subset_losses(p):
    """Pool loss of every default subset, shape (2^K,)."""
    ead = np.asarray(p.exposure, dtype=float) * float(p.lgd)
    return SUBSETS @ ead


def t_copula_nodes(nu):
    """Quadrature for the factor (Gauss-Hermite) and the chi-square mixing variable W (generalised Gauss-Laguerre on W/2)."""
    nu = float(nu)
    if nu >= GAUSSIAN_NU:                                                     # Gaussian limit: W / nu = 1
        return GH_X, GH_W, np.array([nu]), np.array([1.0])
    alpha = 0.5 * nu - 1.0
    x, w = roots_genlaguerre(24, alpha)
    return GH_X, GH_W, 2.0 * x, w / gamma_fn(alpha + 1.0)


def conditional_pd(p, t, z, w, nu=None):
    """Default probabilities by time t given factor z and mixing variable w; the result has shape (..., K)."""
    nu = float(p.nu) if nu is None else float(nu)
    rho = float(p.correlation)
    pd = -np.expm1(-_hazard(p) * t)
    scale = np.sqrt(np.asarray(w, dtype=float) / nu)[..., None]
    z = np.asarray(z, dtype=float)[..., None]
    return norm.cdf((student_t.ppf(pd, nu) * scale - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))


def expected_tranche_loss(p, t, nu=None):
    """Expected loss of every tranche at horizon t: exact subset enumeration under the t-copula (``nu`` overrides p.nu)."""
    zx, zw, wx, ww = t_copula_nodes(float(p.nu) if nu is None else nu)
    pay = tranche_payoffs(p, subset_losses(p))                                # (2^K, J)
    total = np.zeros(pay.shape[1])
    for iz, z in enumerate(zx):
        for iw, w in enumerate(wx):
            pd = np.clip(conditional_pd(p, t, z, w, nu), 1e-12, 1.0 - 1e-12)
            logp = SUBSETS @ np.log(pd) + (1.0 - SUBSETS) @ np.log1p(-pd)
            total += zw[iz] * ww[iw] * (np.exp(logp) @ pay)
    return total


def large_pool_loss(p, t, base_rho):
    """Expected tranche losses at horizon t under the Gaussian large-pool Vasicek model; ``base_rho`` is one correlation per tranche."""
    pd_bar = float(np.mean(-np.expm1(-_hazard(p) * t)))
    rho = np.broadcast_to(np.asarray(base_rho, dtype=float), np.asarray(p.attach).shape)
    k = norm.ppf(pd_bar)
    loss = float(p.lgd) * norm.cdf((k - np.sqrt(rho)[None, :] * LP_X[:, None]) / np.sqrt(1.0 - rho)[None, :])
    a, d = tranche_bounds(p)
    return LP_W @ (np.clip(loss, a, d) - a)


def fair_spread(p, expected_loss_fn):
    """Fair running spread of every tranche: discounted expected default leg over discounted expected premium leg, per unit of tranche notional."""
    T, ppy = int(p.T), int(p.ppy)
    dt = 1.0 / ppy
    r = float(p.risk_free)
    a, d = tranche_bounds(p)
    width = d - a
    losses = [expected_loss_fn((i + 1) * dt) for i in range(T)]
    prev = np.zeros(len(a))
    default_leg = np.zeros(len(a))
    premium_leg = np.zeros(len(a))
    for i in range(T):
        df = np.exp(-r * (i + 1) * dt)
        default_leg += df * (losses[i] - prev) / width
        premium_leg += df * dt * (1.0 - prev / width)
        prev = losses[i]
    return default_leg / np.maximum(premium_leg, 1e-12), losses[-1]


_SPREAD_CACHE: dict = {}


def _spread_key(p):
    return (float(p.nu), float(p.correlation), tuple(map(float, np.atleast_1d(p.risk_premium))), tuple(map(float, p.exposure)), tuple(map(float, p.attach)),
            tuple(map(float, p.detach)), int(p.T), int(p.ppy), float(p.risk_free))


def model_spreads(p):
    """Fair spreads and terminal expected losses under the model's t-copula (cached)."""
    key = ("t",) + _spread_key(p)
    if key not in _SPREAD_CACHE:
        _SPREAD_CACHE[key] = fair_spread(p, lambda t: expected_tranche_loss(p, t))
    return _SPREAD_CACHE[key]


def gaussian_spreads(p):
    """Fair spreads of the same pool under the Gaussian copula at the same correlation: the market's pricing model (cached)."""
    key = ("gauss",) + _spread_key(p)
    if key not in _SPREAD_CACHE:
        _SPREAD_CACHE[key] = fair_spread(p, lambda t: expected_tranche_loss(p, t, GAUSSIAN_NU))
    return _SPREAD_CACHE[key]


def market_quotes(p):
    """Market quotes: the Gaussian-copula fair spreads plus a proportional risk premium (cached)."""
    key = ("mkt",) + _spread_key(p)
    if key not in _SPREAD_CACHE:
        fair, terminal = gaussian_spreads(p)
        _SPREAD_CACHE[key] = ((1.0 + np.asarray(p.risk_premium, dtype=float)) * fair, terminal)
    return _SPREAD_CACHE[key]


def implied_base_correlation(p, spreads):
    """Base correlation of every tranche: the flat large-pool correlation that reprices ``spreads`` (clamped to [0.001, 0.99]).

    The mezzanine spreads are hump-shaped in the correlation, so their inversion is not unique;
    the root bracketed on [0.001, 0.99] is returned when one exists and the nearer end otherwise.
    """
    spreads = np.asarray(spreads, dtype=float)
    out = []
    for j in range(spreads.size):
        def gap(rho, j=j):
            fair, _ = fair_spread(p, lambda t: large_pool_loss(p, t, np.full(len(p.attach), rho)))
            return fair[j] - spreads[j]
        lo, hi = 0.001, 0.99
        try:
            out.append(brentq(gap, lo, hi, xtol=1e-6))
        except ValueError:
            out.append(lo if abs(gap(lo)) < abs(gap(hi)) else hi)
    return np.array(out)


def default_times(p, rng, n):
    """Default times of every obligor on n scenarios under the one-factor t-copula."""
    nu, rho = float(p.nu), float(p.correlation)
    z0 = rng.standard_normal((n, 1))
    w = rng.chisquare(nu, size=(n, 1))
    zk = rng.standard_normal((n, K_NAMES))
    x = (np.sqrt(rho) * z0 + np.sqrt(1.0 - rho) * zk) / np.sqrt(w / nu)
    u = np.clip(student_t.cdf(x, nu), 1e-12, 1.0 - 1e-12)
    return -np.log1p(-u) / _hazard(p)[None, :]


def tranche_returns(p, rng, n):
    """Per-period returns of one unit of tranche notional at the market quotes, shape (T, n, J)."""
    T, ppy = int(p.T), int(p.ppy)
    dt = 1.0 / ppy
    tau = default_times(p, rng, n)
    ead = np.asarray(p.exposure, dtype=float) * float(p.lgd)
    a, d = tranche_bounds(p)
    width = d - a
    quotes = market_quotes(p)[0]
    out = np.zeros((T, n, len(a)))
    prev = np.zeros((n, len(a)))
    for i in range(T):
        loss = tranche_payoffs(p, (tau <= (i + 1) * dt).astype(float) @ ead)
        remaining = 1.0 - prev / width
        out[i] = quotes * dt * remaining - (loss - prev) / width
        prev = loss
    return out


_PILOT_CACHE: dict = {}


_WEIGHT_CACHE: dict = {}


def optimal_weights(p):
    """Long/short mean-variance weights across the tranches: max_w  w'mu - (gamma/2) w'Sigma w.

    Solved with SLSQP subject to sum(w) = 1 and -max_weight <= w_j <= max_weight; a positive
    weight sells protection on the tranche, a negative one buys it as a hedge.
    """
    key = (float(p.nu), float(p.correlation), float(p.risk_aversion), float(p.max_weight), tuple(map(float, np.atleast_1d(p.risk_premium))))
    if key in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[key]
    mu, S = _moments(p)
    K = mu.size
    gamma = float(p.risk_aversion)
    cap = float(p.max_weight)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * (w @ S @ w))

    def grad(w):
        return -(mu - gamma * (S @ w))

    res = minimize(
        neg_utility,
        np.array([cap] + [(1.0 - cap) / (K - 1)] * (K - 1)),
        jac=grad,
        method="SLSQP",
        bounds=[(-cap, cap)] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(K)}],
        options={"maxiter": 400, "ftol": 1e-12},
    )
    w = res.x if res.success else np.full(K, 1.0 / K)
    w = np.nan_to_num(w, nan=0.0)
    w = w / w.sum() if abs(w.sum()) > 1e-9 else np.full(K, 1.0 / K)
    _WEIGHT_CACHE[key] = w
    return w


def _moments(p):
    """Per-period tranche moments estimated by the model's own t-copula simulation at the market quotes."""
    key = (int(p.pilot_paths), int(p.pilot_seed), float(p.nu), float(p.correlation), tuple(map(float, np.atleast_1d(p.risk_premium))))
    if key in _PILOT_CACHE:
        return _PILOT_CACHE[key]
    rng = np.random.default_rng(int(p.pilot_seed))
    ret = tranche_returns(p, rng, int(p.pilot_paths))
    mu = ret.mean(axis=(0, 1))
    flat = ret.reshape(-1, ret.shape[-1])
    S = np.atleast_2d(np.cov(flat.T))
    S += np.diag(np.diag(S)) * 1e-6 + 1e-10
    _PILOT_CACHE[key] = (mu, S)
    return mu, S


def simulate(p, rng):
    """Long/short protection book across the tranches versus the equal-weighted protection-selling book."""
    w = optimal_weights(p)
    J = w.size
    n = int(p.n_paths)
    wb = np.full(J, 1.0 / J)
    ret = tranche_returns(p, rng, n)
    fair, _ = model_spreads(p)
    gauss, _ = gaussian_spreads(p)
    quotes, _ = market_quotes(p)
    implied_model = implied_base_correlation(p, fair)
    implied_market = implied_base_correlation(p, quotes)
    return Outcome(
        r=ret @ w,
        rb=ret @ wb,
        w=w,
        extra={
            "model_equity_spread": float(fair[0]),
            "gaussian_equity_spread": float(gauss[0]),
            "market_equity_spread": float(quotes[0]),
            "model_senior_spread": float(fair[-1]),
            "gaussian_senior_spread": float(gauss[-1]),
            "market_senior_spread": float(quotes[-1]),
            "model_implied_base_corr_equity": float(implied_model[0]),
            "market_implied_base_corr_equity": float(implied_market[0]),
            "model_implied_base_corr_senior": float(implied_model[-1]),
            "market_implied_base_corr_senior": float(implied_market[-1]),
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
        "index": 43,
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
