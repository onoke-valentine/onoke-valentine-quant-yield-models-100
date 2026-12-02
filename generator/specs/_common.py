"""Shared calibration of the obligor / asset universe used by all 100 models.

Keeping one universe across the collection is what makes the benchmark tables in
``CATALOG.md`` comparable: every credit model sees the same ten obligors, every
portfolio model the same eight asset classes.  Each model then differs in the
*mathematics* it applies to that universe, not in the data it is fed.

Credit universe: ten obligors ordered from riskiest to safest.  Leverage is
calibrated so that the one-year Merton default probability of obligor *k* is a
deliberately heterogeneous fraction of its spread-implied probability
(``spread / LGD``) -- some names are *cheap* (low expected loss for the spread
paid) and some are *rich*.  A model that can tell them apart earns a
risk-adjusted yield above the equal-weighted benchmark; that is the whole point
of the exercise.

Portfolio universe: eight asset classes with a one-factor correlation structure
(equities, credit, commodities ... down to cash-like instruments), again with
heterogeneous Sharpe ratios so that optimisation has something to find.
"""
from __future__ import annotations

BASE = dict(n_paths=10000, seed=7, ppy=12, T=60)

BASE_DOC = {
    "n_paths": "Number of Monte-Carlo scenarios.",
    "seed": "Random seed of the base case (results are reproducible).",
    "ppy": "Periods per year used for annualisation.",
    "T": "Number of simulated periods (horizon = `T / ppy` years).",
}

# --------------------------------------------------------------------------
# credit universe
# --------------------------------------------------------------------------

SPREADS = (11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)
VOLS = (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10)
LEVERAGE = (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)

CREDIT = dict(
    spreads=SPREADS,
    asset_vols=VOLS,
    leverage=LEVERAGE,
    asset_drift=0.04,
    horizon=1.0,
    lgd=0.45,
    correlation=0.18,
    mtm_vol=0.03,
    risk_aversion=4.0,
    max_weight=0.35,
)

CREDIT_DOC = {
    "spreads": "Annual credit spread of each obligor, in percent (11.0 = 11%).",
    "asset_vols": "Asset-value volatility of each obligor.",
    "leverage": "Debt face value over asset value of each obligor.",
    "asset_drift": "Drift of the asset-value process.",
    "horizon": "Calibration horizon of the structural model, in years.",
    "lgd": "Loss given default.",
    "correlation": "One-factor default / asset-return correlation.",
    "mtm_vol": "Annual volatility of mark-to-market spread noise.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per obligor.",
}

# --------------------------------------------------------------------------
# portfolio universe
# --------------------------------------------------------------------------

# Eight asset classes: equities (DM, EM), high yield, IG credit, commodities,
# REITs, government bonds, cash-like.
ASSET_NAMES = (
    "DM equity",
    "EM equity",
    "High yield",
    "IG credit",
    "Commodities",
    "REITs",
    "Gov bonds",
    "Cash-like",
)
ASSET_MUS = (0.115, 0.075, 0.095, 0.055, 0.070, 0.048, 0.038, 0.028)
ASSET_VOLS = (0.240, 0.260, 0.170, 0.150, 0.120, 0.090, 0.060, 0.045)
ASSET_BETAS = (1.25, 1.05, 0.95, 0.80, 0.70, 0.50, 0.30, 0.10)
FACTOR_VOL = 0.15

PORTFOLIO = dict(
    mus=ASSET_MUS,
    vols=ASSET_VOLS,
    betas=ASSET_BETAS,
    factor_vol=FACTOR_VOL,
    risk_aversion=4.0,
    max_weight=0.40,
)

PORTFOLIO_DOC = {
    "mus": "Annual expected return of each asset class.",
    "vols": "Annual volatility of each asset class.",
    "betas": "Loading of each asset class on the common market factor.",
    "factor_vol": "Annual volatility of the common market factor.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per asset.",
}

CARRY_DOC = """\
**How the risk-adjusted yield is computed.**  Let $r_{t,n}$ be the return of
the model strategy in period $t$ of scenario $n$ and $\\bar r_{t,n}$ the return
of the equal-weighted benchmark on the *same* scenario.  With $h = 1/\\text{ppy}$
and $T$ periods, the annualised yield of a scenario is
$y_n = \\left(\\prod_{t=1}^{T}(1+r_{t,n})\\right)^{\\text{ppy}/T} - 1$ and the
reported statistics are
$\\bar y = \\mathbb{E}[y_n]$, $\\sigma = \\mathbb{E}[\\sqrt{\\text{ppy}}\\,\\mathrm{sd}(r_{\\cdot,n})]$,
$\\mathrm{Sharpe} = \\bar y/\\sigma$, $\\mathrm{CVaR}_{95} = \\mathbb{E}[y_n \\mid y_n \\le q_{05}(y)]$
and $\\mathrm{MaxDD} = \\mathbb{E}[\\min_t (P_t/\\max_{s\\le t} P_s - 1)]$ with $P_t$ the
compounded path.  The headline risk-adjusted yield is the Sharpe ratio, and the
*uplift* is $\\mathrm{Sharpe}_{\\text{model}} - \\mathrm{Sharpe}_{\\text{benchmark}}$.
"""

# --------------------------------------------------------------------------
# reusable code fragments (a spec may prepend them to its own ``code`` block;
# the generated model.py stays self-contained because the fragment is copied in)
# --------------------------------------------------------------------------

#: Long-only mean-variance optimiser.  Requires the spec to define
#: ``_moments(p) -> (mu, Sigma)`` with per-period moments.
MV_LONG_ONLY = r'''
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
'''

#: One-factor Gaussian-copula default simulation shared by the structural and
#: copula credit models.  Requires ``_period_pd(p) -> pd_period`` and
#: ``_spread_lgd_h(p) -> (spread, lgd, h)``.
COPULA_SIM = r'''
def _copula_losses(p, rng, pd_period, lgd, books, n, T):
    """Portfolio losses of several books on one shared copula draw.

    Obligor k defaults in a period when its standardised asset shock
    a_k = sqrt(rho) Z + sqrt(1-rho) eps_k falls below -Phi^-1(1 - pd_k).
    ``books`` maps a label to a weight vector; every book is evaluated on the
    same scenarios so that the model/benchmark comparison is fair.
    """
    K = pd_period.size
    threshold = norm.isf(pd_period)
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    z = rng.standard_normal((T, n))
    out = {label: np.zeros((T, n)) for label in books}
    for t in range(T):
        asset = a_rho * z[t][:, None] + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -threshold[None, :]).astype(float)
        for label, w in books.items():
            out[label][t] = defaulted @ (np.asarray(w, dtype=float) * lgd)
    return out
'''

#: Merton structural default machinery: per-period default probabilities implied
#: by the distance to default (needs ``norm`` from scipy.stats in the imports).
MERTON_PD = r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def _hazard(p):
    """Annual default intensity implied by the Merton distance to default."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    pd_annual = np.clip(norm.cdf(-dd), 1e-10, 0.999)
    return -np.log1p(-pd_annual) / tau


def _period_pd(p):
    """Per-period default probability under the implied constant hazard."""
    return -np.expm1(-_hazard(p) / float(p.ppy))
'''

#: Per-period moments implied by ``_period_pd`` (used with MV_LONG_ONLY).
PD_MOMENTS = r'''
def _moments(p):
    """Per-period mean vector and one-factor covariance of the default-risky book."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S
'''

#: Standard one-factor Gaussian-copula credit simulation (model vs benchmark).
CREDIT_SIM = r'''
def simulate(p, rng):
    """Monte-Carlo of the default-risky bond book under a Gaussian copula."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted": float(w @ pd),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "UL_annual": float(losses["model"].std() * np.sqrt(p.ppy)),
            "spread_carry": float(w @ spread),
        },
    )
'''

#: One-factor portfolio simulation shared by the optimisation models.  Asset
#: returns are simulated asset by asset so that the model book and the
#: equal-weighted benchmark share exactly the same shocks.
PORT_SIM = r'''
def simulate(p, rng):
    """Simulate the optimised book and the benchmark on identical asset shocks."""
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
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_return": float(w @ mu),
            "portfolio_vol": float(np.sqrt(w @ _covariance(p) @ w)),
            "active_share": float(np.abs(w - wb).sum()),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

#: Asset inputs and the one-factor covariance of the portfolio universe.
PORT_CORE = r'''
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
'''


# --------------------------------------------------------------------------
# shared machinery for the portfolio-optimisation models (51-100)
# --------------------------------------------------------------------------

#: Generic bounded SLSQP solver: minimise ``fun`` over weights with sum(w) = 1.
QP_SLSQP = r'''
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
'''

#: (S, K) sample of one-period asset returns drawn from the one-factor model.
SCENARIOS = r'''
def _scenario_returns(p, rng, S):
    """(S, K) one-period asset returns sampled from the one-factor model."""
    mu, vols, betas, idio = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    z = rng.standard_normal((S, 1))
    R = mu[None, :] * h + betas[None, :] * (float(p.factor_vol) * np.sqrt(h)) * z
    R = R + idio[None, :] * np.sqrt(h) * rng.standard_normal((S, mu.size))
    return R
'''

#: (S, T, K) simulated asset paths and a generic model-vs-benchmark Outcome.
PORT_SIM2 = r'''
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
'''

#: One synthetic (H, K) monthly history used to calibrate signals and filters.
HISTORY = r'''
def _history_returns(p, rng, H):
    """One (H, K) synthetic monthly history drawn from the same one-factor model."""
    mu, vols, betas, idio = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    common = float(p.factor_vol) * np.sqrt(h) * rng.standard_normal(H)
    R = mu[None, :] * h + betas[None, :] * common[:, None]
    for k in range(mu.size):
        R[:, k] += idio[k] * np.sqrt(h) * rng.standard_normal(H)
    return R
'''
