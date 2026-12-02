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


#: Capped-simplex projection (shared by the portfolio optimisers).  Projects any
#: point onto {w : sum w = 1, 0 <= w <= cap}; exact up to the bisection tolerance.
PORT_PROJECT = r'''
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
'''

#: Single-vector capped long-only mean-variance optimiser (FISTA).  Requires
#: ``_moments(p) -> (mu, Sigma)`` in per-period units and ``_project_capped_simplex``.
PORT_MV = r'''
def optimal_weights(p):
    """Capped long-only mean-variance weights (accelerated projected gradient).

    Solves max_w w'mu - (gamma/2) w'Sigma w  s.t.  sum w = 1, 0 <= w <= max_weight.
    With step 1/L, L = gamma * lambda_max(Sigma), the projected-gradient iteration is
    FISTA (Nesterov-accelerated) and converges at rate O(1/i^2); the final iterate is
    projected so the returned book is feasible to machine precision.
    """
    mu, S = _moments(p)
    gamma = float(p.risk_aversion)
    cap = float(p.max_weight)
    K = mu.size
    w = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, y = 1.0, w.copy()
    for _ in range(600):
        grad = -(mu - gamma * (S @ y))
        w_new = _project_capped_simplex((y - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-12:
            w = w_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        y = w_new + ((t_prev - 1.0) / t_new) * (w_new - w)
        w, t_prev = w_new, t_new
    return _project_capped_simplex(w[None, :], cap)[0]
'''

#: Row-wise capped long-only mean-variance optimiser for many scenario-rows at once.
#: ``_mv_rows(mu, S, gamma, cap)`` with mu of shape (n, K) returns weights (n, K).
PORT_MV_ROWS = r'''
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
'''


#: Dynamic one-factor simulation with a latent, persistent deviation x_t in the annual
#: expected return of each asset and an observable noisy signal s_t = x_t + noise.
#: Requires ``_asset_inputs``, ``_covariance``, ``_project_capped_simplex`` and a spec-
#: specific ``_weights(p, t, hist, signal, w_prev, gamma)`` returning the (K,) book for
#: every scenario row as an (n, K) array; ``hist`` is the (t, n, K) realised return history,
#: ``signal`` the (n, K) current signal, ``w_prev`` the (n, K) previous book.
PORT_DYNAMIC_SIM = r'''
def _simulate_dynamic(p, rng, weights_fn, signal_fn=None, drift_fn=None):
    """Shared dynamic simulation: latent drift, observable signal, per-period re-optimisation.

    The annual expected return of asset k in scenario n at period t is mus_k + x_{t,n,k},
    where x follows the AR(1)  x_t = phi x_{t-1} + sqrt(1 - phi^2) * drift_sd * eps_t.
    The model observes signal_{t} = x_t + (drift_sd / signal_snr) * eta_t (or the output
    of ``signal_fn``) and chooses the book *before* the period's shock is realised.  The
    equal-weighted benchmark is evaluated on the same shocks and the same realised drift.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    S = _covariance(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(getattr(p, "drift_persistence", 0.0))
    drift_sd = float(getattr(p, "drift_sd", 0.0))
    L = np.linalg.cholesky(S * h)
    shocks = rng.standard_normal((T, n, K)) @ L.T
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    wb = np.full(K, 1.0 / K)
    x = np.zeros((n, K))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    w_prev = np.full((n, K), 1.0 / K)
    realised_drift = np.zeros((T, n, K))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        if drift_fn is not None:
            x = drift_fn(p, t, x, rng)
        if signal_fn is not None:
            signal = signal_fn(p, t, hist[:t], x, rng)
        else:
            signal = x + (drift_sd / float(getattr(p, "signal_snr", 1.0))) * eta[t] if drift_sd > 0 else x
        realised_drift[t] = (mu + x) * h
        W = weights_fn(p, t, hist[:t], signal, w_prev)
        W = _project_capped_simplex(np.asarray(W, dtype=float), float(p.max_weight))
        r[t] = (shocks[t] * W).sum(axis=1) + (realised_drift[t] * W).sum(axis=1)
        rb[t] = shocks[t] @ wb + realised_drift[t] @ wb
        hist[t] = shocks[t] + realised_drift[t]
        w_prev = W
    return r, rb, W


def _dynamic_outcome(p, r, rb, w, extra):
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    mu, *_ = _asset_inputs(p)
    wb = np.full(mu.size, 1.0 / mu.size)
    extra = dict(extra)
    extra.setdefault("active_share", float(np.abs(w - wb).sum()))
    extra["sharpe_uplift"] = float(stats["sharpe"] - bench["sharpe"])
    return Outcome(r=r, rb=rb, w=w, extra=extra)
'''


#: A finite scenario history drawn from the true process (what the scenario-based models see).
PORT_HISTORY = r'''
def _history(p, rng):
    """A finite history of monthly returns drawn from the true data-generating process."""
    K = np.asarray(p.vols, dtype=float).size
    h = 1.0 / float(p.ppy)
    L = np.linalg.cholesky(_covariance(p) * h)
    mu = np.asarray(p.mus, dtype=float) * h
    return mu + rng.standard_normal((int(p.n_scenarios), K)) @ L.T
'''

#: Standard static simulate(): model book vs equal-weight on identical shocks.  The spec must
#: define ``optimal_weights(p)`` and ``_diagnostics(p, w) -> dict of scalars``.
PORT_STATIC_SIM = r'''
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
'''

#: Common documentation fragments for the portfolio universe.
PORT_CORE_DOC = {k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "max_weight")}


#: One-factor simulation with a GARCH(1,1) factor variance q_t that is known at the start of
#: period t (q_t = (1 - a - b) + a f_{t-1}^2 / h + b q_{t-1}, stationary with E[q] = 1).
#: ``weights_fn(p, t, q, w_prev) -> (n, K)``; benchmark is equal weight on identical shocks.
PORT_GARCH_SIM = r'''
def _simulate_garch(p, rng, weights_fn):
    """Dynamic simulation with a GARCH(1,1) factor variance known at the start of each period.

    Asset returns are r_{t,k} = h mu_k + beta_k F_t + eps_{t,k} with F_t = sigma_F sqrt(q_t h) z_t,
    and the factor variance multiplier follows q_{t+1} = (1 - a - b) + a z_t^2 + b q_t.  The model
    observes q_t (a deterministic filter of past factor shocks) before choosing the book.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    sigma_f = float(p.factor_vol)
    bf = betas                                  # asset k loads beta_k on the factor return F_t
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    q = np.ones(n)
    W_prev = np.full((n, K), 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    q_path = np.zeros((T, n))
    W_path = np.zeros((T, n, K))
    for t in range(T):
        W = _project_capped_simplex(np.asarray(weights_fn(p, t, q, W_prev), dtype=float), float(p.max_weight))
        W_path[t] = W
        q_path[t] = q
        z = rng.standard_normal(n)
        F = sigma_f * np.sqrt(q * h) * z
        eps = rng.standard_normal((n, K)) * idio_h
        R = (mu * h)[None, :] + bf[None, :] * F[:, None] + eps
        r[t] = (R * W).sum(axis=1)
        rb[t] = R @ wb
        q = (1.0 - a - b) + a * z ** 2 + b * q
        W_prev = W
    return r, rb, W_path, q_path
'''


#: Dynamic simulation combining the latent-drift signal (see PORT_DYNAMIC_SIM) with a GARCH(1,1)
#: factor variance q_t (see PORT_GARCH_SIM).  ``weights_fn(p, t, hist, signal, q, w_prev)``.
PORT_DYNAMIC_GARCH_SIM = r'''
def _simulate_dynamic_garch(p, rng, weights_fn):
    """Latent drift + observable signal + GARCH factor variance, re-optimised every period."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    sigma_f = float(p.factor_vol)
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    z = rng.standard_normal((T, n))
    e_idio = rng.standard_normal((T, n, K))
    x = np.zeros((n, K))
    q = np.ones(n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    w_prev = np.full((n, K), 1.0 / K)
    W_path = np.zeros((T, n, K))
    q_path = np.zeros((T, n))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = _project_capped_simplex(np.asarray(weights_fn(p, t, hist[:t], signal, q, w_prev), dtype=float), float(p.max_weight))
        W_path[t] = W
        q_path[t] = q
        F = sigma_f * np.sqrt(q * h) * z[t]
        R = (mu + x) * h + betas[None, :] * F[:, None] + e_idio[t] * idio_h
        r[t] = (R * W).sum(axis=1)
        rb[t] = R @ wb
        hist[t] = R
        q = (1.0 - a - b) + a * z[t] ** 2 + b * q
        w_prev = W
    return r, rb, W_path, q_path
'''


#: Wealth-feedback simulation: the book may depend on the strategy's own wealth path (floors,
#: drawdowns, stop-losses) and pays proportional transaction costs on turnover.
#: ``weights_fn(p, t, hist, signal, wealth, peak, w_prev) -> (n, K)``.
PORT_WEALTH_SIM = r'''
def _simulate_wealth(p, rng, weights_fn):
    """Latent-drift signal with strategy-wealth feedback and proportional transaction costs.

    wealth_{t} = wealth_{t-1} (1 + r_t - cost_bps * sum_k |w_{t,k} - w_{t-1,k}| / 2); the
    benchmark pays no costs and is equal-weighted on the same shocks and drift.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    cost = float(p.cost_bps) / 1e4
    S = _covariance(p)
    L = np.linalg.cholesky(S * h)
    shocks = rng.standard_normal((T, n, K)) @ L.T
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    wb = np.full(K, 1.0 / K)
    x = np.zeros((n, K))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    turnover = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    W_path = np.zeros((T, n, K))
    wealth_path = np.zeros((T, n))
    w_prev = np.full((n, K), 1.0 / K)
    wealth = np.ones(n)
    peak = np.ones(n)
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = _project_capped_simplex(np.asarray(weights_fn(p, t, hist[:t], signal, wealth, peak, w_prev), dtype=float), float(p.max_weight))
        W_path[t] = W
        turnover[t] = 0.5 * np.abs(W - w_prev).sum(axis=1)
        R = (mu + x) * h + shocks[t]
        gross = (R * W).sum(axis=1)
        r[t] = gross - cost * turnover[t]
        rb[t] = R @ wb
        hist[t] = R
        wealth = wealth * (1.0 + r[t])
        peak = np.maximum(peak, wealth)
        wealth_path[t] = wealth
        w_prev = W
    return r, rb, W_path, wealth_path, peak, turnover
'''


#: Outcome wrapper for dynamic portfolio simulations (scalars only in ``extra``).
PORT_WEALTH_SIM_CASH = r'''
def _simulate_wealth_cash(p, rng, weights_fn):
    """Latent-drift signal with strategy-wealth feedback, proportional costs and an explicit cash leg.

    Unlike `_simulate_wealth`, the book returned by `weights_fn` is NOT re-projected onto the capped
    simplex: each rule returns risky weights that already respect the cap and a cash balance
    1 - exposure, so sum(W) == 1 still holds and cash earns nothing.

    wealth_{t} = wealth_{t-1} (1 + r_t - cost_bps * sum_k |w_{t,k} - w_{t-1,k}| / 2); the
    benchmark pays no costs and is equal-weighted on the same shocks and drift.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    cost = float(p.cost_bps) / 1e4
    S = _covariance(p)
    L = np.linalg.cholesky(S * h)
    shocks = rng.standard_normal((T, n, K)) @ L.T
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    wb = np.full(K, 1.0 / K)
    x = np.zeros((n, K))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    turnover = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    W_path = np.zeros((T, n, K))
    wealth_path = np.zeros((T, n))
    peak_path = np.zeros((T, n))
    w_prev = np.full((n, K), 1.0 / K)
    wealth = np.ones(n)
    peak = np.ones(n)
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = np.asarray(weights_fn(p, t, hist[:t], signal, wealth, peak, w_prev), dtype=float)
        W_path[t] = W
        turnover[t] = 0.5 * np.abs(W - w_prev).sum(axis=1)
        R = (mu + x) * h + shocks[t]
        gross = (R * W).sum(axis=1)
        r[t] = gross - cost * turnover[t]
        rb[t] = R @ wb
        hist[t] = R
        wealth = wealth * (1.0 + r[t])
        peak = np.maximum(peak, wealth)
        wealth_path[t] = wealth
        peak_path[t] = peak
        w_prev = W
    return r, rb, W_path, wealth_path, peak_path, turnover
'''


#: Outcome wrapper for dynamic portfolio simulations (scalars only in ``extra``).

PORT_OUTCOME = r'''
def _dynamic_outcome(p, r, rb, w, extra):
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    mu, *_ = _asset_inputs(p)
    wb = np.full(mu.size, 1.0 / mu.size)
    extra = dict(extra)
    extra.setdefault("active_share", float(np.abs(w - wb).sum()))
    extra["sharpe_uplift"] = float(stats["sharpe"] - bench["sharpe"])
    return Outcome(r=r, rb=rb, w=w, extra=extra)
'''


#: Vectorised capped mean-variance with a row-specific one-factor covariance
#: Sigma_n = q_n sigma_F^2 beta beta' + D (q_n the GARCH variance multiplier of scenario n).
PORT_MV_ROWS_GARCH = r'''
def _mv_rows_garch(mu, betas, idio, q, sigma_f, gamma, cap, iters=80):
    """Vectorised capped long-only mean-variance with scenario-specific covariance
    Sigma_n = q_n sigma_F^2 beta beta' + D; the row product is O(K) per scenario."""
    n, K = mu.shape
    W = np.full((n, K), 1.0 / K)
    L = gamma * (float(np.max(q)) * sigma_f ** 2 * float(betas @ betas) + float(np.max(idio ** 2)))
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        SW = (q * sigma_f ** 2)[:, None] * (Y @ betas)[:, None] * betas[None, :] + (idio ** 2)[None, :] * Y
        G = -(mu - gamma * SW)
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W
'''
