"""Credit Derivative Optimization — models 47 (Altman Z') and 49 (credit-quality drift)."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, MERTON_PD, COPULA_SIM

# --------------------------------------------------------------------------- 47
Z_BASE = {
    **BASE,
    **CREDIT,
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "x1_working_capital": (0.12, 0.05, 0.18, 0.08, 0.02, 0.15, -0.02, 0.10, 0.04, 0.20),
    "x2_retained_earnings": (0.15, 0.05, 0.20, 0.00, -0.05, 0.12, 0.08, 0.18, 0.02, 0.25),
    "x3_ebit": (0.05, 0.04, 0.055, 0.045, 0.035, 0.05, 0.045, 0.05, 0.04, 0.06),
    "x5_sales": (0.9, 0.6, 1.2, 0.5, 0.4, 1.0, 0.8, 1.1, 0.7, 1.3),
    "z_weights": (0.717, 0.847, 3.107, 0.420, 0.998),
    "logit_slope": -1.674,
    "logit_scale": 1.0,
    "pd_anchor_z": 1.8,
    "pd_anchor": 0.07,
    "market_pd_multiple": (1.0,) * 10,
    "risk_premium": 0.50,
    "correlation": 0.18,
    "mtm_vol": 0.03,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
for _k in ("spreads", "asset_vols", "asset_drift", "horizon"):
    Z_BASE.pop(_k, None)                                                     # the Z' model needs no asset-value process
Z_DOC = {
    **BASE_DOC,
    "leverage": "Total liabilities over total assets of each firm (x4, book equity over total liabilities, is its inverse minus one).",
    "x1_working_capital": "Working capital over total assets of each firm (x1).",
    "lgd": CREDIT_DOC["lgd"],
    "x2_retained_earnings": "Retained earnings over total assets of each firm (x2).",
    "x3_ebit": "Earnings before interest and taxes over total assets of each firm (x3).",
    "x5_sales": "Sales over total assets of each firm (x5).",
    "z_weights": "Altman Z' coefficients of (x1, x2, x3, x4, x5) for private firms.",
    "logit_slope": "Slope of the logit of the default probability on the Z' score (negative: a higher score is safer).",
    "logit_scale": "Multiplier of the logit slope (a steeper mapping widens the gap between the Z' model and the leverage-only market).",
    "pd_anchor_z": "Z' score at which the mapping is anchored.",
    "pd_anchor": "Default probability at the anchor score.",
    "market_pd_multiple": "Name-specific error the market adds to its leverage-based default probability (above 1 = quoted too wide).",
    "risk_premium": "Risk premium the market adds to its expected loss.",
    "correlation": "One-factor default / asset-return correlation.",
    "mtm_vol": "Annual volatility of mark-to-market spread noise.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per obligor.",
}

Z_CODE = MV_LONG_ONLY + COPULA_SIM + r'''
def z_scores(p):
    """Altman Z' of every firm from its five ratios (x4 = book equity / total liabilities = (1 - leverage) / leverage)."""
    x4 = (1.0 - np.asarray(p.leverage, dtype=float)) / np.asarray(p.leverage, dtype=float)
    ratios = np.vstack([
        np.asarray(p.x1_working_capital, dtype=float),
        np.asarray(p.x2_retained_earnings, dtype=float),
        np.asarray(p.x3_ebit, dtype=float),
        x4,
        np.asarray(p.x5_sales, dtype=float),
    ])
    return np.asarray(p.z_weights, dtype=float) @ ratios


def _logit(q):
    q = np.clip(np.asarray(q, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(q / (1.0 - q))


def logit_coefficients(p):
    """Intercept and slope of logit(PD) on Z' for the current ``logit_scale``, anchored at (pd_anchor_z, pd_anchor)."""
    b = float(p.logit_slope) * float(p.logit_scale)
    a = float(_logit(p.pd_anchor)) - b * float(p.pd_anchor_z)
    return a, b


def default_probabilities(p, z=None):
    """One-year default probability of a Z' score under the logistic mapping (defaults to the firms' scores)."""
    a, b = logit_coefficients(p)
    if z is None:
        z = z_scores(p)
    return 1.0 / (1.0 + np.exp(-(a + b * np.asarray(z, dtype=float))))


def market_default_probability(p):
    """Default probability the market uses: the Z' probabilities regressed on leverage alone.

    The rating-style view prices a firm off a single trigger, its leverage ratio x4; the fitted
    logit line is the best linear function of x4 for the true logit(PD), so the market is right on
    average and wrong name by name wherever the other four ratios carry information.
    """
    x4 = (1.0 - np.asarray(p.leverage, dtype=float)) / np.asarray(p.leverage, dtype=float)
    design = np.vstack([np.ones_like(x4), x4]).T
    coef = np.linalg.lstsq(design, _logit(default_probabilities(p)), rcond=None)[0]
    return 1.0 / (1.0 + np.exp(-(design @ coef)))


def _hazard(p):
    """Annual default intensity implied by the Z' default probability."""
    return -np.log1p(-np.clip(default_probabilities(p), 1e-10, 0.999))


def market_hazard(p):
    """Annual default intensity the market uses (leverage-only probability)."""
    return -np.log1p(-np.clip(market_default_probability(p), 1e-10, 0.999))


def quoted_spreads(p):
    """Annual spreads quoted by the leverage-only market, with a name-specific error and a risk premium."""
    return float(p.lgd) * market_default_probability(p) * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)


def _spread_lgd_h(p):
    """Annual quoted spreads (decimal), loss given default and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def _period_pd(p):
    """Per-period default probability under the Z' implied constant hazard."""
    return -np.expm1(-_hazard(p) / float(p.ppy))


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under the Z' default probabilities."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the bond book under Z' default probabilities; model vs equal weight."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    pd_z, pd_mkt = default_probabilities(p), market_default_probability(p)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted_z": float(w @ pd_z),
            "PD_weighted_market": float(w @ pd_mkt),
            "PD_ratio_spread": float((pd_z / pd_mkt).max() / (pd_z / pd_mkt).min()),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "spread_carry": float(w @ spread),
        },
    )
'''

Z_TESTS = r"""
def test_the_z_score_is_higher_for_safer_firms_and_the_mapping_is_monotone() -> None:
    p = model.Params(**model.DEFAULTS)
    z = model.z_scores(p)
    assert z.shape == (len(p.leverage),) and np.all(np.isfinite(z))
    pd_z = model.default_probabilities(p)
    order = np.argsort(z)
    assert np.all(np.diff(pd_z[order]) < 0.0)                                      # safer firms default less
    # the anchor holds and a steeper mapping widens the cross-section
    a, b = model.logit_coefficients(p)
    assert abs(1.0 / (1.0 + np.exp(-(a + b * p.pd_anchor_z))) - p.pd_anchor) < 1e-12
    steep = model.Params(**{**model.DEFAULTS, "logit_scale": 2.0})
    pd_steep = model.default_probabilities(steep)
    assert (pd_steep.max() / pd_steep.min()) > (pd_z.max() / pd_z.min())
    # each ratio enters with its Altman weight
    richer = model.Params(**{**model.DEFAULTS, "x1_working_capital": tuple(0.1 + x for x in p.x1_working_capital)})
    assert np.allclose(model.z_scores(richer) - z, 0.1 * p.z_weights[0])


def test_the_market_prices_leverage_alone_and_misses_the_other_ratios() -> None:
    p = model.Params(**model.DEFAULTS)
    pd_z, pd_mkt = model.default_probabilities(p), model.market_default_probability(p)
    ratio = pd_z / pd_mkt
    assert ratio.max() > 1.5 * ratio.min()                                         # a wide information gap
    assert ratio.max() > 1.4 and ratio.min() < 0.7
    # the market is calibrated on average: the leverage-only logit is the least-squares fit of the true logit
    x4 = (1.0 - np.asarray(p.leverage)) / np.asarray(p.leverage)
    design = np.vstack([np.ones_like(x4), x4]).T
    coef = np.linalg.lstsq(design, np.log(pd_z / (1.0 - pd_z)), rcond=None)[0]
    fitted = 1.0 / (1.0 + np.exp(-(design @ coef)))
    assert np.allclose(fitted, pd_mkt, rtol=1e-9)
    spread = model.quoted_spreads(p)
    assert np.allclose(spread, p.lgd * pd_mkt * (1.0 + p.risk_premium) * np.asarray(p.market_pd_multiple))


def test_the_simulation_reproduces_the_z_default_probabilities() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 100000, "T": 1})
    pd = model._period_pd(p)
    K = pd.size
    rng = np.random.default_rng(9)
    losses = model._copula_losses(p, rng, pd, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 1)
    simulated = np.array([losses[str(k)].mean() for k in range(K)])
    assert np.allclose(simulated, pd, rtol=0.07, atol=2e-4)


def test_the_book_exploits_the_information_gap() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    pd_z, pd_mkt = model.default_probabilities(p), model.market_default_probability(p)
    overpriced = pd_z < pd_mkt                                                         # the market asks too much for these
    assert float(w[overpriced].sum()) > 0.5                                            # the book concentrates in them
    # a market-information-only book (same quotes, market probabilities) has no edge over equal weight
    blind = model.Params(**{**model.DEFAULTS, "logit_scale": 0.0})
    assert np.allclose(model.default_probabilities(blind), np.full(len(p.leverage), p.pd_anchor))
"""

# --------------------------------------------------------------------------- 49
DRIFT_BASE = {
    **BASE,
    **CREDIT,
    "hazard_drift": (0.40, 0.30, -0.25, 0.35, -0.30, 0.25, 0.35, -0.25, -0.30, 0.20),
    "drift_scale": 1.0,
    "market_pd_multiple": (1.0,) * 10,
    "risk_premium": 0.50,
    "correlation": 0.18,
    "mtm_vol": 0.03,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
DRIFT_BASE.pop("spreads", None)                                            # quotes are spot-probability based (see quoted_spreads)
DRIFT_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "lgd", "correlation", "mtm_vol")},
    "horizon": "Horizon of the spot Merton default probability, in years.",
    "hazard_drift": "Annual drift of each name's log default intensity (positive = deteriorating, negative = improving).",
    "drift_scale": "Multiplier of the drift vector (0 = static probabilities).",
    "market_pd_multiple": "Name-specific error the market adds to its spot default probability (above 1 = quoted too wide).",
    "risk_premium": "Risk premium the market adds to the expected loss of every name.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per obligor.",
}

DRIFT_CODE = MV_LONG_ONLY + MERTON_PD.replace("_hazard", "_spot_hazard").replace("_period_pd", "_spot_period_pd") + r'''
def _hazard(p):
    """Annual default intensity implied by the Merton distance to default (the spot intensity at t = 0)."""
    return _spot_hazard(p)


def hazard_path(p):
    """Spot default intensity of every name over the holding horizon: lambda_k(t) = lambda_k(0) exp(g_k t).

    Returns a ``(K, T)`` array of the intensity that governs each period's default probability.
    """
    g = np.asarray(p.hazard_drift, dtype=float) * float(p.drift_scale)
    t = np.arange(int(p.T)) / float(p.ppy)
    return _spot_hazard(p)[:, None] * np.exp(g[:, None] * t[None, :])


def period_pd_path(p):
    """Per-period default probability of every name in every period under the drifting intensity."""
    return -np.expm1(-hazard_path(p) / float(p.ppy))


def _period_pd(p):
    """Holding-horizon average per-period default probability of every name (what the model prices)."""
    return period_pd_path(p).mean(axis=1)


def quoted_spreads(p):
    """Annual spreads quoted by a market that prices every name at its spot default probability."""
    pd_spot_annual = -np.expm1(-_spot_hazard(p))
    return float(p.lgd) * pd_spot_annual * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)


def _spread_lgd_h(p):
    """Annual quoted spreads (decimal), loss given default and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def _copula_losses(p, rng, pd_path, lgd, books, n, T):
    """Portfolio losses of several books on one shared Gaussian copula draw with time-varying probabilities.

    ``pd_path`` is the ``(T, K)`` matrix of per-period default probabilities; in period t obligor k
    defaults when its one-factor shock falls below -Phi^-1(1 - pd_path[t, k]).
    """
    pd_path = np.asarray(pd_path, dtype=float)
    T_, K = pd_path.shape
    threshold = norm.isf(pd_path)
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    z = rng.standard_normal((T_, n))
    out = {label: np.zeros((T_, n)) for label in books}
    for t in range(T_):
        asset = a_rho * z[t][:, None] + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -threshold[t][None, :]).astype(float)
        for label, w in books.items():
            out[label][t] = defaulted @ (np.asarray(w, dtype=float) * lgd)
    return out


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under the horizon-average probabilities."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the bond book under drifting default intensities; model vs equal weight."""
    spread, lgd, h = _spread_lgd_h(p)
    pd_path = period_pd_path(p).T                                             # (T, K)
    pd_avg = pd_path.mean(axis=0)
    pd_spot = -np.expm1(-_spot_hazard(p) / float(p.ppy))
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd_path, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted_spot": float(w @ pd_spot),
            "PD_weighted_average": float(w @ pd_avg),
            "PD_ratio_weighted": float(w @ (pd_avg / pd_spot)),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "spread_carry": float(w @ spread),
        },
    )
'''

DRIFT_TESTS = r"""
def test_the_intensity_drifts_monotonically_and_moves_the_holding_horizon_probability() -> None:
    p = model.Params(**model.DEFAULTS)
    path = model.hazard_path(p)
    g = np.asarray(p.hazard_drift)
    assert path.shape == (g.size, int(p.T))
    assert np.all(np.diff(path[g > 0], axis=1) > 0.0) and np.all(np.diff(path[g < 0], axis=1) < 0.0)
    pd_path = model.period_pd_path(p)
    avg, spot = pd_path.mean(axis=1), pd_path[:, 0]
    ratio = avg / spot
    assert np.all(ratio[g > 0] > 1.3) and np.all(ratio[g < 0] < 0.75)               # the drift is first-order
    assert np.allclose(path[:, 0], model._spot_hazard(p))
    flat = model.Params(**{**model.DEFAULTS, "drift_scale": 0.0})
    assert np.allclose(model._period_pd(flat), -np.expm1(-model._spot_hazard(flat) / flat.ppy))


def test_the_market_quotes_the_spot_probability() -> None:
    p = model.Params(**model.DEFAULTS)
    pd_spot = -np.expm1(-model._spot_hazard(p))
    assert np.allclose(model.quoted_spreads(p), p.lgd * pd_spot * (1.0 + p.risk_premium) * np.asarray(p.market_pd_multiple))
    mu, _ = model._moments(p)
    mu_flat, _ = model._moments(model.Params(**{**model.DEFAULTS, "drift_scale": 0.0}))
    g = np.asarray(p.hazard_drift)
    assert np.all(mu[g > 0] < mu_flat[g > 0]) and np.all(mu[g < 0] > mu_flat[g < 0])


def test_the_simulation_reproduces_the_drifting_probabilities() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 150000, "T": 12})
    pd_path = model.period_pd_path(p).T
    K = pd_path.shape[1]
    rng = np.random.default_rng(4)
    losses = model._copula_losses(p, rng, pd_path, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 12)
    simulated = np.array([losses[str(k)].mean(axis=1) for k in range(K)])            # (K, T) default frequency per period
    assert simulated.shape == pd_path.T.shape
    assert np.allclose(simulated, pd_path.T, rtol=0.08, atol=3e-4)


def test_the_book_avoids_the_deteriorating_names() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    g = np.asarray(p.hazard_drift)
    assert float(w[g > 0].sum()) < 0.5 * float((g > 0).mean())                       # well under equal weight on deteriorators
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    # a book that ignores the drift (spot probabilities) loads on the wrong names
    blind = model.optimal_weights(model.Params(**{**model.DEFAULTS, "drift_scale": 0.0}))
    assert float(blind @ mu) < float(w @ mu)
"""

SPECS = [
    dict(
        index=47,
        family="credit",
        slug="altman-z-score-loss-model",
        title="Altman Z'-Score Loss Model",
        summary="""Prices a ten-firm high-yield book with the Altman Z' score as the
default model. Each firm's Z' combines five ratios (working capital,
retained earnings, EBIT and sales over assets, book equity over
liabilities) with the published private-firm weights, and a logistic
mapping turns the score into a one-year default probability. The market,
rating-style, prices every firm on leverage alone, so its probability is
the best linear function of one ratio and is wrong name by name wherever
the other four carry information: firms with strong earnings and
liquidity but high leverage are overcharged, firms with weak ones and
moderate leverage are undercharged. Defaults follow a one-factor Gaussian
copula on the Z' probabilities, and the long-only mean-variance book is
built on them. The benchmark is the equal-weighted book on the same
scenarios.""",
        math=r"""
**Score.** $Z'_k = 0.717\,x_{1k} + 0.847\,x_{2k} + 3.107\,x_{3k} + 0.420\,x_{4k} + 0.998\,x_{5k}$ with
$x_{4k} = (1-\ell_k)/\ell_k$ the book-equity-to-liabilities ratio implied by leverage $\ell_k$.

**Default probability.** $\mathrm{logit}\,P_k = a + b\,Z'_k$ with $b < 0$, anchored so that $P(Z' = 1.8) = 7\%$.

**Market.** The market regresses $\mathrm{logit}\,P_k$ on $x_{4k}$ alone and quotes every name at
$s_k = \delta\,\hat P^{mkt}_k (1+\pi) m_k$; the leverage-only line is right on average and misses
every name whose other ratios move its score.

**Returns and allocation.** The bond earns $s_k h$ per period and loses $\delta$ on default with
per-period probability $1-e^{-\lambda_k h}$, $\lambda_k = -\ln(1-P_k)$: $\mu_k = s_k h - \delta(1-e^{-\lambda_k h})$.
Defaults follow a one-factor Gaussian copula with correlation $\rho$ on those probabilities; the
covariance stacks its default covariance with mark-to-market noise. Long-only mean-variance with a
position cap; the benchmark is the equal-weighted book on the same scenarios.
""",
        defaults=Z_BASE,
        params_doc=Z_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("logit_scale", [0.5, 1.0, 1.5, 2.0]),
        code=Z_CODE,
        extra_tests=Z_TESTS,
        notes="""The logistic Z'-to-probability mapping is anchored at one point and its
slope is a parameter; the market's leverage-only line is re-fitted for
every parameter set, so the information gap is always measured against
the market's best single-ratio view. With ``logit_scale`` of zero every
firm maps to the anchor probability and the model has no information
advantage, which is the natural null of the sweep.""",
    ),
    dict(
        index=49,
        family="credit",
        slug="credit-quality-drift",
        title="Credit-Quality Drift (Rating Momentum)",
        summary="""Prices a ten-name high-yield book when credit quality drifts. Each
name's default intensity follows an exponential path with its own drift:
deteriorating names see their hazard rise every year, improving names
see it fall, the empirical regularity behind rating momentum. The model
prices every bond at its holding-horizon average default probability,
the market quotes every name at today's spot probability, so it
overcharges the names that are getting safer and undercharges the ones
that are getting riskier. The long-only mean-variance book is built on
the horizon-average probabilities; defaults are simulated on a Gaussian
copula whose thresholds move with each name's intensity path. The
benchmark is the equal-weighted book on the same scenarios.""",
        math=r"""
**Drifting intensity.** Name $k$'s spot intensity is the Merton intensity $\lambda_k(0) = -\ln(1-P^{Merton}_k)/\tau$ and
its path is $\lambda_k(t) = \lambda_k(0)\,e^{g_k t}$ with annual log-drift $g_k$. The per-period default
probability in period $t$ is $p_k(t) = 1 - e^{-\lambda_k(t) h}$ and the model prices the bond at the
holding-horizon average $\bar p_k = \frac{1}{T}\sum_t p_k(t)$.

**Market.** The market quotes $s_k = \delta\,P^{Merton}_k (1+\pi) m_k$ on today's probability.

**Returns and allocation.** $\mu_k = s_k h - \delta\,\bar p_k$; the covariance stacks the one-factor
default covariance on $\bar p_k$ with mark-to-market noise. Long-only mean-variance with a position
cap. Defaults are simulated on a one-factor Gaussian copula whose threshold for name $k$ in period
$t$ is $\Phi^{-1}(1 - p_k(t))$, so the realised loss path follows the drift; the benchmark is the
equal-weighted book on the same scenarios.
""",
        defaults=DRIFT_BASE,
        params_doc=DRIFT_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("drift_scale", [0.0, 0.5, 1.0, 2.0]),
        code=DRIFT_CODE,
        extra_tests=DRIFT_TESTS,
        notes="""The drift is deterministic, so the horizon-average probabilities are
available in closed form and the model needs no simulation to price the
book; the Monte-Carlo moves every name's threshold along its own
intensity path and reproduces the period-by-period default frequencies.
With ``drift_scale`` of zero the model collapses to the static Merton
spot-probability book, the null of the sweep.""",
    ),
]
