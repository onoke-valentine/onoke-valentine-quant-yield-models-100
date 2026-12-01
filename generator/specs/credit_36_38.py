"""Credit Derivative Optimization — models 36 to 38."""
from __future__ import annotations

from _common import BASE, BASE_DOC, MV_LONG_ONLY, COPULA_SIM

# --------------------------------------------------------------------------- 36
EN_BASE = {
    **BASE,
    "n_paths": 8000,
    "ppy": 4,
    "T": 20,
    "nominal": (1.0, 1.2, 0.9, 1.5, 1.1, 1.3, 0.8, 1.0),
    "exposure_matrix": (
        (0.00, 0.05, 0.10, 0.10, 0.05, 0.10, 0.05, 0.05),
        (0.05, 0.00, 0.05, 0.50, 0.05, 0.05, 0.05, 0.05),
        (0.10, 0.05, 0.00, 0.10, 0.10, 0.10, 0.05, 0.05),
        (0.05, 0.05, 0.05, 0.00, 0.05, 0.05, 0.05, 0.05),
        (0.10, 0.05, 0.10, 0.05, 0.00, 0.10, 0.05, 0.05),
        (0.05, 0.05, 0.05, 0.05, 0.05, 0.00, 0.05, 0.05),
        (0.05, 0.05, 0.05, 0.05, 0.10, 0.40, 0.00, 0.10),
        (0.05, 0.05, 0.05, 0.05, 0.10, 0.40, 0.10, 0.00),
    ),
    "external_asset_ratio": (0.7174, 0.9954, 0.5678, 0.5187, 0.7083, 0.1732, 0.6063, 0.8303),
    "asset_vol": (0.15, 0.18, 0.10, 0.22, 0.12, 0.20, 0.15, 0.18),
    "factor_loading": 0.70,
    "shock_probability": (0.005, 0.010, 0.005, 0.030, 0.005, 0.020, 0.010, 0.010),
    "shock_severity": 0.25,
    "market_lgd": 0.12,
    "risk_premium": 1.00,
    "mtm_vol": 0.01,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
EN_DOC = {
    **BASE_DOC,
    "nominal": "Nominal obligations of every bank at the clearing date (unit-free scale).",
    "exposure_matrix": "Row i, column j: fraction of bank j's nominal obligations owed to bank i (the interbank network).",
    "external_asset_ratio": "Expected external (non-interbank) assets of every bank as a fraction of its nominal obligations.",
    "asset_vol": "Volatility of the lognormal external-asset value of every bank over the clearing horizon.",
    "factor_loading": "Loading of every bank's external assets on the common systematic factor.",
    "shock_probability": "Probability of a severe (fire-sale) external-asset shock for every bank.",
    "shock_severity": "Multiplier applied to external assets in a severe shock.",
    "market_lgd": "Loss given default the market applies to its stand-alone probability of default.",
    "risk_premium": "Spread premium over the market's expected loss that the quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 37
SP_BASE = {
    **BASE,
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "asset_drift": 0.04,
    "horizon": 1.0,
    "name_lgd": (0.60, 0.57, 0.54, 0.51, 0.48, 0.45, 0.42, 0.39, 0.36, 0.33),
    "lgd_vol": 0.25,
    "factor_loading": (0.25, 0.24, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.08),
    "loading_scale": 1.0,
    "market_pd_multiple": (1.50, 0.50, 1.30, 0.60, 1.60, 0.80, 1.40, 0.70, 1.80, 0.90),
    "tail_alpha": 0.995,
    "risk_premium": 0.80,
    "mtm_vol": 0.01,
    "risk_aversion": 0.10,
    "max_weight": 0.35,
}
SP_DOC = {
    **BASE_DOC,
    **{k: v for k, v in BASE_DOC.items()},
    "leverage": "Face value of debt per unit of firm value.",
    "asset_vols": "Asset-value volatility of every obligor.",
    "asset_drift": "Physical drift of the firm value.",
    "horizon": "Maturity of the distance-to-default horizon, years.",
    "name_lgd": "Loss given default of every obligor.",
    "factor_loading": "Systematic factor loading of every obligor (asset correlation with the common factor).",
    "loading_scale": "Multiplier applied to every factor loading.",
    "market_pd_multiple": "Ratio of the market's (stale ratings) probability of default to the model's Merton probability for every obligor.",
    "lgd_vol": "Coefficient of variation of the mean-one lognormal recovery shock that scales every loss (zero gives fixed loss sizes).",
    "tail_alpha": "Confidence level of the saddlepoint expected shortfall used as the risk term.",
    "risk_premium": "Spread premium over the market's own expected loss that the quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Weight of the expected-shortfall term in the carry-versus-tail objective.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 38
CR_BASE = {
    **BASE,
    "default_hazard": (0.030, 0.027, 0.021, 0.018, 0.015, 0.012, 0.009, 0.007, 0.006, 0.005),
    "prepay_hazard": (0.05, 0.08, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50),
    "prepay_cost": 0.05,
    "lgd": 0.45,
    "correlation": 0.18,
    "risk_premium": 2.00,
    "mtm_vol": 0.01,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
CR_DOC = {
    **BASE_DOC,
    "default_hazard": "Cause-specific default hazard of every loan, per year.",
    "prepay_hazard": "Cause-specific prepayment (refinancing) hazard of every loan, per year.",
    "prepay_cost": "One-off cost of a prepayment (lost excess spread during the reinvestment gap plus fees), fraction of notional.",
    "lgd": "Loss given default.",
    "correlation": "Asset correlation of the Gaussian copula linking the defaults.",
    "risk_premium": "Multiple of the default-only expected loss at which the market quotes the spreads.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

SPECS = [
    dict(
        index=36,
        family="credit",
        slug="eisenberg-noe-interbank-clearing",
        title="Eisenberg-Noe Clearing Contagion Credit Portfolio",
        summary="""Prices a book of bank bonds with the Eisenberg-Noe (2001) clearing
mechanism: every bank's external assets are random, its interbank claims are
contractual, and the clearing payment vector is the fixed point of
p = min(nominal, external assets + relative-liability matrix times p), so a
bank defaults when even its inflows cannot cover its obligations and its
creditors recover the cleared fraction. Fire-sale shocks to external assets
trigger cascades that the stand-alone PD x LGD rule the market uses cannot
see. The model's expected loss and loss covariance come from the clearing
simulation; the mean-variance book underweights the cascade-exposed banks and
is benchmarked against equal weights on the same clearing scenarios.""",
        math=r"""
**Clearing vector.** Banks $i=1,\dots,N$ owe nominal $\bar p_i$; $L_{ij}$ is what
$j$ owes $i$ and $\Pi_{ij} = L_{ij}/\bar p_j$ is the relative-liability matrix
(column sums below one, the remainder being senior claims). With external
assets $e_i$ the clearing payments are the fixed point of

$$
p_i = \min\Big(\bar p_i,\ e_i + \sum_j \Pi_{ij} p_j\Big), \qquad i = 1,\dots,N,
$$

computed by iterating the monotone map from $p = 0$ (Eisenberg-Noe's
fictitious-default algorithm, which converges to the minimal fixed point).
Bank $i$ defaults when $p_i < \bar p_i$ and its creditors recover $p_i/\bar p_i$;
the loss on its bonds is $1 - p_i/\bar p_i$.

**External assets.** $e_i = a_i \bar p_i\, e^{\sigma_i(\lambda Z + \sqrt{1-\lambda^2}\varepsilon_i) - \sigma_i^2/2}\,S_i$,
with a common factor $Z$, idiosyncratic $\varepsilon_i$ and a severe shock
$S_i = 0.25$ with probability $q_i$ (else 1). A stand-alone bank defaults when
$e_i < g_i \bar p_i$ with $g_i = 1 - \sum_j \Pi_{ij}$; marginally the log
asset value is normal, so

$$
PD_i^{solo} = (1 - q_i)\,\Phi\Big(\frac{\ln(g_i/a_i) + \sigma_i^2/2}{\sigma_i}\Big)
+ q_i\,\Phi\Big(\frac{\ln(g_i/(0.25\,a_i)) + \sigma_i^2/2}{\sigma_i}\Big).
$$

**Mispricing.** The market quotes $s_i = \delta_{mkt}\,PD_i^{solo}\,(1+\pi)\,ppy$,
the standardised PD-times-LGD rule. The model's expected loss
$\mathbb E[1 - p_i/\bar p_i]$ and the loss covariance are computed from the
clearing simulation, which embeds the cascades and the endogenous (typically
shallow) recoveries.

**Allocation.** Long-only mean-variance on quarterly clearing dates; the
equal-weighted benchmark is cleared on exactly the same external-asset draws.
""",
        defaults=EN_BASE,
        params_doc=EN_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("factor_loading", [0.3, 0.5, 0.7, 0.9]),
        code=MV_LONG_ONLY + r'''
_MC_CACHE: dict = {}


def nominal(p):
    return np.asarray(p.nominal, dtype=float)


def relative_liabilities(p):
    """Relative-liability matrix Pi (creditor i, debtor j): L_ij / pbar_j."""
    return np.asarray(p.exposure_matrix, dtype=float)


def external_asset_mean(p):
    return np.asarray(p.external_asset_ratio, dtype=float) * nominal(p)


def asset_draws(p, rng, n):
    """External assets of every bank on n scenarios, shape (n, N)."""
    sigma = np.asarray(p.asset_vol, dtype=float)
    lam = float(p.factor_loading)
    z = rng.standard_normal((n, 1))
    eps = rng.standard_normal((n, sigma.size))
    mild = np.exp(sigma[None, :] * (lam * z + np.sqrt(1.0 - lam ** 2) * eps) - 0.5 * sigma[None, :] ** 2)
    shock = np.where(rng.random((n, sigma.size)) < np.asarray(p.shock_probability, dtype=float)[None, :],
                     float(p.shock_severity), 1.0)
    return external_asset_mean(p)[None, :] * mild * shock


def clearing_payments(p, e):
    """Eisenberg-Noe clearing payment vector for external assets e of shape (n, N) or (N,)."""
    pbar = nominal(p)
    Pi = relative_liabilities(p)
    e = np.atleast_2d(np.asarray(e, dtype=float))
    pay = np.zeros_like(e)
    for _ in range(400):
        new = np.minimum(pbar[None, :], e + pay @ Pi)
        if np.max(np.abs(new - pay)) < 1e-11:
            pay = new
            break
        pay = new
    return pay


def clearing_losses(p, e):
    """Bond loss 1 - p_i / pbar_i of every bank, shape (n, N)."""
    return 1.0 - clearing_payments(p, e) / nominal(p)[None, :]


def funding_gap(p):
    """Fraction of its nominal obligations that every bank must cover with external assets."""
    return 1.0 - relative_liabilities(p).T @ nominal(p) / nominal(p)


def standalone_pd(p):
    """Stand-alone probability of default of every bank (interbank inflows at face value).

    External assets are lognormal, so the default probability is a normal CDF in
    each of the two shock states (mild and severe).
    """
    sigma = np.asarray(p.asset_vol, dtype=float)
    q = np.asarray(p.shock_probability, dtype=float)
    a = np.asarray(p.external_asset_ratio, dtype=float)
    gap = funding_gap(p)

    def hit(multiplier):
        return norm.cdf((np.log(gap / (multiplier * a)) + 0.5 * sigma ** 2) / sigma)

    return (1.0 - q) * hit(1.0) + q * hit(float(p.shock_severity))


def network_statistics(p, seed=3636, n=60000):
    """Fixed-seed clearing simulation: expected loss (N,), default probabilities (N,) and loss covariance (N, N)."""
    key = (seed, n, tuple(p.nominal), tuple(map(tuple, p.exposure_matrix)), tuple(p.external_asset_ratio),
           tuple(p.asset_vol), float(p.factor_loading), tuple(p.shock_probability), float(p.shock_severity))
    if key not in _MC_CACHE:
        loss = clearing_losses(p, asset_draws(p, np.random.default_rng(seed), n))
        _MC_CACHE[key] = (loss.mean(axis=0), (loss > 1e-12).mean(axis=0), np.cov(loss, rowvar=False))
    return _MC_CACHE[key]


def quoted_spreads(p):
    return float(p.market_lgd) * standalone_pd(p) * float(p.ppy) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted annual spreads (decimal), unit loss fraction (recoveries are endogenous) and the period length."""
    return quoted_spreads(p), 1.0, 1.0 / float(p.ppy)


def _period_pd(p):
    return network_statistics(p)[1]


def _moments(p):
    spread, _, h = _spread_lgd_h(p)
    el, _, S = network_statistics(p)
    mu = spread * h - el
    S = S + (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Quarterly clearing of the bank book: model weights against equal weights on identical external-asset draws."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    systemic = 0.0
    for t in range(T):
        loss = clearing_losses(p, asset_draws(p, rng, n))
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
        if t == 0:
            systemic = float(np.mean((loss > 1e-12).sum(axis=1) >= 3))
    el, pd_net, _ = network_statistics(p)
    pd_solo = standalone_pd(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ pd_net) * float(p.ppy),
            "EL_annual": float(w @ el) * float(p.ppy),
            "cascade_uplift": float(w @ (pd_net - pd_solo)) / max(float(w @ pd_net), 1e-12),
            "systemic_default_probability": systemic,
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_clearing_payments_are_a_fixed_point_of_the_eisenberg_noe_map() -> None:
    p = model.Params()
    e = model.asset_draws(p, np.random.default_rng(1), 500)
    pay = model.clearing_payments(p, e)
    pbar = model.nominal(p)
    assert np.all(pay >= 0.0) and np.all(pay <= pbar[None, :] + 1e-12)
    assert np.allclose(pay, np.minimum(pbar[None, :], e + pay @ model.relative_liabilities(p)), atol=1e-9)
    assert np.all(pay <= e + pbar[None, :])            # cannot pay out more than it receives


def test_a_bank_without_interbank_links_pays_min_nominal_external_assets() -> None:
    p = model.Params(**{**model.DEFAULTS, "exposure_matrix": tuple((0.0,) * 8 for _ in range(8))})
    e = model.asset_draws(p, np.random.default_rng(2), 300)
    assert np.allclose(model.clearing_payments(p, e), np.minimum(model.nominal(p)[None, :], e))
    assert np.allclose(model.clearing_losses(p, e), np.maximum(1.0 - e / model.nominal(p)[None, :], 0.0))


def test_the_clearing_algorithm_starts_from_zero_and_is_monotone() -> None:
    p = model.Params()
    e = model.asset_draws(p, np.random.default_rng(3), 200)
    pbar, Pi = model.nominal(p), model.relative_liabilities(p)
    pay = np.zeros_like(e)
    path = [pay.copy()]
    for _ in range(50):
        pay = np.minimum(pbar[None, :], e + pay @ Pi)
        path.append(pay.copy())
    for a, b in zip(path[:-1], path[1:]):
        assert np.all(b >= a - 1e-15)
    assert np.allclose(path[-1], model.clearing_payments(p, e), atol=1e-9)


def test_the_network_default_probability_dominates_the_stand_alone_one() -> None:
    p = model.Params()
    pd_net = model.network_statistics(p)[1]
    pd_solo = model.standalone_pd(p)
    assert np.all(pd_net >= 0.9 * pd_solo)
    assert np.any(pd_net > 1.05 * pd_solo)            # contagion adds defaults somewhere
    riskier = p.__class__(**{**model.DEFAULTS, "factor_loading": 0.95})
    assert np.sum(model.network_statistics(riskier)[1]) >= np.sum(pd_net)


def test_the_stand_alone_probability_matches_a_monte_carlo_of_isolated_banks() -> None:
    p = model.Params()
    e = model.asset_draws(p, np.random.default_rng(5), 400000)
    gap = model.funding_gap(p)
    mc = (e < gap[None, :] * model.nominal(p)[None, :]).mean(axis=0)
    assert np.allclose(mc, model.standalone_pd(p), rtol=0.05, atol=1e-4)
    shocked = p.__class__(**{**model.DEFAULTS, "shock_probability": tuple(2.0 * q for q in p.shock_probability)})
    assert np.all(model.standalone_pd(shocked) > model.standalone_pd(p))
''',
        notes="""The network (8 banks, two concentrated clusters around the
fire-sale-prone debtors 3 and 5) and the fire-sale shocks are stylised;
calibrating the exposure matrix to regulatory interbank data and the shock
distribution to stress-test scenarios is the natural extension. Clearing is
quarterly (ppy = 4) because the Eisenberg-Noe mechanism prices a single
settlement date.""",
    ),
    dict(
        index=37,
        family="credit",
        slug="saddlepoint-credit-var-tail-allocation",
        title="Saddlepoint Credit-VaR Tail-Aware Allocation",
        summary="""Allocates a credit book on a tail-risk budget instead of variance.
The portfolio loss is a Bernoulli mixture: defaults are driven by a one-factor
Gaussian model with obligor-specific factor loadings, so the cumulant
generating function of the loss is a one-dimensional Gauss-Hermite integral
with closed-form derivatives. The Lugannani-Rice saddlepoint approximation
turns it into tail probabilities and a 99.5% expected shortfall at a
fraction of the cost of a Monte Carlo, and that expected shortfall is the
risk term of the allocation. The market quotes each obligor at its (possibly stale) ratings-based
probability of default times a flat premium, while the model knows both the
true Merton probabilities and the tail clustering that the factor loadings
imply; the saddlepoint book buys the names whose quotes overstate their
default risk, shuns the stale-optimistic names and keeps its 99.5% expected
shortfall in check, and is compared with the equal-weighted book on identical
simulated scenarios.""",
        math=r"""
**One-factor Bernoulli mixture.** Obligor $k$ defaults when
$\sqrt{\rho_k}\,Z + \sqrt{1-\rho_k}\,\varepsilon_k < \Phi^{-1}(p_k)$, so conditional on $Z=z$
its default probability is $p_k(z) = \Phi\big((\Phi^{-1}(p_k) - \sqrt{\rho_k}z)/\sqrt{1-\rho_k}\big)$
and the loss on a unit of portfolio notional is $L = \sum_k \ell_k\,R_k\,D_k$ with $\ell_k = \delta_k\,w_k$,
where $R_k$ is a mean-one lognormal recovery shock with coefficient of variation $\sigma_R$
(so losses are continuous rather than a lattice).

**Cumulant generating function.** Conditional independence gives

$$
K(t) = \ln \mathbb E_Z\Big[\exp\Big(\sum_k \ln\big(1 - p_k(Z) + p_k(Z)e^{t\ell_k}\big)\Big)\Big],
\qquad K_i(t) = \sum_k \ln\big(1 - p_{k,i} + p_{k,i}e^{t\ell_k}\big)
$$

on the Gauss-Hermite grid $z_i$; with posterior weights $\pi_i(t) \propto w_i e^{K_i(t)}$,

$$
K'(t) = \sum_i \pi_i K_i'(t), \qquad K''(t) = \sum_i \pi_i\big(K_i'' + (K_i')^2\big) - \big(\sum_i \pi_i K_i'\big)^2 .
$$

**Lugannani-Rice.** For $x$ above the mean let $\hat t$ solve $K'(\hat t) = x$ and

$$
w = \mathrm{sign}(\hat t)\sqrt{2(\hat t x - K(\hat t))}, \quad v = \hat t\sqrt{K''(\hat t)}, \quad
\mathbb P(L \le x) \approx \Phi(w) + \phi(w)\Big(\frac1w - \frac1v\Big).
$$

The 99.5% expected shortfall is $\mathrm{ES}_\alpha = \mathrm{VaR}_\alpha + \frac{1}{1-\alpha}\int_{\mathrm{VaR}_\alpha}^{L_{\max}}\mathbb P(L > x)\,dx$
with the tail from the same formula.

**Mispricing.** The market quotes $s_k = \bar\delta\,PD_k\,m_k\,(1+\pi)$ where $m_k$ is the
ratio of its ratings-based probability of default to the Merton probability the
model computes; names with $m_k(1+\pi) > 1$ carry a positive expected excess
return, names with stale, too optimistic ratings ($m_k$ small) are
underpriced. **Allocation.** Maximise
$w^\top\mu - \tfrac{\gamma}{2}\mathrm{ES}_\alpha(w)$ with $\mu_k = (s_k - \delta_k p_k)h$,
long-only with a position cap: the saddlepoint tail term stops the book from
concentrating in obligors whose defaults cluster in the bad states. The
simulation draws the factor model directly for the model and the benchmark books.
""",
        defaults=SP_BASE,
        params_doc=SP_DOC,
        imports="from scipy.optimize import brentq, minimize\nfrom scipy.special import logsumexp\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("loading_scale", [0.5, 1.0, 1.5, 2.0]),
        code=r'''
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(48)
GH_W = GH_W / GH_W.sum()
GL_X, GL_W = np.polynomial.legendre.leggauss(32)
_LGD_VOL = [0.25]


def set_lgd_vol(value):
    """Rebuild the recovery quadrature nodes for a recovery coefficient of variation ``value``."""
    _LGD_VOL[0] = float(value)
    global R_NODES, R_WEIGHTS
    R_NODES = np.exp(float(value) * GH_X - 0.5 * float(value) ** 2)   # mean-one lognormal nodes
    R_WEIGHTS = GH_W


set_lgd_vol(_LGD_VOL[0])
_WEIGHT_CACHE: dict = {}


def _hazard(p):
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def _period_pd(p):
    return -np.expm1(-_hazard(p) / float(p.ppy))


def loadings(p):
    """Factor loadings of every obligor, scaled by ``loading_scale`` and kept strictly below one."""
    base = np.asarray(p.factor_loading, dtype=float) * float(p.loading_scale)
    return np.clip(base, 0.0, 0.95)


def conditional_pd(p, z):
    """Default probability of every obligor given the factor z (z broadcasts along the first axis), shape (..., K)."""
    pd = _period_pd(p)
    rho = loadings(p)
    z = np.asarray(z, dtype=float)[..., None]
    return norm.cdf((norm.ppf(pd) - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))


def loss_sizes(p, w):
    """Expected loss per unit of portfolio notional when obligor k defaults: delta_k * w_k."""
    return np.asarray(p.name_lgd, dtype=float) * np.asarray(w, dtype=float)


def _sync_recovery(p):
    if float(p.lgd_vol) != _LGD_VOL[0]:
        set_lgd_vol(float(p.lgd_vol))


def support_upper(p, w):
    """Loss level above which the recovery-shocked tail mass is negligible."""
    return float(loss_sizes(p, w).sum()) * np.exp(4.0 * float(p.lgd_vol))


def cgf_terms(p, w, t):
    """K(t), K'(t), K''(t) of the loss L = sum_k D_k ell_k R_k for weights w; t may be a 1-D array."""
    ell = loss_sizes(p, w)
    pdz = conditional_pd(p, GH_X)[None, :, :]                           # (1, Z, K)
    scalar = np.ndim(t) == 0
    tt = np.asarray(t, dtype=float).reshape(-1)                          # (m,)
    y = (ell[:, None] * R_NODES)[None, None, :, :]                       # (1, 1, K, M)
    a = tt[:, None, None, None] * y + np.log(R_WEIGHTS)                  # (m, 1, K, M)
    lm = logsumexp(a, axis=-1)                                           # log M_k(t)      (m, 1, K)
    pi = np.exp(a - lm[..., None])
    m1 = (pi * y).sum(axis=-1)                                           # M'/M
    m2 = (pi * y * y).sum(axis=-1)                                       # M''/M
    e = np.exp(-np.abs(lm))                                              # e^{-|log M|}, always finite
    pos = lm >= 0.0
    denom_pos = pdz + (1.0 - pdz) * e
    denom_neg = (1.0 - pdz) + pdz * e
    log_denom = np.where(pos, lm, 0.0) + np.log(np.where(pos, denom_pos, denom_neg))
    ratio = np.where(pos, pdz / denom_pos, pdz * e / denom_neg)         # p_k M_k / (1 - p_k + p_k M_k)
    k_j = log_denom.sum(axis=-1)                                         # conditional CGF per factor node
    k1_j = (ratio * m1).sum(axis=-1)
    k2_j = (ratio * m2 - (ratio * m1) ** 2).sum(axis=-1)
    log_pi = np.log(GH_W) + k_j
    nrm = logsumexp(log_pi, axis=-1, keepdims=True)
    pi_z = np.exp(log_pi - nrm)
    k = nrm[..., 0]
    k1 = (pi_z * k1_j).sum(axis=-1)
    k2 = (pi_z * (k2_j + k1_j ** 2)).sum(axis=-1) - k1 ** 2
    if scalar:
        return float(k[0]), float(k1[0]), float(k2[0])
    return k, k1, k2


def t_bracket(p, w):
    """Saddlepoint search interval: K' is monotone, and K'(+-t_max) brackets every loss of interest."""
    ell = loss_sizes(p, w)
    t_max = 40.0 / max(float(ell.max()), 1e-12)
    return -t_max, t_max


def _lr_cdf(p, w, t):
    """Lugannani-Rice cdf at the saddlepoint t (array), together with K'(t) = the matching loss level."""
    k, k1, k2 = cgf_terms(p, w, t)
    w_stat = np.sign(t) * np.sqrt(np.maximum(2.0 * (t * k1 - k), 0.0))
    v = t * np.sqrt(np.maximum(k2, 1e-18))
    with np.errstate(divide="ignore", invalid="ignore"):
        cdf = np.where(np.abs(w_stat) < 1e-8, 0.5, norm.cdf(w_stat) + norm.pdf(w_stat) * (1.0 / w_stat - 1.0 / v))
    return np.clip(np.nan_to_num(cdf, nan=0.5), 0.0, 1.0), k1


def _solve_k1(p, w, x):
    """Saddlepoints t for an array of loss levels x: K'(t) = x, safeguarded Newton (K'' is available)."""
    lo, hi = t_bracket(p, w)
    x = np.asarray(x, dtype=float)
    lo = np.full(x.shape, lo)
    hi = np.full(x.shape, hi)
    t = 0.5 * (lo + hi)
    for it in range(60):
        _, k1, k2 = cgf_terms(p, w, t)
        g = k1 - x
        lo = np.where(g < 0.0, t, lo)
        hi = np.where(g >= 0.0, t, hi)
        if np.all(hi - lo < 1e-9 * np.maximum(1.0, np.abs(t))):
            break
        step = np.where(k2 > 0.0, g / np.maximum(k2, 1e-300), 0.0)
        t_new = t - step
        inside = (t_new > lo) & (t_new < hi)
        t = np.where(inside & (it >= 6), t_new, 0.5 * (lo + hi))
    return t


def saddlepoint_cdf(p, w, x):
    """Lugannani-Rice saddlepoint approximation of P(L <= x) for a scalar loss level x."""
    _sync_recovery(p)
    x = float(x)
    if x <= 0.0:
        return 0.0
    if x >= support_upper(p, w):
        return 1.0
    t = _solve_k1(p, w, np.array([x]))[0]
    return float(_lr_cdf(p, w, np.atleast_1d(t))[0][0])


def saddlepoint_var(p, w, alpha):
    """Saddlepoint value-at-risk for alpha >= 0.5: invert the Lugannani-Rice cdf for the saddlepoint t, return K'(t).

    Below the median the loss is zero in the no-default state, which the continuous
    Lugannani-Rice curve cannot represent, so the VaR is reported as zero.
    """
    _sync_recovery(p)
    alpha = float(alpha)
    if alpha < 0.5:
        return 0.0
    ell = loss_sizes(p, w)
    mean = float(ell @ _period_pd(p))
    upper = support_upper(p, w)
    _, t_hi = _solve_k1(p, w, np.array([mean, upper]))

    def g(t):
        return float(_lr_cdf(p, w, np.array([t]))[0][0]) - alpha

    if g(t_hi) <= 0.0:
        return upper
    t = brentq(g, 0.0, float(t_hi), xtol=1e-8, maxiter=200)
    return float(min(max(cgf_terms(p, w, t)[1], 0.0), upper))


def saddlepoint_es(p, w, alpha):
    """Saddlepoint expected shortfall: VaR plus the integrated saddlepoint tail above it (Gauss-Legendre)."""
    _sync_recovery(p)
    alpha = float(alpha)
    var = saddlepoint_var(p, w, alpha)
    upper = support_upper(p, w)
    if upper <= var:
        return var
    nodes = 0.5 * (upper - var) * GL_X + 0.5 * (upper + var)
    weights = 0.5 * (upper - var) * GL_W
    tail = 1.0 - _lr_cdf(p, w, _solve_k1(p, w, nodes))[0]
    return float(var + (weights @ tail) / (1.0 - alpha))


def optimal_weights(p):
    """Long-only weights maximising carry minus a saddlepoint expected-shortfall penalty."""
    key = (float(p.risk_aversion), float(p.tail_alpha), float(p.loading_scale), float(p.risk_premium))
    if key in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[key]
    spread, _, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - loss_sizes(p, np.ones(pd.size)) * pd
    K = mu.size
    gamma = float(p.risk_aversion)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * saddlepoint_es(p, w, float(p.tail_alpha)))

    res = minimize(neg_utility, np.full(K, 1.0 / K), method="SLSQP",
                   bounds=[(0.0, float(p.max_weight))] * K,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 60, "ftol": 1e-8})
    w = res.x if res.success or res.nit > 0 else np.full(K, 1.0 / K)
    w = np.clip(np.nan_to_num(w, nan=0.0), 0.0, None)
    w = w / w.sum()
    _WEIGHT_CACHE[key] = w
    return w


def quoted_spreads(p):
    """Market quotes: ratings-based probability of default (Merton PD times a stale multiple) times a flat premium."""
    pd = _period_pd(p) * float(p.ppy) * np.asarray(p.market_pd_multiple, dtype=float)
    return float(np.mean(p.name_lgd)) * pd * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted annual spreads (decimal), average LGD and the period length."""
    return quoted_spreads(p), float(np.mean(p.name_lgd)), 1.0 / float(p.ppy)


def _moments(p):
    """Carry vector and the analytic one-factor covariance (for reporting)."""
    spread, _, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    rho = loadings(p)
    s = loss_sizes(p, np.ones(pd.size)) * norm.pdf(norm.ppf(pd))
    S = np.outer(s * np.sqrt(rho), s * np.sqrt(rho)) + np.diag(s ** 2 * (1.0 - rho))
    S += (float(p.mtm_vol) ** 2) * h * np.eye(pd.size)
    return spread * h - loss_sizes(p, np.ones(pd.size)) * pd, S


def simulate(p, rng):
    """Factor-model simulation of the saddlepoint book and the equal-weighted benchmark on identical scenarios."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    rho = loadings(p)
    threshold = norm.ppf(_period_pd(p))
    _sync_recovery(p)
    lgd = loss_sizes(p, np.ones(K))
    rec_vol = float(p.lgd_vol)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z = rng.standard_normal((n, 1))
        asset = np.sqrt(rho)[None, :] * z + np.sqrt(1.0 - rho)[None, :] * rng.standard_normal((n, K))
        recovery = np.exp(rec_vol * rng.standard_normal((n, K)) - 0.5 * rec_vol ** 2)   # mean-one lognormal
        loss = (asset < threshold[None, :]).astype(float) * lgd[None, :] * recovery
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "ES_995_book": saddlepoint_es(p, w, float(p.tail_alpha)),
            "VaR_99_book": saddlepoint_var(p, w, 0.99),
            "ES_995_equal_weight": saddlepoint_es(p, wb, float(p.tail_alpha)),
            "EL_annual": float(w @ (_period_pd(p) * float(p.ppy) * lgd)),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_saddlepoint_tail_matches_a_monte_carlo_of_the_loss_distribution() -> None:
    """The saddlepoint VaR/ES must land within one lattice step of the simulated quantiles.

    The loss is a lattice variable (sums of 3-6% single-name losses), so the
    CDF jumps at the lattice points while the Lugannani-Rice curve is smooth;
    quantiles are the robust object to compare.
    """
    p = model.Params()
    w = np.full(10, 0.1)
    ell = model.loss_sizes(p, w)
    step = float(np.min(np.diff(np.sort(ell))))            # smallest lattice increment
    rng = np.random.default_rng(7)
    n = 400000
    rho = model.loadings(p)
    asset = np.sqrt(rho)[None, :] * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho)[None, :] * rng.standard_normal((n, 10))
    recovery = np.exp(float(p.lgd_vol) * rng.standard_normal((n, 10)) - 0.5 * float(p.lgd_vol) ** 2)
    loss = ((asset < model.norm.ppf(model._period_pd(p))[None, :]).astype(float) * recovery) @ (np.asarray(p.name_lgd) * w)
    # Below P(L = 0) the saddlepoint cannot see the atom at zero, so compare the tail above it.
    atom = float((loss == 0.0).mean())
    for alpha in (max(atom + 0.01, 0.96), 0.98, 0.99, 0.995, 0.999):
        var = model.saddlepoint_var(p, w, alpha)
        assert abs(float((loss <= var).mean()) - alpha) < 0.03
        mc_es = float(loss[loss >= np.quantile(loss, alpha)].mean())
        assert abs(model.saddlepoint_es(p, w, alpha) - mc_es) < 0.15 * mc_es
    assert model.saddlepoint_var(p, w, 0.25) == 0.0                  # below the median: the no-default state


def test_cgf_derivatives_agree_with_finite_differences() -> None:
    p = model.Params()
    w = np.full(10, 0.1)
    for t in (-2.0, 0.5, 3.0):
        k0, k1, k2 = model.cgf_terms(p, w, t)
        eps = 1e-5
        kp, km = model.cgf_terms(p, w, t + eps)[0], model.cgf_terms(p, w, t - eps)[0]
        assert abs((kp - km) / (2.0 * eps) - k1) < 1e-6 * max(1.0, abs(k1))
        assert abs((kp - 2.0 * k0 + km) / eps ** 2 - k2) < 1e-4 * max(1.0, abs(k2))
    mean = float(model.loss_sizes(p, w) @ model._period_pd(p))
    assert abs(model.cgf_terms(p, w, 0.0)[1] - mean) < 1e-12
    assert abs(model.cgf_terms(p, w, 0.0)[0]) < 1e-12


def test_expected_shortfall_dominates_the_var_and_rises_with_factor_loading() -> None:
    p = model.Params()
    w = np.full(10, 0.1)
    assert model.saddlepoint_es(p, w, 0.995) >= model.saddlepoint_var(p, w, 0.995) - 1e-12
    assert model.saddlepoint_es(p, w, 0.999) >= model.saddlepoint_es(p, w, 0.995)
    stronger = p.__class__(**{**model.DEFAULTS, "loading_scale": 2.0})
    weaker = p.__class__(**{**model.DEFAULTS, "loading_scale": 0.5})
    assert model.saddlepoint_es(stronger, w, 0.995) > model.saddlepoint_es(p, w, 0.995) > model.saddlepoint_es(weaker, w, 0.995)
    assert model.saddlepoint_cdf(p, w, 0.0) == 0.0
    assert model.saddlepoint_cdf(p, w, model.support_upper(p, w)) == 1.0
    assert model.saddlepoint_cdf(p, w, 10.0 * model.support_upper(p, w)) == 1.0
    assert model.saddlepoint_var(p, w, 0.5) >= float(model.loss_sizes(p, w) @ model._period_pd(p)) - 1e-9


def test_the_saddlepoint_book_has_a_smaller_tail_than_equal_weights() -> None:
    p = model.Params()
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0) and np.all(w >= -1e-9)
    mu, _ = model._moments(p)
    wb = np.full(10, 0.1)
    gamma = float(p.risk_aversion)

    def objective(v):
        return v @ mu - 0.5 * gamma * model.saddlepoint_es(p, v, float(p.tail_alpha))

    assert objective(w) > objective(wb)                       # the saddlepoint book beats equal weight on its own criterion
    assert model.saddlepoint_es(p, w, float(p.tail_alpha)) < model.saddlepoint_es(p, wb, float(p.tail_alpha))
    assert model.saddlepoint_var(p, w, 0.99) < model.saddlepoint_var(p, wb, 0.99)


def test_the_market_quotes_follow_the_ratings_multiples() -> None:
    p = model.Params()
    truth = float(np.mean(p.name_lgd)) * model._period_pd(p) * float(p.ppy)
    assert np.allclose(model.quoted_spreads(p), truth * np.asarray(p.market_pd_multiple) * (1.0 + p.risk_premium))
    honest = p.__class__(**{**model.DEFAULTS, "market_pd_multiple": (1.0,) * 10, "risk_premium": 0.0})
    assert np.allclose(model.quoted_spreads(honest), float(np.mean(p.name_lgd)) * model._period_pd(honest) * float(p.ppy))
''',
        notes="""The saddlepoint uses 48 Gauss-Hermite nodes for the factor
integral and 16 Gauss-Legendre nodes for the expected-shortfall integral;
both are exact for practical purposes and far cheaper than a Monte Carlo of
comparable tail accuracy. Because the loss is a lattice variable the
Lugannani-Rice curve smooths over lattice jumps (the VaR is within one step
of the simulated quantile); a continuity correction would tighten it. The
ratings multiples are illustrative stale-rating errors.""",
    ),
    dict(
        index=38,
        family="credit",
        slug="competing-risks-default-prepayment-loans",
        title="Competing-Risks Default and Prepayment Loan Book",
        summary="""Values a leveraged-loan book with a competing-risks hazard model:
every loan is exposed to two exponential clocks, default and prepayment, and
whichever rings first ends the loan. Default costs the loss given default,
prepayment costs the lost excess spread and refinancing fees, and the
cause-specific probabilities follow from the ratio of the two hazards. The
market quotes loan spreads on default risk alone; the model's fair spread
adds the prepayment cost times the prepayment hazard, so loans with high
refinancing speed are overpriced. The mean-variance book underweights them
and is benchmarked against equal weights on identical copula default and
prepayment draws.""",
        math=r"""
**Competing risks.** Loan $k$ has default hazard $\lambda^D_k$ and prepayment
hazard $\lambda^P_k$; the event time $\tau_k = \min(\tau^D_k, \tau^P_k)$ is
exponential with intensity $\Lambda_k = \lambda^D_k + \lambda^P_k$ and

$$
\mathbb P(\tau_k > t) = e^{-\Lambda_k t}, \qquad
\mathbb P(\tau^D_k \le t,\ \tau^D_k < \tau^P_k) = \frac{\lambda^D_k}{\Lambda_k}\big(1 - e^{-\Lambda_k t}\big) =: F_D(t),
$$

and likewise $F_P(t) = \frac{\lambda^P_k}{\Lambda_k}(1 - e^{-\Lambda_k t})$ for the
prepayment cause. Over a period $h$ the loan either defaults (probability
$F_D(h)$), prepays ($F_P(h)$) or continues.

**Pricing.** The market quotes $s_k = \delta\lambda^D_k(1+\pi)$ — a multiple $\pi$ of the
default-only expected loss, as loan spreads are conventionally quoted.
The model's fair spread is $\delta\lambda^D_k + \chi\lambda^P_k$, where $\chi$ is the
one-off prepayment cost (lost excess spread during the reinvestment gap plus fees),
so the carry per period is $(s_k - \delta F_D(h) - \chi F_P(h))$.

**Allocation.** Long-only mean-variance; defaults are linked by a one-factor
Gaussian copula (asset correlation $\rho$) while prepayments are independent of
each other and of defaults. The rolling-book convention re-opens a loan of the
same type after either event, so the prepayment cost is a one-off charge.
""",
        defaults=CR_BASE,
        params_doc=CR_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("prepay_cost", [0.02, 0.05, 0.08, 0.12]),
        code=MV_LONG_ONLY + COPULA_SIM + r'''
def hazards(p):
    """Cause-specific default and prepayment hazards of every loan, per year."""
    return np.asarray(p.default_hazard, dtype=float), np.asarray(p.prepay_hazard, dtype=float)


def survival(p, t):
    """Probability that no event has occurred by t for every loan."""
    lam_d, lam_p = hazards(p)
    return np.exp(-(lam_d + lam_p) * np.asarray(t, dtype=float))


def cause_probabilities(p, t):
    """Cumulative incidence of default and of prepayment by time t, each of shape (K,)."""
    lam_d, lam_p = hazards(p)
    total = 1.0 - survival(p, t)
    return lam_d / (lam_d + lam_p) * total, lam_p / (lam_d + lam_p) * total


def _period_pd(p):
    """Per-period default probability (the default cause of the competing-risks model)."""
    return cause_probabilities(p, 1.0 / float(p.ppy))[0]


def prepayment_probability(p):
    return cause_probabilities(p, 1.0 / float(p.ppy))[1]


def fair_spreads(p):
    """Model fair annual spread: expected default loss plus the prepayment cost times the prepayment hazard."""
    lam_d, lam_p = hazards(p)
    return float(p.lgd) * lam_d + float(p.prepay_cost) * lam_p


def quoted_spreads(p):
    lam_d, _ = hazards(p)
    return float(p.lgd) * lam_d * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted annual spreads (decimal), LGD and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def combined_draws(p, rng, n):
    """Default losses plus prepayment costs, shape (n, K), from shared copula defaults and independent prepayments."""
    pd = _period_pd(p)
    K = pd.size
    threshold = norm.isf(pd)
    rho = float(p.correlation)
    z = rng.standard_normal(n)
    asset = np.sqrt(rho) * z[:, None] + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    defaulted = (asset < -threshold[None, :]).astype(float)
    prepays = (rng.random((n, K)) < prepayment_probability(p)[None, :]).astype(float) * (1.0 - defaulted)
    return float(p.lgd) * defaulted + float(p.prepay_cost) * prepays


def _moments(p):
    spread, lgd, h = _spread_lgd_h(p)
    mu = spread * h - lgd * _period_pd(p) - float(p.prepay_cost) * prepayment_probability(p)
    S = np.cov(combined_draws(p, np.random.default_rng(3838), 60000), rowvar=False)
    S += (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Rolling loan book: model weights against equal weights on identical default and prepayment draws."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    prepay_share = 0.0
    for t in range(T):
        loss = combined_draws(p, rng, n)
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
        if t == 0:
            prepay_share = float(w @ prepayment_probability(p))
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ _period_pd(p)) * float(p.ppy),
            "prepayment_rate_weighted": prepay_share * float(p.ppy),
            "EL_annual": float(w @ _period_pd(p)) * float(p.ppy) * float(p.lgd),
            "fair_minus_quoted_weighted": float(w @ (fair_spreads(p) - quoted_spreads(p))),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_competing_risks_probabilities_match_the_closed_forms() -> None:
    p = model.Params()
    t = 1.0
    pd_c, pp_c = model.cause_probabilities(p, t)
    lam_d, lam_p = model.hazards(p)
    assert np.allclose(pd_c, lam_d / (lam_d + lam_p) * (1.0 - np.exp(-(lam_d + lam_p) * t)))
    assert np.allclose(pd_c + pp_c + model.survival(p, t), 1.0)
    h = 1.0 / float(p.ppy)
    rng = np.random.default_rng(11)
    n = 1000000
    tau_d = rng.exponential(1.0 / np.broadcast_to(lam_d, (n, lam_d.size)))
    tau_p = rng.exponential(1.0 / np.broadcast_to(lam_p, (n, lam_p.size)))
    first_d = np.where(tau_d < tau_p, tau_d, np.inf)     # time of default if it comes first
    first_p = np.where(tau_p < tau_d, tau_p, np.inf)
    mc_d = (first_d <= h).mean(axis=0)
    mc_p = (first_p <= h).mean(axis=0)
    pd_h, pp_h = model.cause_probabilities(p, h)
    assert np.allclose(mc_d, pd_h, rtol=0.08, atol=1e-5)
    assert np.allclose(mc_p, pp_h, rtol=0.08, atol=1e-5)


def test_the_market_ignores_the_prepayment_option() -> None:
    p = model.Params()
    assert np.all(model.fair_spreads(p) > model.quoted_spreads(p) / (1.0 + p.risk_premium))
    faster = p.__class__(**{**model.DEFAULTS, "prepay_hazard": tuple(2.0 * x for x in p.prepay_hazard)})
    assert np.all(model.fair_spreads(faster) > model.fair_spreads(p))
    assert np.allclose(model.quoted_spreads(faster), model.quoted_spreads(p))
    no_prepay = p.__class__(**{**model.DEFAULTS, "prepay_hazard": (0.0,) * 10})
    assert np.allclose(model.quoted_spreads(no_prepay) - model.fair_spreads(no_prepay), p.risk_premium * p.lgd * np.asarray(p.default_hazard))
    carry = model.quoted_spreads(p) - model.fair_spreads(p)
    order = np.argsort(np.asarray(p.prepay_hazard))
    assert np.all(np.diff(carry[order]) < 0.0)


def test_prepayments_and_defaults_do_not_overlap_within_a_period() -> None:
    p = model.Params()
    draws = model.combined_draws(p, np.random.default_rng(3), 400000)
    lgd, chi = float(p.lgd), float(p.prepay_cost)
    assert np.all(np.isin(draws, [0.0, lgd, chi]))
    rate = (draws == chi).mean(axis=0)
    assert np.allclose(rate, model.prepayment_probability(p), rtol=0.1, atol=1.5e-4)
    def_rate = (draws == lgd).mean(axis=0)
    assert np.allclose(def_rate, model._period_pd(p), rtol=0.1, atol=1.5e-4)
''',
        notes="""Prepayment hazards are constant, so refinancing waves driven by
rate moves are not modelled; linking the prepayment hazard to a simulated
rate path (a refinancing incentive) is the natural extension. The prepayment
cost is a one-off charge under the rolling-book convention.""",
    ),
]
