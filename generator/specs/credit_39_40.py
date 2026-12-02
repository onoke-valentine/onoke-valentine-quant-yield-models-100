"""Credit Derivative Optimization — models 39 and 40."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT_DOC, MV_LONG_ONLY

# --------------------------------------------------------------------------- 39
CB_BASE = {
    **BASE,
    "spreads": (11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6),
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "asset_drift": 0.04,
    "horizon": 1.0,
    "coupons": (5.0, 4.5, 4.0, 4.0, 3.5, 3.5, 3.0, 3.0, 2.5, 2.5),
    "conversion_premium": (0.25, 0.20, 0.30, 0.15, 0.20, 0.25, 0.10, 0.15, 0.20, 0.10),
    "face": 100.0,
    "spot": 100.0,
    "maturity": 4.0,
    "risk_free": 0.03,
    "dividend_yield": 0.0,
    "market_vol_multiple": (0.70, 0.95, 0.75, 1.10, 0.80, 1.05, 0.85, 1.15, 0.90, 1.00),
    "stale_scale": 1.0,
    "borrow_fee": 0.005,
    "recovery": 0.35,
    "default_stock_drop": 0.80,
    "spread_vol_mult": 0.25,
    "spread_floor_vol": 0.010,
    "spread_duration": 3.0,
    "hedge_noise_scale": 1.0,
    "correlation": 0.30,
    "default_correlation": 0.18,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
CB_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("spreads", "asset_vols", "leverage", "asset_drift", "horizon", "correlation")},
    "coupons": "Annual coupon of every convertible, in percent of face.",
    "conversion_premium": "Premium of the conversion price over the spot at issuance.",
    "face": "Face value redeemed at maturity (per bond).",
    "spot": "Stock price today (the convertibles are valued at the spot).",
    "maturity": "Remaining maturity of every convertible, in years.",
    "risk_free": "Continuously compounded risk-free rate used for financing and discounting.",
    "dividend_yield": "Continuous dividend yield of the underlying stock.",
    "market_vol_multiple": "Ratio of the market's (stale) volatility estimate to the model's for every issuer.",
    "stale_scale": "Market-wide multiplier on the stale volatility estimates (1 = the base mispricing pattern).",
    "borrow_fee": "Annual stock-borrow fee paid on the short hedge.",
    "recovery": "Recovery of the convertible's face value in default.",
    "default_stock_drop": "Fraction of its value the stock loses in default (gained on the short hedge).",
    "spread_vol_mult": "Volatility of the credit spread as a multiple of its level.",
    "spread_floor_vol": "Floor on the credit-spread volatility (absolute).",
    "spread_duration": "Spread duration of the bond floor, in years.",
    "hedge_noise_scale": "Multiplier of the realised-variance noise of the gamma scalping (1 = continuous hedging).",
    "default_correlation": "Asset correlation of the one-factor copula driving defaults.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per convertible.",
}

# --------------------------------------------------------------------------- 40
FJ_BASE = {
    **BASE,
    "ppy": 1,
    "T": 10,
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "asset_drift": 0.04,
    "horizon": 1.0,
    "lgd_intercept": (0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45),
    "lgd_sensitivity": (0.25, 0.20, 0.15, 0.30, 0.10, 0.25, 0.20, 0.15, 0.30, 0.10),
    "lgd_scale": 1.0,
    "correlation": 0.18,
    "market_lgd": (0.60, 0.30, 0.55, 0.30, 0.60, 0.38, 0.58, 0.32, 0.56, 0.40),
    "risk_premium": 1.50,
    "mtm_vol": 0.03,
    "risk_aversion": 8.0,
    "max_weight": 0.35,
}
FJ_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "horizon", "correlation")},
    "lgd_intercept": "Intercept a_k of the systematic loss given default, LGD_k = clip(a_k - b_k Z, 0, 1).",
    "lgd_sensitivity": "Sensitivity b_k of the loss given default to the systematic factor (high defaults = high LGD).",
    "lgd_scale": "Multiplier applied to every LGD sensitivity.",
    "market_lgd": "Loss given default the market assumes for every name (recovery study, no systematic component).",
    "risk_premium": "Multiple of its own expected loss at which the market quotes the spread.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}


SPECS = [
    dict(
        index=39,
        family="credit",
        slug="convertible-bond-arbitrage-delta-hedge",
        title="Convertible-Bond Arbitrage with Delta Hedging",
        summary="""Values ten convertible bonds as a risky straight bond plus a
conversion-ratio call on the stock (the Merton-Ingersoll decomposition), and
runs the classic convertible-arbitrage trade: buy the convertible, short the
model delta of the stock, finance at the risk-free rate. The hedged position
earns the credit spread on the bond floor net of the stock-borrow fee, plus
the gamma-scalping profit that arises because the market prices the embedded
option with a stale volatility that is too low for some issuers and too high
for others, minus default losses net of the short-stock gain and minus
credit-spread and realised-variance noise. A long-only mean-variance book
overweights the convertibles whose stale volatility is furthest below the
truth; the benchmark is the equal-weighted hedged book on identical stock and
default scenarios.""",
        math=r"""
**Decomposition.** Convertible $k$ has face $F$, annual coupon $c_k$, issuer
spread $s_k$, maturity $T$ and conversion ratio $\kappa_k = F/(S_0(1+\text{premium}_k))$.
With $K_k = F/\kappa_k$ the conversion price,

$$
V_k(S) = \underbrace{\sum_{i=1}^{T} c_k e^{-(r+s_k)i} + F e^{-(r+s_k)T}}_{\text{risky bond floor } B_k}
+ \kappa_k\, C(S, K_k, \sigma_k, r, T, q),
$$

the Black-Scholes call on the stock with volatility $\sigma_k$ (the equity
volatility is set equal to the firm's asset volatility of the shared universe)
and dividend yield $q$.  Its equity delta and gamma are
$\Delta_k = \kappa_k N(d_1)$ and $\Gamma_k = \kappa_k\phi(d_1)/(S\sigma_k\sqrt T)$.

**Market price.** The market runs the same formula with a stale volatility
$\sigma^{mkt}_k = m_k\sigma_k$ (times a market-wide scale), so $P^{mkt}_k = V_k(S_0; \sigma^{mkt}_k)$
and the mispricing is $V_k/P^{mkt}_k - 1$.

**Hedged carry (per unit of convertible value, per year).**
Credit carry on the bond floor net of the borrow fee on the short stock,
$c_k = s_k B_k/V_k - \beta\,\Delta_k\kappa_k S_0/V_k$; gamma scalping at the
true volatility against the market's,
$g_k = \tfrac12\Gamma_kS_0^2(\sigma_k^2 - \sigma_k^{mkt\,2})/V_k$, with
realised-variance noise $\tfrac12\Gamma_kS_0^2\sigma_k^2\sqrt{2h}\,\xi_k/V_k$;
spread noise $-D_s\max(\sigma_{floor}, \lambda_s s_k)(B_k/V_k)\sqrt h\,\eta_k$;
and default (Merton hazard $\lambda_k$ of the shared universe, one-factor
copula) costing $\ell_k = (1-R) - \delta\,\Delta_k\kappa_kS_0/V_k$, the loss
of the convertible net of the gain on the short stock.

**Allocation.** Long-only mean-variance on
$\mu_k = c_k + g_k - PD_k\ell_k$ with the one-factor residual covariance
$\rho\, vv^\top + (1-\rho)\,\mathrm{diag}(v^2)$, $v_k$ the root of the
variance and spread noise variances, plus the Bernoulli default variance.
The equal-weighted hedged book is simulated on the same scenarios.
""",
        defaults=CB_BASE,
        params_doc=CB_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("stale_scale", [0.85, 1.00, 1.15, 1.30]),
        code=MV_LONG_ONLY + r'''
def _cb_inputs(p):
    """Static inputs of every convertible: conversion ratio, coupon, spread, volatility, stock, rates."""
    face, spot = float(p.face), float(p.spot)
    kappa = face / (spot * (1.0 + np.asarray(p.conversion_premium, dtype=float)))
    coupon = np.asarray(p.coupons, dtype=float) / 100.0 * face
    spread = np.asarray(p.spreads, dtype=float) / 100.0
    sigma = np.asarray(p.asset_vols, dtype=float)
    return face, spot, float(p.risk_free), float(p.maturity), float(p.dividend_yield), kappa, coupon, spread, sigma


def bond_floor(p):
    """Risky straight-bond value of every convertible: coupons and face discounted at r + s."""
    face, _, r, T, _, _, coupon, spread, _ = _cb_inputs(p)
    years = np.arange(1, int(round(T)) + 1, dtype=float)
    y = r + spread
    return (coupon[:, None] * np.exp(-y[:, None] * years[None, :])).sum(axis=1) + face * np.exp(-y * T)


def _d1_d2(S, K, sigma, r, T, q):
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol
    return d1, d1 - vol


def cb_price(p, S, sigma=None):
    """Model value of every convertible at stock price S (scalar or one price per convertible)."""
    face, _, r, T, q, kappa, _, _, sig = _cb_inputs(p)
    sigma = sig if sigma is None else np.asarray(sigma, dtype=float)
    S = np.broadcast_to(np.asarray(S, dtype=float), kappa.shape)
    K = face / kappa
    d1, d2 = _d1_d2(S, K, sigma, r, T, q)
    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return bond_floor(p) + kappa * call


def _default_hazard(p):
    """Annual default intensity implied by the Merton distance to default of the shared universe."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def hedged_moments(p):
    """Per-name carry, gamma-scalping alpha, noise volatilities and default loss of the hedged convertibles."""
    face, spot, r, T, q, kappa, _, spread, sigma = _cb_inputs(p)
    m = np.asarray(p.market_vol_multiple, dtype=float) * float(p.stale_scale)
    K = face / kappa
    d1, d2 = _d1_d2(spot, K, sigma, r, T, q)
    floor = bond_floor(p)
    value = floor + kappa * (spot * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    market = cb_price(p, spot, sigma * m)
    delta = kappa * norm.cdf(d1)
    gamma = kappa * norm.pdf(d1) / (spot * sigma * np.sqrt(T))
    unit = 0.5 * gamma * spot ** 2 / value                       # P&L per unit of variance gap, as a share of value
    carry = spread * floor / value - float(p.borrow_fee) * delta * spot / value
    volgap = unit * (sigma ** 2 - (sigma * m) ** 2)
    noise_vol = unit * sigma ** 2 * np.sqrt(2.0) * float(p.hedge_noise_scale)
    spread_vol = (np.maximum(float(p.spread_floor_vol), float(p.spread_vol_mult) * spread)
                  * float(p.spread_duration) * floor / value)
    hazard = _default_hazard(p)
    pd_annual = -np.expm1(-hazard)
    default_loss = (1.0 - float(p.recovery)) - float(p.default_stock_drop) * delta * spot / value
    return {
        "value": value, "market": market, "floor": floor, "delta": delta, "gamma": gamma,
        "mispricing": value / market - 1.0, "carry": carry, "volgap": volgap, "noise_vol": noise_vol,
        "spread_vol": spread_vol, "hazard": hazard, "pd_annual": pd_annual, "default_loss": default_loss,
    }


def _moments(p):
    """Per-period expected return and covariance of the hedged convertible book."""
    m = hedged_moments(p)
    h = 1.0 / float(p.ppy)
    rho = float(p.correlation)
    mu = m["carry"] + m["volgap"] - m["pd_annual"] * m["default_loss"]
    v = np.sqrt(m["noise_vol"] ** 2 + m["spread_vol"] ** 2)
    S = rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2)
    S += np.diag(m["pd_annual"] * (1.0 - m["pd_annual"]) * m["default_loss"] ** 2)
    return mu * h, S * h


def simulate(p, rng):
    """Delta-hedged convertible book versus the equal-weighted hedged book on identical scenarios."""
    m = hedged_moments(p)
    w = optimal_weights(p)
    K = m["carry"].size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    pd_period = -np.expm1(-m["hazard"] * h)
    threshold = norm.isf(pd_period)
    rho, rho_d = float(p.correlation), float(p.default_correlation)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        a = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
        a_s = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
        asset = np.sqrt(rho_d) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho_d) * rng.standard_normal((n, K))
        defaulted = (asset < -threshold[None, :]).astype(float)
        pnl = (m["volgap"] * h + m["noise_vol"] * np.sqrt(h) * a
               - m["spread_vol"] * np.sqrt(h) * a_s
               - m["default_loss"] * defaulted + m["carry"] * h)
        r[t] = pnl @ w
        rb[t] = pnl @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "model_value": float(w @ m["value"]),
            "market_price": float(w @ m["market"]),
            "mispricing": float(w @ m["mispricing"]),
            "delta": float(w @ m["delta"]),
            "credit_carry": float(w @ m["carry"]),
            "volgap_alpha": float(w @ m["volgap"]),
            "PD_annual": float(w @ m["pd_annual"]),
        },
    )
''',
        extra_tests=r'''
def _p():
    return model.Params(**model.DEFAULTS)


def test_decomposition_respects_the_floor_and_parity() -> None:
    p = _p()
    floor = model.bond_floor(p)
    parity_kappa = p.face / (p.spot * (1.0 + np.asarray(p.conversion_premium)))
    for S in (50.0, 100.0, 130.0):
        value = model.cb_price(p, S)
        assert np.all(value >= floor - 1e-9)
        assert np.all(value >= parity_kappa * S - 1e-9)              # conversion value
        assert np.all(value <= floor + parity_kappa * S + 1e-9)      # bond plus stock is the upper bound
    grid = np.array([model.cb_price(p, s) for s in np.linspace(20.0, 400.0, 40)])
    assert np.all(np.diff(grid, axis=0) > 0.0)                       # monotone in the stock
    assert np.all(grid[0] <= floor + 0.5)                             # option nearly worthless at S = 20
    # deep in the money: call >= S - K e^{-rT}, so value - parity >= floor - F e^{-rT} (and -> it as S grows)
    deficit = floor - p.face * np.exp(-p.risk_free * p.maturity)
    assert np.all(grid[-1] - parity_kappa * 400.0 >= deficit - 1e-9)
    assert np.all(grid[-1] - parity_kappa * 400.0 <= deficit + 0.1 * p.face)


def test_delta_and_gamma_match_finite_differences() -> None:
    p = _p()
    m = model.hedged_moments(p)
    eps = 1e-4
    up, dn = model.cb_price(p, p.spot + eps), model.cb_price(p, p.spot - eps)
    assert np.allclose((up - dn) / (2.0 * eps), m["delta"], rtol=1e-5)
    mid = model.cb_price(p, p.spot)
    assert np.allclose((up - 2.0 * mid + dn) / eps ** 2, m["gamma"], rtol=1e-3)


def test_stale_market_volatility_creates_the_mispricing() -> None:
    p = _p()
    m = model.hedged_moments(p)
    multiples = np.asarray(p.market_vol_multiple)
    cheap, rich = multiples < 1.0, multiples > 1.0
    assert np.all(m["mispricing"][cheap] > 0.0) and np.all(m["mispricing"][rich] < 0.0)
    assert np.all(m["volgap"][cheap] > 0.0) and np.all(m["volgap"][rich] < 0.0)
    assert abs(m["mispricing"][multiples == 1.0][0]) < 1e-12
    honest = p.__class__(**{**model.DEFAULTS, "market_vol_multiple": (1.0,) * 10})
    mh = model.hedged_moments(honest)
    assert np.allclose(mh["mispricing"], 0.0, atol=1e-12) and np.allclose(mh["volgap"], 0.0, atol=1e-12)
    # a wider volatility gap is a bigger mispricing, name by name
    wider = p.__class__(**{**model.DEFAULTS, "market_vol_multiple": tuple(0.5 * v for v in multiples)})
    mw = model.hedged_moments(wider)
    assert np.all(np.abs(mw["mispricing"]) > np.abs(m["mispricing"]))


def test_hedged_book_matches_its_analytic_moments() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 40000})
    mu, _ = model._moments(p)
    w = model.optimal_weights(p)
    out = model.simulate(p, np.random.default_rng(7))
    expected = float(w @ mu)
    assert abs(out.r.mean() - expected) < 0.10 * abs(expected) + 1e-5
    assert expected > 0.0
    # the equal-weighted book earns less per unit of hedged risk than the model book
    sr_model = out.r.mean(axis=0) / out.r.std(axis=0, ddof=1)
    sr_bench = out.rb.mean(axis=0) / out.rb.std(axis=0, ddof=1)
    assert np.mean(sr_model) > np.mean(sr_bench)


def test_default_loss_is_largely_covered_by_the_short_stock() -> None:
    p = _p()
    m = model.hedged_moments(p)
    unhedged = 1.0 - float(p.recovery)
    assert np.all(m["default_loss"] < 0.6 * unhedged)                 # the short stock absorbs most of the hit
    assert np.all(m["default_loss"] > 0.0)
    assert m["pd_annual"][0] > m["pd_annual"][-1] and m["pd_annual"][1] > m["pd_annual"][-1]
''',
        notes="""The decomposition ignores the issuer's soft-call and the
holder's put, and values the bond floor at the issuer's spread while the
option is valued at the risk-free rate, so the floor-plus-call upper bound is
only exact away from deep conversion. The market's volatility estimate is
assumed to stay stale over the horizon, which is what makes the gamma-scalping
profit a persistent premium rather than a one-off convergence trade.""",
    ),
    dict(
        index=40,
        family="credit",
        slug="frye-jacobs-systematic-lgd",
        title="Frye-Jacobs Systematic Loss-Given-Default Book",
        summary="""Prices a book of ten bonds when the loss given default is
systematic, as in Frye and Jacobs (2012): every name's LGD is a linear
function of the same factor that drives defaults, clipped to [0, 1], so
losses are largest exactly when defaults cluster. The one-factor Gaussian
copula then gives conditional default probabilities and conditional LGDs, and
Gauss-Hermite quadrature over the factor delivers the expected loss, the full
loss covariance and the stressed LGD and loss in closed form. The market
quotes every name at a flat premium over its own recovery-study LGD times the
Merton probability of default, ignoring the systematic component, so the
names whose LGD is most cycle-sensitive are the most underpriced for their
tail. The model's long-only mean-variance book is compared with the
equal-weighted book on identical annual scenarios.""",
        math=r"""
**Systematic LGD.** With $Z$ the single systematic factor (standard normal),
name $k$ defaults with probability

$$
p_k(z) = \Phi\Big(\frac{\Phi^{-1}(p_k) - \sqrt\rho\, z}{\sqrt{1-\rho}}\Big), \qquad
\mathrm{LGD}_k(z) = \min\big(\max(a_k - b_k z,\,0),\,1\big),
$$

so that low realisations of $z$ (many defaults) come with high LGDs. The
default probabilities $p_k$ come from the Merton distance to default of the
shared universe; defaults are independent conditional on $z$.

**Moments by quadrature.** With Gauss-Hermite nodes $z_j$ and weights
$\omega_j$ (for the standard normal), the per-name expected loss is
$EL_k = \sum_j \omega_j p_k(z_j)\,\mathrm{LGD}_k(z_j)$ and, writing
$m_k(z) = p_k(z)\mathrm{LGD}_k(z)$, the loss covariance is

$$
\Sigma = \mathrm{Cov}_z\big(m(z)\big) + \mathrm{diag}\Big(\mathbb{E}_z\big[p_k(z)(1-p_k(z))\,\mathrm{LGD}_k(z)^2\big]\Big).
$$

Without clipping the expected loss has the closed form
$EL_k = a_k p_k + b_k\sqrt\rho\,\phi(\Phi^{-1}(p_k))$: the second term is the
systematic-LGD premium that an independent-LGD model misses.

**Stress.** Conditioning on the worst $\alpha$ of the factor, $z \le \Phi^{-1}(\alpha)$,
gives the stressed LGD $\mathbb{E}[\mathrm{LGD}_k \mid z \le c] = a_k + b_k\phi(c)/\Phi(c)$
(without clipping) and the stressed loss $\mathbb{E}[m_k(z) \mid z \le c]$.

**Pricing and allocation.** The market quotes $s_k = \delta^{mkt}_k p_k (1+\pi)$
with a flat premium $\pi$ over its recovery-study LGD $\delta^{mkt}_k$ times the
Merton PD. The model maximises $w^\top\mu - \tfrac{\gamma}{2} w^\top\Sigma w$ with
$\mu_k = s_k h - EL_k$, long-only with a cap; periods are annual so that the
within-period covariance between defaults and LGDs is the one Frye and Jacobs
measure.
""",
        defaults=FJ_BASE,
        params_doc=FJ_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("lgd_scale", [0.0, 0.5, 1.0, 2.0]),
        code=MV_LONG_ONLY + r'''
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(96)
GH_W = GH_W / GH_W.sum()


def _hazard(p):
    """Annual default intensity implied by the Merton distance to default of the shared universe."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def annual_pd(p):
    """One-year default probability of every name."""
    return -np.expm1(-_hazard(p))


def period_pd(p):
    """Per-period default probability of every name."""
    return -np.expm1(-_hazard(p) / float(p.ppy))


def sensitivities(p):
    """LGD sensitivities b_k, scaled by ``lgd_scale``."""
    return np.asarray(p.lgd_sensitivity, dtype=float) * float(p.lgd_scale)


def conditional_pd(p, z):
    """Default probability of every name given the systematic factor z (z broadcasts along the first axis)."""
    rho = float(p.correlation)
    z = np.asarray(z, dtype=float)[..., None]
    return norm.cdf((norm.ppf(period_pd(p)) - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))


def conditional_lgd(p, z):
    """Loss given default of every name given the systematic factor z, clipped to [0, 1]."""
    a = np.asarray(p.lgd_intercept, dtype=float)
    z = np.asarray(z, dtype=float)[..., None]
    return np.clip(a - sensitivities(p) * z, 0.0, 1.0)


def expected_lgd(p):
    """Unconditional mean loss given default of every name."""
    return GH_W @ conditional_lgd(p, GH_X)


def expected_loss(p):
    """Expected loss per unit of notional per period, including the systematic-LGD premium."""
    return GH_W @ (conditional_pd(p, GH_X) * conditional_lgd(p, GH_X))


def independent_loss(p):
    """Expected loss an independent-LGD model computes: PD times mean LGD."""
    return period_pd(p) * expected_lgd(p)


def closed_form_loss(p):
    """Expected loss without the [0, 1] clipping: a p + b sqrt(rho) phi(Phi^-1(p))."""
    rho = float(p.correlation)
    pd = period_pd(p)
    a = np.asarray(p.lgd_intercept, dtype=float)
    return a * pd + sensitivities(p) * np.sqrt(rho) * norm.pdf(norm.ppf(pd))


def loss_moments(p):
    """Per-name expected loss and the full loss covariance (per unit of notional, per period)."""
    pdz, lgdz = conditional_pd(p, GH_X), conditional_lgd(p, GH_X)
    m = pdz * lgdz
    mu = GH_W @ m
    centred = m - mu
    cov = centred.T @ (centred * GH_W[:, None])
    cov += np.diag(GH_W @ (pdz * (1.0 - pdz) * lgdz ** 2))
    return mu, 0.5 * (cov + cov.T)


def stress_weights(alpha):
    """Gauss-Hermite weights re-normalised on the worst alpha tail of the factor.

    The indicator of the tail region is integrated by the same quadrature, so the
    stressed expectations are accurate to a fraction of a percent rather than to
    machine precision.
    """
    c = norm.ppf(float(alpha))
    tail = np.where(GH_X <= c, GH_W, 0.0)
    return tail / tail.sum()


def stress_lgd(p, alpha=0.05):
    """Expected loss given default of every name in the worst alpha tail of the systematic factor."""
    return stress_weights(alpha) @ conditional_lgd(p, GH_X)


def stress_loss(p, alpha=0.05):
    """Expected loss of every name in the worst alpha tail of the systematic factor."""
    return stress_weights(alpha) @ (conditional_pd(p, GH_X) * conditional_lgd(p, GH_X))


def quoted_spreads(p):
    """Market quotes: recovery-study LGD times the Merton PD, times a flat premium."""
    return np.asarray(p.market_lgd, dtype=float) * annual_pd(p) * (1.0 + float(p.risk_premium))


def _moments(p):
    """Per-period expected excess return and covariance of the default-risky book."""
    h = 1.0 / float(p.ppy)
    mu = (quoted_spreads(p) * h - expected_loss(p))
    _, cov = loss_moments(p)
    cov = cov + (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, cov


def simulate(p, rng):
    """Annual one-factor simulation of the book: defaults and LGDs share the systematic factor."""
    w = optimal_weights(p)
    K = w.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    spread = quoted_spreads(p)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z = rng.standard_normal(n)                                    # one systematic factor per scenario
        pdz = conditional_pd(p, z)
        loss = (rng.random((n, K)) < pdz).astype(float) * conditional_lgd(p, z)
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "EL": float(w @ expected_loss(p)),
            "EL_independent": float(w @ independent_loss(p)),
            "systematic_share": float(1.0 - (w @ independent_loss(p)) / (w @ expected_loss(p))),
            "stress_LGD_95": float(w @ stress_lgd(p, 0.05)),
            "stress_loss_95": float(w @ stress_loss(p, 0.05)),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_quadrature_reproduces_the_closed_form_without_clipping() -> None:
    p = model.Params()
    small = p.__class__(**{**model.DEFAULTS, "lgd_sensitivity": (0.05,) * 10, "lgd_scale": 1.0})
    core = model.GH_W > 1e-12                                         # nodes carrying all the mass
    lgd = model.conditional_lgd(small, model.GH_X[core])
    assert np.all((lgd > 0.0) & (lgd < 1.0))                          # nothing clipped where it matters
    assert np.allclose(model.expected_loss(small), model.closed_form_loss(small), rtol=1e-6)
    assert np.allclose(model.expected_lgd(small), np.asarray(p.lgd_intercept), atol=1e-8)


def test_systematic_lgd_adds_a_premium_to_the_expected_loss() -> None:
    p = model.Params()
    flat = p.__class__(**{**model.DEFAULTS, "lgd_scale": 0.0})
    double = p.__class__(**{**model.DEFAULTS, "lgd_scale": 2.0})
    assert np.allclose(model.independent_loss(flat), model.expected_loss(flat))
    assert np.all(model.expected_loss(p) > model.independent_loss(p) * 1.10)   # systematic premium >= 10%
    assert np.all(model.expected_loss(p) > model.expected_loss(flat))
    assert np.all(model.expected_loss(double) > model.expected_loss(p))
    mu, cov = model.loss_moments(p)
    assert np.allclose(mu, model.expected_loss(p))
    off = ~np.eye(mu.size, dtype=bool)
    assert np.all(cov[off] > 0.0)                                   # losses co-move through the factor
    assert np.all(np.diag(cov) > 0.0)
    # the independent-LGD model misses part of the off-diagonal LGD co-movement
    _, cov_flat = model.loss_moments(flat)
    assert np.all(cov[off] > cov_flat[off] * 1.05)


def test_stressed_lgd_and_loss_exceed_their_unconditional_means() -> None:
    p = model.Params()
    lgd, loss = model.stress_lgd(p, 0.05), model.stress_loss(p, 0.05)
    assert np.all(lgd > model.expected_lgd(p) + 0.05)
    assert np.all(loss > model.expected_loss(p) * 1.5)
    assert np.all(model.stress_lgd(p, 0.01) > lgd)                   # deeper stress, higher LGD
    assert np.allclose(model.stress_lgd(p, 0.999), model.expected_lgd(p), rtol=1e-2)   # no stress = the mean
    assert np.all(model.stress_lgd(p, 0.5) > model.expected_lgd(p))                     # a below-median factor is already a stress
    small = p.__class__(**{**model.DEFAULTS, "lgd_sensitivity": (0.05,) * 10})
    c = model.norm.ppf(0.05)
    closed = np.asarray(p.lgd_intercept) + 0.05 * model.norm.pdf(c) / 0.05
    # the tail indicator is integrated by the same quadrature, which is accurate to a fraction of a percent
    assert np.allclose(model.stress_lgd(small, 0.05), closed, rtol=5e-3)


def test_monte_carlo_matches_the_quadrature_moments() -> None:
    p = model.Params()
    mu, cov = model.loss_moments(p)
    rng = np.random.default_rng(11)
    n = 400000
    z = rng.standard_normal(n)
    loss = (rng.random((n, 10)) < model.conditional_pd(p, z)).astype(float) * model.conditional_lgd(p, z)
    assert np.allclose(loss.mean(axis=0), mu, rtol=0.03)
    assert np.allclose(loss.var(axis=0, ddof=1), np.diag(cov), rtol=0.08)
    c = np.cov(loss.T)
    off = ~np.eye(10, dtype=bool)
    assert np.allclose(c[off], cov[off], rtol=0.15, atol=1e-6)
    # LGDs are higher in the bad states
    bad = z < model.norm.ppf(0.1)
    assert np.all(loss[bad].mean(axis=0) > 2.0 * loss.mean(axis=0))


def test_the_model_book_shuns_cycle_sensitive_lgds() -> None:
    p = model.Params()
    w = model.optimal_weights(p)
    wb = np.full(10, 0.1)
    b = model.sensitivities(p)
    rho = float(p.correlation)
    sys_exposure = lambda v: float(v @ (b * np.sqrt(rho) * model.norm.pdf(model.norm.ppf(model.period_pd(p)))))
    assert sys_exposure(w) < sys_exposure(wb)
    assert np.allclose(model.quoted_spreads(p), np.asarray(p.market_lgd) * model.annual_pd(p) * (1.0 + p.risk_premium))
    mu, S = model._moments(p)
    gamma = float(p.risk_aversion)
    objective = lambda v: float(v @ mu - 0.5 * gamma * v @ S @ v)
    assert objective(w) > objective(wb)
''',
        notes="""With clipping at zero and one the closed forms hold only
approximately, which is why the moments are computed by quadrature and the
closed form is used as a test on an unclipped configuration. Periods are
annual so that the default-LGD covariance is the within-year quantity Frye
and Jacobs measure; with monthly periods and an independently redrawn factor
the systematic premium would be overstated.""",
    ),
]
