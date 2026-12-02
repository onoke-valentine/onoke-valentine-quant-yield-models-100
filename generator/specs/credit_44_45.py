"""Credit Derivative Optimization — models 44 and 45."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, MERTON_PD, COPULA_SIM

# --------------------------------------------------------------------------- 44
LIQ_BASE = {
    **BASE,
    **CREDIT,
    "coupon_rate": (5.0, 4.0, 5.0, 6.0, 4.0, 5.0, 4.0, 4.0, 4.0, 4.0),
    "payout_ratio": (4.0, 4.0, 4.5, 3.3, 4.2, 2.6, 1.9, 2.1, 2.0, 2.3),
    "cash_buffer": (0.08, 0.08, 0.08, 0.08, 0.10, 0.07, 0.06, 0.06, 0.06, 0.06),
    "cashflow_vol": 0.02,
    "debt_maturity": 2.0,
    "liq_paths": 40000,
    "liq_seed": 11,
    "risk_premium": 0.50,
    "correlation": 0.18,
    "mtm_vol": 0.03,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
LIQ_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("spreads", "asset_vols", "leverage", "asset_drift", "lgd", "correlation", "mtm_vol")},
    "coupon_rate": "Annual coupon rate on each obligor's debt, in percent of face value.",
    "horizon": "Horizon of the Merton default probability, in years.",
    "payout_ratio": "Cash the firm generates each year from its assets, in percent of asset value.",
    "cash_buffer": "Cash reserve of each obligor at the start, as a fraction of asset value.",
    "cashflow_vol": "Annual volatility of the firm's cash flow, as a fraction of asset value.",
    "debt_maturity": "Maturity of the debt, in years.",
    "liq_paths": "Monte-Carlo paths of the liquidity model per obligor.",
    "liq_seed": "Random seed of the liquidity model.",
    "risk_premium": "Risk premium the market adds to the Merton expected loss of every name.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per obligor.",
}

# --------------------------------------------------------------------------- 45
PCA_BASE = {
    **BASE,
    **CREDIT,
    "factor_loadings": (1.25, 1.15, 1.05, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65),
    "factor_vol": 0.40,
    "idio_vol": 0.04,
    "durations": (4.5, 4.2, 4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6),
    "index_duration": 3.5,
    "index_cap": 4.0,
    "mean_reversion": 0.50,
    "market_pd_multiple": (1.70, 0.60, 1.40, 0.70, 0.80, 1.60, 0.70, 1.50, 1.30, 0.90),
    "risk_premium": 0.50,
    "history_months": 120,
    "history_seed": 99,
    "correlation": 0.18,
    "risk_aversion": 3.0,
    "max_weight": 0.35,
}
PCA_BASE.pop("mtm_vol", None)                                                # mark-to-market noise is the factor model itself here
PCA_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("spreads", "asset_vols", "leverage", "asset_drift", "lgd", "correlation")},
    "horizon": "Horizon of the Merton default probability, in years.",
    "factor_loadings": "Loading of each name's relative spread change on the common credit level factor.",
    "factor_vol": "Annual volatility of the common credit level factor (relative spread change).",
    "idio_vol": "Annual volatility of each name's idiosyncratic relative spread change.",
    "durations": "Spread duration of each name's bond.",
    "index_duration": "Spread duration of the credit index used as the hedge instrument.",
    "index_cap": "Position cap on the index hedge (the names are capped by max_weight).",
    "mean_reversion": "Speed at which a spread reverts to its quoted level, per year.",
    "market_pd_multiple": "Ratio of the market's estimate of each name's default probability to the model's (above 1 = quoted too wide, cheap).",
    "risk_premium": "Risk premium embedded in every quoted spread over the market's expected loss.",
    "history_months": "Length of the simulated spread history the PCA is estimated on.",
    "history_seed": "Random seed of the simulated spread history.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Position cap per name (long = owning the bond, short = buying protection).",
}

SPECS = [
    dict(
        index=44,
        family="credit",
        slug="liquidity-driven-coupon-default",
        title="Liquidity-Driven Coupon Default",
        summary="""Prices default risk on the ten-name universe with a liquidity-based
structural model in the spirit of Kim, Ramaswamy and Sundaresan: every
firm pays the coupon on its debt out of a cash buffer that its assets
replenish with a noisy cash flow, and it defaults the moment the buffer is
exhausted, even though its assets still exceed its debt; at maturity only
the asset value plus whatever buffer is left is available to repay the
face value. The model computes each name's default probability by
simulating the asset value and the buffer jointly; the market quotes every
name from the Merton distance to default, which ignores the liquidity
channel altogether. Firms with a coupon burden above their cash
generation and a thin buffer are far riskier than their distance to
default suggests, while cash-generative firms with large reserves are
safer, so the long-only mean-variance book underweights the former and
overweights the latter; the benchmark is the equal-weighted book on
identical Gaussian-copula scenarios.""",
        math=r"""
**The firm.** Asset value $V_t$ follows geometric Brownian motion with drift $\mu$ and
volatility $\sigma$; the debt has face value $F$, coupon rate $c$ and matures at $T$.
Each year the assets generate cash $\delta V_t$ and the coupon costs $cF$, both as a
fraction of the initial asset value; the cash buffer $B_t$ evolves as
$dB_t = (\delta V_t - cF)\,dt + \sigma_c\,dW^c_t$ from $B_0$, with $\sigma_c$ the
volatility of the cash flow. The firm defaults the first time $B_t$ hits zero: it
cannot pay the coupon although $V_t > F$. At maturity it repays $F$ out of $V_T + B_T$
and defaults if that falls short.

**Default probability.** The probability $P_k = \mathbb{P}[\tau_k \le T]$ is computed by
simulating the pair $(V_t, B_t)$ monthly and is converted to a constant hazard
$\lambda_k = -\ln(1 - P_k)/T$. With $\delta = c = B_0 = 0$ the buffer stays at zero, the
liquidity channel is switched off and the model collapses to the Merton probability
$\Phi(-b)$, $b = (\ln(1/F) + (\mu - \sigma^2/2)T)/(\sigma\sqrt T)$. The coupon burden
$\delta - cF$ is the drift of the buffer: a negative drift makes exhaustion a matter of
time, a positive one lets the reserve grow and protects the maturity repayment too.

**Pricing.** The market pays $s_k = \delta_{lgd}\, P^{Merton}_k (1+\pi)$ per year with the
Merton probability of the same maturity; the model's expected loss uses $P_k$. Names with
$P_k/P^{Merton}_k < 1+\pi$ are cheap to the model, names above it are rich.

**Allocation.** Long-only mean-variance on the per-name expected excess return with the
one-factor Gaussian-copula covariance of the defaults and mark-to-market noise; the
benchmark is the equal-weighted book.
""",
        defaults=LIQ_BASE,
        params_doc=LIQ_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("cashflow_vol", [0.01, 0.02, 0.03, 0.05]),
        code=MV_LONG_ONLY + MERTON_PD + COPULA_SIM + r'''
_PD_CACHE: dict = {}


def merton_default_probability(p, k):
    """Merton probability that the asset value is below face at maturity, the market's pricing model."""
    sigma, face = float(p.asset_vols[k]), float(p.leverage[k])
    mu = float(p.asset_drift)
    T = float(p.debt_maturity)
    b = (np.log(1.0 / face) + (mu - 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return float(norm.cdf(-b))


def liquidity_default_probability(p, k):
    """Probability that obligor k exhausts its cash buffer before maturity or cannot repay face at maturity.

    Returns the total probability and the share of it attributable to the liquidity event.
    """
    n, T, h = int(p.liq_paths), float(p.debt_maturity), 1.0 / 12.0
    steps = max(1, int(round(T / h)))
    sigma, face = float(p.asset_vols[k]), float(p.leverage[k])
    mu = float(p.asset_drift)
    delta, coupon, buf0, cf = (float(p.payout_ratio[k]) / 100.0, float(p.coupon_rate[k]) / 100.0,
                               float(p.cash_buffer[k]), float(p.cashflow_vol))
    rng = np.random.default_rng(int(p.liq_seed) + k)
    ln_v = np.zeros(n)
    buf = np.full(n, buf0)
    alive = np.ones(n, dtype=bool)
    illiquid = np.zeros(n, dtype=bool)
    for _ in range(steps):
        ln_v += (mu - 0.5 * sigma ** 2) * h + sigma * np.sqrt(h) * rng.standard_normal(n)
        cash = delta * np.exp(ln_v) - coupon * face                          # cash generation minus coupon
        buf = buf + cash * h + cf * np.sqrt(h) * rng.standard_normal(n)
        hit = alive & (buf < 0.0)
        illiquid |= hit
        alive &= ~hit
    insolvent = alive & (np.exp(ln_v) + np.maximum(buf, 0.0) < face)
    return float((illiquid | insolvent).mean()), float(illiquid.mean())


def _pd_key(p):
    return (tuple(map(float, p.asset_vols)), tuple(map(float, p.leverage)), tuple(map(float, p.coupon_rate)),
            tuple(map(float, p.payout_ratio)), tuple(map(float, p.cash_buffer)), float(p.cashflow_vol),
            float(p.debt_maturity), float(p.asset_drift), int(p.liq_paths), int(p.liq_seed))


def default_probabilities(p):
    """Liquidity-model and Merton default probabilities over the debt's life (cached), and the illiquid share."""
    key = _pd_key(p)
    if key not in _PD_CACHE:
        K = len(p.asset_vols)
        liq = np.array([liquidity_default_probability(p, k) for k in range(K)])
        _PD_CACHE[key] = (liq[:, 0], np.array([merton_default_probability(p, k) for k in range(K)]), liq[:, 1])
    return _PD_CACHE[key]


def liquidity_hazard(p):
    """Constant hazard that reproduces the liquidity-model default probability over the debt's life."""
    pd = np.clip(default_probabilities(p)[0], 1e-12, 0.999)
    return -np.log1p(-pd) / float(p.debt_maturity)


def merton_hazard(p):
    """Constant hazard that reproduces the Merton default probability over the debt's life."""
    pd = np.clip(default_probabilities(p)[1], 1e-12, 0.999)
    return -np.log1p(-pd) / float(p.debt_maturity)


def _period_pd(p):
    """Per-period default probability under the liquidity-model hazard."""
    return -np.expm1(-liquidity_hazard(p) / float(p.ppy))


def quoted_spreads(p):
    """Market quotes: LGD times the Merton annual default probability, times a flat premium."""
    return float(p.lgd) * (-np.expm1(-merton_hazard(p))) * (1.0 + float(p.risk_premium))


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under the liquidity-model hazards."""
    s = quoted_spreads(p)
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    pd = _period_pd(p)
    mu = s * h - pd * lgd
    v = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2) + (float(p.mtm_vol) ** 2) * h * np.eye(v.size)
    return mu, S


def simulate(p, rng):
    """Gaussian-copula simulation of liquidity-driven defaults; model vs equal weight."""
    spread = quoted_spreads(p)
    lgd, h = float(p.lgd), 1.0 / float(p.ppy)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * float(p.mtm_vol) * np.sqrt(h)
    liq, merton, illiq = default_probabilities(p)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "liquidity_PD_weighted": float(w @ liq),
            "merton_PD_weighted": float(w @ merton),
            "pd_ratio_weighted": float(w @ (liq / merton)),
            "illiquid_share_weighted": float(w @ illiq),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_no_coupons_collapse_to_merton_and_the_buffer_and_coupon_bind() -> None:
    p = model.Params()
    K = len(p.asset_vols)
    flat = model.Params(**{**model.DEFAULTS, "coupon_rate": (0.0,) * K, "payout_ratio": (0.0,) * K, "cash_buffer": (0.0,) * K, "cashflow_vol": 0.0})
    liq0, merton0, ill0 = model.default_probabilities(flat)
    assert np.all(ill0 == 0.0)
    assert np.allclose(liq0, merton0, rtol=0.04, atol=2e-3)
    liq, merton, illiq = model.default_probabilities(p)
    carry = np.asarray(p.payout_ratio) / 100.0 - np.asarray(p.coupon_rate) / 100.0 * np.asarray(p.leverage)
    ratio = liq / merton
    assert np.median(ratio[carry < 0]) > 1.15 and np.all(illiq[carry < 0] > 0.02)   # the coupon burden adds default risk
    assert np.median(ratio[carry > 0]) < 1.0 and np.max(illiq[carry > 0]) < 0.01   # the reserve protects the repayment
    assert ratio.max() > 3.0 * ratio.min()                                    # ...but the cross-section is wide
    # a larger reserve and a smaller coupon both lower the probability; the liquidity model is monotone
    richer = model.Params(**{**model.DEFAULTS, "cash_buffer": tuple(2.0 * b for b in p.cash_buffer)})
    assert np.all(model.default_probabilities(richer)[0] <= liq + 0.01)
    heavier = model.Params(**{**model.DEFAULTS, "coupon_rate": tuple(c + 2.0 for c in p.coupon_rate)})
    assert np.all(model.default_probabilities(heavier)[0] >= liq - 0.01)
    assert np.median(model.default_probabilities(heavier)[0] / liq) > 1.02


def test_the_simulation_reproduces_the_liquidity_default_probabilities() -> None:
    p = model.Params()
    K = len(p.asset_vols)
    pd = model._period_pd(p)
    assert np.allclose(pd, -np.expm1(-model.liquidity_hazard(p) / p.ppy))
    rng = np.random.default_rng(3)
    losses = model._copula_losses(p, rng, pd, float(p.lgd), {"bench": np.full(K, 1.0 / K)}, 60000, 1)
    assert abs(losses["bench"].mean() - float(pd.mean() * p.lgd)) < 0.06 * float(pd.mean() * p.lgd)
    w = model.optimal_weights(p)
    ratio = model.default_probabilities(p)[0] / model.default_probabilities(p)[1]
    cheap = ratio < 1.0 + p.risk_premium
    assert np.all(w[~cheap] <= w[cheap].max() + 1e-9)                         # the book avoids the rich names
    mu, S = model._moments(p)
    assert float(w @ mu) >= float(np.full(K, 1.0 / K) @ mu) - 1e-12
''',
        notes="""The liquidity model is simulated monthly with a fixed number of paths
per obligor and cached per parameter set, so the hazard rates are
deterministic for a given configuration. With no coupon, no payout and no
reserve the buffer stays at zero and only the maturity test remains,
which is the Merton probability.""",
    ),
    dict(
        index=45,
        family="credit",
        slug="pca-hedged-credit-carry",
        title="PCA-Hedged Credit Carry",
        summary="""Runs a long/short credit carry book on the ten-name universe and
hedges it against the principal component of spread changes. The market
quotes every name at its expected loss times a risk premium times a
name-specific multiple of the model's default probability, so some names
pay more than their default risk warrants and others less; the relative
change of every spread is a common credit level factor with a
name-specific loading plus idiosyncratic noise, and the model estimates
the loadings and the explained variance of the first principal component
from a simulated history of monthly spread changes. The mean-variance
book owns the names quoted too wide, buys protection on the names quoted
too tight, and shorts the credit index by the amount that cancels the
book's exposure to the estimated level factor, so it keeps the carry
differential of the relative-value tilt while shedding the systematic
spread risk that an equal-weighted long-only carry book bears in full;
the benchmark is that equal-weighted book on identical scenarios.""",
        math=r"""
**Spread dynamics.** Name $k$'s quoted spread is $s_k = \delta\,P_k\,(1+\pi)\,m_k$, with $P_k$ the
Merton one-year default probability, $\pi$ the market's risk premium and $m_k$ the
multiple by which the market's estimate of the name's default probability differs from
the model's. The spread changes as
$\Delta s_{k,t} = s_{k,t}\,(\beta_k\,\Delta x_t + \sigma_\varepsilon\,\varepsilon_{k,t}) + \kappa\,(s_k - s_{k,t})\,h$,
where $\Delta x_t$ is the common credit level factor (variance $\sigma_x^2 h$),
$\varepsilon_{k,t}$ idiosyncratic noise, $h = 1/\text{ppy}$ and $\kappa$ keeps the
spread near its quoted level.

**Principal component.** On a history of $M$ monthly relative changes
$R_{k,m} = \Delta s_{k,m}/s_{k,m} = \beta_k \Delta x_m + \sigma_\varepsilon \varepsilon_{k,m}$ the
covariance is $\sigma_x^2 \beta\beta^\top + \sigma_\varepsilon^2 I$, whose first
eigenvector is proportional to $\beta$ and explains a share
$\sigma_x^2|\beta|^2/(\sigma_x^2|\beta|^2 + K\sigma_\varepsilon^2)$ of the variance. The model
estimates $\hat\beta$ as that eigenvector from the simulated history, sign-normalised and
scaled so that its average loading is one; the credit index has relative loading one, so
its sensitivity $D_I s_I$ is directly comparable with the names' $D_k s_k \hat\beta_k$.

**Returns.** Over a period the bond earns the carry $s_{k,t} h$, is marked to market by
$-D_k \Delta s_{k,t}$ with spread duration $D_k$, and loses $\delta$ on default, whose
probability comes from the Merton distance to default under a Gaussian copula. The
expected period return is $\mu_k = (s_k - \delta P_k)h = \delta P_k\big((1+\pi)m_k - 1\big)h$,
positive for names quoted above their default risk and negative below.

**Allocation.** Mean-variance over the ten names and a credit index that carries the
level factor alone (unit relative loading, duration $D_I$, spread $s_I$ equal to the
average quoted spread, no excess carry), $\max_w w^\top\mu - \tfrac{\gamma}{2} w^\top \Sigma w$
subject to dollar neutrality of the name legs $\sum_k w_k = 0$ (the long and short
notionals are matched, so the book is a relative-value bet rather than a levered long)
and the factor-neutrality constraint $\sum_k w_k D_k s_k \hat\beta_k + w_I D_I s_I = 0$:
the names hold the relative-value tilt (long the names quoted too wide, short those
quoted too tight) and the index position absorbs their factor exposure. $\Sigma$ stacks
the factor and idiosyncratic mark-to-market risk with the one-factor default covariance.
The benchmark is the equal-weighted long-only book of the names, which bears the full
factor exposure.
""",
        defaults=PCA_BASE,
        params_doc=PCA_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="hedged",
        risk_test=True,
        sweep=("factor_vol", [0.15, 0.25, 0.40, 0.60]),
        code=MERTON_PD + COPULA_SIM + r'''
_WEIGHT_CACHE: dict = {}


def spread_inputs(p):
    """Quoted spreads (decimal, the market quote), durations and the period length."""
    pd_annual = -np.expm1(-_hazard(p))
    s = float(p.lgd) * pd_annual * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)
    return s, np.asarray(p.durations, dtype=float), 1.0 / float(p.ppy)


def cheapness(p):
    """Carry of every name net of the model's expected loss, per year."""
    s, _, _ = spread_inputs(p)
    return s - float(p.lgd) * (-np.expm1(-_hazard(p)))


def true_loadings(p):
    """Relative sensitivity of each name's spread to the level factor."""
    return np.asarray(p.factor_loadings, dtype=float)


def spread_history(p):
    """Simulated history of monthly relative spread changes under the true factor model.

    Returns an ``(M, K)`` array with rows dS/S = beta * dx + sigma_eps * eps, drawn with
    a seed that does not depend on ``seed`` so the estimated loadings are the same in
    every simulation.
    """
    rng = np.random.default_rng(int(p.history_seed))
    M = int(p.history_months)
    loadings = true_loadings(p)
    x = rng.standard_normal((M, 1)) * float(p.factor_vol)
    e = rng.standard_normal((M, loadings.size)) * float(p.idio_vol)
    return loadings[None, :] * x + e


def pca_loadings(p):
    """First principal component of the spread-change history and the variance it explains.

    Returns ``(beta_hat, share)`` with ``beta_hat`` the first eigenvector of the sample
    covariance, sign-normalised and scaled so that the average loading is one (the credit
    index has a relative loading of one), and ``share`` its fraction of the total variance.
    """
    R = spread_history(p)
    cov = np.cov(R, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    beta = evecs[:, -1]
    if beta.sum() < 0:
        beta = -beta
    beta = beta / beta.mean()                                                   # average loading one: the index has relative loading 1
    share = float(evals[-1] / evals.sum())
    return beta, share


def index_sensitivity(p):
    """Mark-to-market sensitivity of the credit index to the level factor: duration x average quoted spread."""
    s, _, _ = spread_inputs(p)
    return float(p.index_duration) * float(np.mean(s))


def factor_sensitivity(p):
    """Factor sensitivity of every instrument: the names through their estimated loadings, then the index."""
    s, d, _ = spread_inputs(p)
    beta, _ = pca_loadings(p)
    return np.append(d * s * beta, index_sensitivity(p))


def _moments(p):
    """Per-period expected return and covariance of the names plus the index under the factor model."""
    s, d, h = spread_inputs(p)
    pd = _period_pd(p)
    lgd = float(p.lgd)
    K = s.size
    mu = np.append(s * h - lgd * pd, 0.0)                                    # carry net of the expected default loss; the index carries none
    fac = factor_sensitivity(p) * float(p.factor_vol)
    S = h * np.outer(fac, fac)
    S[:K, :K] += h * np.diag((d * s * float(p.idio_vol)) ** 2)                    # idiosyncratic mtm: var ~ h
    v = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S[:K, :K] += rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2)
    return mu, S


def optimal_weights(p):
    """Mean-variance weights over the names and the index: dollar-neutral names, zero factor exposure.

    max_w  w'mu - (gamma/2) w'Sigma w  subject to sum_k w_k = 0 (the long and short name legs are matched
    in notional), w'sens = 0 (no exposure to the estimated level factor, with the index absorbing it),
    |w_k| <= max_weight for the names and |w_I| <= index_cap for the index. A positive name weight owns
    the bond, a negative one buys protection. Solved with SLSQP from a feasible start.
    """
    key = (float(p.risk_aversion), float(p.max_weight), float(p.index_cap), float(p.factor_vol), float(p.idio_vol),
           float(p.mean_reversion), float(p.risk_premium), int(p.history_months), int(p.history_seed))
    if key in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[key]
    mu, S = _moments(p)
    sens = factor_sensitivity(p)
    K = mu.size
    gamma = float(p.risk_aversion)
    cap, icap = float(p.max_weight), float(p.index_cap)
    A = np.vstack([sens, np.append(np.ones(K - 1), 0.0)])
    b = np.zeros(2)
    base = np.append(np.r_[np.full(K // 2, 0.1), np.full(K - 1 - K // 2, -0.1)], 0.0)
    w0 = base + np.linalg.pinv(A) @ (b - A @ base)
    bounds = [(-cap, cap)] * (K - 1) + [(-icap, icap)]

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * (w @ S @ w))

    def grad(w):
        return -(mu - gamma * (S @ w))

    res = minimize(
        neg_utility,
        np.clip(w0, [-bd[0] for bd in bounds], [bd[1] for bd in bounds]),
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: A @ w - b, "jac": lambda w: A}],
        options={"maxiter": 600, "ftol": 1e-12},
    )
    w = res.x if res.success else np.clip(w0, [-bd[0] for bd in bounds], [bd[1] for bd in bounds])
    w = np.nan_to_num(w, nan=0.0)
    if not np.isfinite(w).all() or abs(w @ A[1]) > 1e-6:
        w = base + np.linalg.pinv(A) @ (b - A @ base)                                   # fall back to the feasible start
    _WEIGHT_CACHE[key] = w
    return w


def simulate(p, rng):
    """Simulate the hedged book and the equal-weighted benchmark on the same scenarios."""
    s, d, h = spread_inputs(p)
    pd = _period_pd(p)
    lgd = float(p.lgd)
    w = optimal_weights(p)
    K = s.size
    w_names, w_index = w[:K], float(w[K])
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w_names, "bench": wb}, n, T)
    beta, share = pca_loadings(p)
    sx, se, kappa = float(p.factor_vol), float(p.idio_vol), float(p.mean_reversion)
    loadings = true_loadings(p)
    index_mtm = index_sensitivity(p)                                         # per unit of relative factor move
    spread = np.tile(s, (n, 1))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        x = rng.standard_normal(n) * sx * np.sqrt(h)
        e = rng.standard_normal((n, K)) * se * np.sqrt(h)
        ds = spread * (loadings[None, :] * x[:, None] + e) + kappa * (s[None, :] - spread) * h
        mtm = ds * d[None, :]
        r[t] = (spread @ w_names) * h - mtm @ w_names - losses["model"][t] - w_index * index_mtm * x
        rb[t] = (spread @ wb) * h - mtm @ wb - losses["bench"][t]
        spread = spread + ds
    sens = factor_sensitivity(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "pc1_variance_share": share,
            "loading_cosine": float(abs(beta @ loadings) / (np.linalg.norm(beta) * np.linalg.norm(loadings))),
            "loading_scale": float(beta.mean() / loadings.mean()),
            "factor_exposure_model": float(w @ sens),
            "factor_exposure_bench": float(np.append(wb, 0.0) @ sens),
            "index_hedge_weight": w_index,
            "carry_net_of_EL": float(w_names @ cheapness(p)),
            "gross_name_exposure": float(np.abs(w_names).sum()),
        },
    )
''',
        extra_tests=r"""
def test_the_pca_recovers_the_level_factor() -> None:
    p = model.Params(**{**model.DEFAULTS, "history_months": 240})
    beta, share = model.pca_loadings(p)
    true = np.asarray(p.factor_loadings)
    cosine = float(abs(beta @ true) / (np.linalg.norm(beta) * np.linalg.norm(true)))
    assert cosine > 0.97
    assert abs(float(beta.mean()) - 1.0) < 1e-9 and float(np.abs(beta / true - beta.mean() / true.mean()).max()) < 0.15
    K = true.size
    expected = float(p.factor_vol) ** 2 * float(true @ true) / (float(p.factor_vol) ** 2 * float(true @ true) + K * float(p.idio_vol) ** 2)
    assert abs(share - expected) < 0.08


def test_the_book_is_factor_neutral_and_captures_the_relative_value_tilt() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    K = len(p.market_pd_multiple)
    assert abs(float(w[:-1].sum())) < 1e-6                                    # dollar-neutral name legs
    assert w[-1] < 0.0                                                        # the index is the hedge, sold short
    assert abs(w[-1]) <= p.index_cap + 1e-9 and np.all(np.abs(w[:-1]) <= p.max_weight + 1e-9)
    sens = model.factor_sensitivity(p)
    assert abs(float(w @ sens)) < 1e-6 * float(np.abs(sens).sum())            # zero exposure to the estimated factor
    mu, S = model._moments(p)
    assert float(w @ mu) > 0.0
    cheap = np.asarray(p.market_pd_multiple) > 1.0
    assert float(w[:-1][cheap].mean()) > 0.0 > float(w[:-1][~cheap].mean())   # long the cheap names, short the rich ones
    assert float(w[:-1] @ model.cheapness(p)) > 0.0                            # the book earns a positive carry net of expected loss
    # the hedge pays: the same name positions without the index leg carry the same expected return
    # with materially more risk, and the gain grows with the factor volatility
    mu, S = model._moments(p)
    same = w.copy()
    same[-1] = 0.0
    assert float(w @ mu) > float(same @ mu) - 1e-12
    assert float(np.sqrt(w @ S @ w)) < 0.8 * float(np.sqrt(same @ S @ same))
    wide = model.Params(**{**model.DEFAULTS, "factor_vol": 0.60})
    w2 = model.optimal_weights(wide)
    mu2, S2 = model._moments(wide)
    same2 = w2.copy()
    same2[-1] = 0.0
    assert float(np.sqrt(w2 @ S2 @ w2)) < 0.6 * float(np.sqrt(same2 @ S2 @ same2))


def test_the_simulation_reproduces_the_model_moments() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_paths": 40000, "T": 1})
    out = model.simulate(params, np.random.default_rng(2))
    mu, S = model._moments(params)
    assert abs(float(out.r.mean()) - float(out.w @ mu)) < 4.0 * float(np.sqrt(out.w @ S @ out.w) / np.sqrt(params.n_paths))


def test_the_hedge_removes_the_factor_but_leaves_the_default_risk() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    mu, S = model._moments(p)
    K = len(p.market_pd_multiple)
    s, d, _ = model.spread_inputs(p)
    pd = model._period_pd(p)
    v = float(p.lgd) * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    D = rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2)
    default_var = float(w[:K] @ D @ w[:K])
    assert default_var > 0.5 * float(w @ S @ w)                                # default risk is the residual the index cannot hedge
    assert float(w[-1]) < 0.0 and float(w[:K] @ (d * s)) * float(np.mean(model.pca_loadings(p)[0])) > 0.0
""",
        notes="""The market's error about each name's default probability is a persistent
multiple, so the carry differential between cheap and rich names is a
first-order effect that survives the factor hedge. The loadings are
estimated on a history simulated with a fixed seed, independent of the
simulation seed, so every run uses the same estimated factor. The hedge
instrument is a credit index that carries the level factor and no excess
return; its position is bounded by ``index_cap`` and is reported in the
simulation output. The benchmark is the equal-weighted long-only book on
the same default and spread scenarios.""",
    ),
]
