"""Credit Derivative Optimization — models 21 to 25."""
from __future__ import annotations

from _common import BASE, BASE_DOC, MV_LONG_ONLY

# --------------------------------------------------------------------------- 21
VASICEK_BASE = {
    **BASE,
    "ppy": 1,
    "T": 5,
    "pool_pd": (0.045, 0.012),
    "pool_lgd": (0.55, 0.50),
    "pool_correlation": (0.20, 0.08),
    "tranche_pool": (0, 0, 0, 1, 1, 1),
    "tranche_attach": (0.03, 0.07, 0.15, 0.01, 0.03, 0.07),
    "tranche_detach": (0.07, 0.15, 0.30, 0.03, 0.07, 0.15),
    "tranche_spreads": (10.50, 4.20, 0.90, 3.80, 0.75, 0.18),
    "factor_correlation": 0.45,
    "mtm_vol": 0.01,
    "risk_aversion": 6.0,
    "max_weight": 0.5,
}
VASICEK_DOC = {
    **BASE_DOC,
    "pool_pd": "Annual default probability of the obligors of each pool (high-yield, investment-grade).",
    "pool_lgd": "Loss given default of each pool.",
    "pool_correlation": "Vasicek asset correlation of each pool.",
    "tranche_pool": "Pool each tranche is issued on.",
    "tranche_attach": "Attachment point of each tranche, as a fraction of the pool notional.",
    "tranche_detach": "Detachment point of each tranche, as a fraction of the pool notional.",
    "tranche_spreads": "Quoted running spread of each tranche, in percent of tranche notional per year.",
    "factor_correlation": "Correlation between the two pool factors.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per tranche.",
}

# --------------------------------------------------------------------------- 22
CRP_BASE = {
    **BASE,
    "ppy": 1,
    "T": 5,
    "band_default_counts": (
        (6.0, 3.0, 1.5, 0.6, 0.3),
        (3.5, 2.0, 0.9, 0.4, 0.2),
        (2.5, 1.3, 0.6, 0.25, 0.1),
        (1.6, 0.8, 0.3, 0.12, 0.05),
        (1.0, 0.5, 0.2, 0.08, 0.03),
        (0.7, 0.3, 0.1, 0.04, 0.01),
    ),
    "base_loss": 0.002,
    "sector_rate_vol": (0.50, 0.60, 0.45, 0.40, 0.35, 0.30),
    "sector_correlation": 0.30,
    "sector_premiums": (6.22, 2.74, 3.80, 1.07, 1.27, 0.48),
    "mtm_vol": 0.005,
    "risk_aversion": 6.0,
    "max_weight": 0.4,
}
CRP_DOC = {
    **BASE_DOC,
    "band_default_counts": "Expected number of defaults per year in each exposure band (band b loses b * base_loss), per sector.",
    "base_loss": "Loss of one unit of the exposure band, as a fraction of the sector notional.",
    "sector_rate_vol": "Volatility of the gamma-distributed default-rate factor of each sector.",
    "sector_correlation": "Correlation of the sector default-rate factors (Gaussian copula on the rates).",
    "sector_premiums": "Quoted running premium of each sector, in percent of notional per year.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per sector.",
}

# --------------------------------------------------------------------------- 23
CPV_BASE = {
    **BASE,
    "ppy": 1,
    "T": 5,
    "rating_pd": (0.0005, 0.0010, 0.0025, 0.0060, 0.0120, 0.0280, 0.0650, 0.1200),
    "rating_sensitivity": (0.35, 0.45, 0.60, 0.85, 1.10, 1.50, 2.10, 2.80),
    "rating_spreads": (0.42, 0.70, 1.25, 2.30, 3.60, 6.50, 12.50, 21.00),
    "lgd": 0.55,
    "macro_state": -0.6,
    "macro_persistence": 0.85,
    "mtm_vol": 0.005,
    "risk_aversion": 6.0,
    "max_weight": 0.3,
}
CPV_DOC = {
    **BASE_DOC,
    "rating_pd": "Long-run (unconditional) annual default probability of each rating bucket, from AAA to junk.",
    "rating_sensitivity": "Slope of the logit default probability with respect to the macro index.",
    "rating_spreads": "Quoted running spread of each rating bucket, in percent per year.",
    "lgd": "Loss given default.",
    "macro_state": "Current value of the standardised macro index (negative = downturn).",
    "macro_persistence": "Autoregressive coefficient of the macro index.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per rating bucket.",
}

# --------------------------------------------------------------------------- 24
FTD_BASE = {
    **BASE,
    "ppy": 1,
    "T": 3,
    "obligor_spreads": (3.20, 1.45, 6.80, 2.10, 9.40, 0.95, 4.60, 1.80, 7.50, 2.60),
    "lgd": 0.55,
    "correlation": 0.25,
    "baskets": ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (0, 2, 4, 6, 8), (1, 3, 5, 7, 9), (0, 1, 5, 6, 7), (2, 3, 4, 8, 9)),
    "premium_multiple": (1.30, 0.90, 1.60, 0.85, 1.45, 1.00),
    "mtm_vol": 0.005,
    "risk_aversion": 8.0,
    "max_weight": 0.4,
}
FTD_DOC = {
    **BASE_DOC,
    "obligor_spreads": "CDS spread of each obligor, in percent.",
    "lgd": "Loss given default paid on the first default.",
    "correlation": "Asset correlation of the Gaussian copula linking the obligors.",
    "baskets": "Obligors (indices) of each first-to-default basket.",
    "premium_multiple": "Quoted premium of each basket as a multiple of its model fair premium.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per basket.",
}

# --------------------------------------------------------------------------- 25
BASIS_BASE = {
    **BASE,
    "basis_now": (1.20, -0.80, 1.60, -0.35, 2.10, -1.40, 0.90, 1.50, -0.60, 1.80),
    "basis_mean": (0.15, 0.20, 0.10, 0.25, 0.05, 0.15, 0.20, 0.10, 0.25, 0.15),
    "basis_kappa": (1.8, 2.6, 1.5, 3.2, 2.0, 3.0, 2.4, 1.6, 3.6, 2.2),
    "basis_vol": (0.42, 0.55, 0.38, 0.62, 0.48, 0.35, 0.50, 0.44, 0.58, 0.40),
    "basis_duration": (4.0, 5.5, 3.5, 6.0, 4.5, 3.0, 5.0, 3.8, 6.5, 4.2),
    "cds_spreads": (2.80, 1.10, 5.50, 1.60, 7.90, 0.80, 3.90, 1.40, 6.40, 2.20),
    "lgd": 0.45,
    "hedge_residual": 0.08,
    "correlation": 0.30,
    "mtm_vol": 0.004,
    "risk_aversion": 8.0,
    "max_weight": 0.3,
    "T": 36,
}
BASIS_DOC = {
    **BASE_DOC,
    "basis_now": "Current CDS-cash basis of each name (asset-swap spread minus CDS spread), in percent.",
    "basis_mean": "Long-run level of each basis, in percent.",
    "basis_kappa": "Mean-reversion speed of each basis, per year.",
    "basis_vol": "Volatility of each basis, in percent per square-root year.",
    "basis_duration": "Spread duration scaling the mark-to-market of the basis position.",
    "cds_spreads": "CDS spread of each name, in percent (drives the residual default risk).",
    "lgd": "Loss given default of the cash bond.",
    "hedge_residual": "Fraction of the loss given default that the CDS hedge does not cover.",
    "correlation": "Correlation of the basis innovations across names.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

SPECS = [
    # ------------------------------------------------------------------ 21
    dict(
        index=21,
        family="credit",
        slug="vasicek-pool-synthetic-cdo-tranches",
        title="Vasicek Pool Losses and Synthetic CDO Tranche Allocation",
        summary="""Allocates notional across the tranches of two synthetic collateralised
debt obligations. Each pool's loss fraction follows the Vasicek
large-homogeneous-pool law — conditional on a single systematic factor the
loss is deterministic — so every tranche's expected loss and the whole
tranche covariance matrix are available by Gauss–Hermite quadrature. The
model sells protection on the tranches whose running spread most exceeds the
expected loss per unit of tranche risk.""",
        math=r"""
**Vasicek pool loss.** For a pool with default probability $p$, loss given
default $\delta$ and asset correlation $\rho$, conditional on the systematic
factor $Z \sim N(0,1)$ the fraction of the pool lost at maturity is

$$
L(Z) = \delta\,\Phi\!\left(\frac{\Phi^{-1}(p) + \sqrt{\rho}\,Z}{\sqrt{1-\rho}}\right),
$$

the large-homogeneous-pool limit of the Gaussian copula: the law of large
numbers makes the realised default fraction equal to the conditional default
probability. The two pools' factors are correlated by $\rho_F$.

**Tranche loss.** A tranche attaching at $A$ and detaching at $D$ loses

$$
\ell(Z) = \frac{\big(\min(L(Z), D) - A\big)^+}{D - A},
$$

a fraction of its own notional. Its expected loss $\mathbb E[\ell]$ and the
covariance $\mathrm{Cov}(\ell_i, \ell_j)$ across tranches are evaluated with a
$24 \times 24$ Gauss–Hermite grid on the two factors:

$$
\mathbb E[\ell] = \sum_n \omega_n\,\ell(z_n), \qquad
\Sigma_{ij} = \sum_n \omega_n\,\ell_i(z_n)\ell_j(z_n) - \mathbb E[\ell_i]\,\mathbb E[\ell_j].
$$

**Allocation.** The protection seller of tranche $i$ earns the running spread
$s_i$ and pays $\ell_i$, so the per-period moments are $\mu_i = (s_i - \mathbb E[\ell_i])h$
and $\Sigma h^2$, and the book is allocated by long-only mean-variance. The
simulation draws the two factors every period and realises $\ell(Z)$, so the
expected simulated loss equals the quadrature value.
""",
        defaults=VASICEK_BASE,
        params_doc=VASICEK_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("factor_correlation", [0.10, 0.30, 0.45, 0.70]),
        code=MV_LONG_ONLY + r'''
GH_NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(24)
GH_WEIGHTS = GH_WEIGHTS / np.sqrt(2.0 * np.pi)


def _tranche_arrays(p):
    attach = np.asarray(p.tranche_attach, dtype=float)
    detach = np.asarray(p.tranche_detach, dtype=float)
    pool = np.asarray(p.tranche_pool, dtype=int)
    return attach, detach, pool


def pool_loss(p, j, z):
    """Vasicek large-homogeneous-pool loss fraction of pool j conditional on its factor z."""
    pd = float(p.pool_pd[j])
    rho = float(p.pool_correlation[j])
    lgd = float(p.pool_lgd[j])
    conditional_pd = norm.cdf((norm.ppf(pd) + np.sqrt(rho) * z) / np.sqrt(1.0 - rho))
    return lgd * conditional_pd


def tranche_loss(p, z):
    """Loss fraction of every tranche conditional on the pool factors z, shape (..., K)."""
    attach, detach, pool = _tranche_arrays(p)
    z = np.asarray(z, dtype=float)                                   # (..., n_pools)
    pool_losses = np.stack([pool_loss(p, j, z[..., j]) for j in range(z.shape[-1])], axis=-1)
    L = pool_losses[..., pool]                                       # (..., K)
    return np.clip(np.minimum(L, detach) - attach, 0.0, None) / (detach - attach)


def factor_nodes(p):
    """Gauss–Hermite nodes of the two correlated pool factors and their weights."""
    rf = float(p.factor_correlation)
    za = np.repeat(GH_NODES, GH_NODES.size)
    zb = rf * za + np.sqrt(1.0 - rf ** 2) * np.tile(GH_NODES, GH_NODES.size)
    weights = np.repeat(GH_WEIGHTS, GH_WEIGHTS.size) * np.tile(GH_WEIGHTS, GH_WEIGHTS.size)
    return np.stack([za, zb], axis=1), weights


def tranche_moments(p):
    """Expected loss and covariance of the tranche losses under the Vasicek model."""
    z, weights = factor_nodes(p)
    losses = tranche_loss(p, z)                                      # (N, K)
    mean = weights @ losses
    cov = (losses.T * weights) @ losses - np.outer(mean, mean)
    return mean, 0.5 * (cov + cov.T)


def _moments(p):
    """Per-period moments of the protection-selling tranche book."""
    mean_loss, cov = tranche_moments(p)
    spread = np.asarray(p.tranche_spreads, dtype=float) / 100.0
    h = 1.0 / float(p.ppy)
    mu = (spread - mean_loss) * h
    S = cov * h * h + (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def simulate(p, rng):
    """Simulate the pool factors and the resulting tranche losses every period."""
    w = optimal_weights(p)
    spread = np.asarray(p.tranche_spreads, dtype=float) / 100.0
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(spread.size, 1.0 / spread.size)
    rf = float(p.factor_correlation)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        za = rng.standard_normal(n)
        zb = rf * za + np.sqrt(1.0 - rf ** 2) * rng.standard_normal(n)
        loss = tranche_loss(p, np.stack([za, zb], axis=1))           # (n, K)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t] = (spread[None, :] - loss) @ w + noise
        rb[t] = (spread[None, :] - loss) @ wb + noise
    mean_loss, _ = tranche_moments(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_loss_weighted": float(w @ mean_loss),
            "spread_weighted": float(w @ spread),
            "expected_net_spread_weighted": float(w @ (spread - mean_loss)),
            "junior_tranche_expected_loss": float(mean_loss[np.argmin(np.asarray(p.tranche_attach))]),
        },
    )
''',
        extra_tests=r'''
def test_the_vasicek_loss_matches_the_unconditional_default_probability() -> None:
    p = model.Params()
    z, weights = model.factor_nodes(p)
    for j in range(2):
        mean_loss = weights @ np.array([model.pool_loss(p, j, zi[j]) for zi in z])
        assert abs(mean_loss - float(p.pool_pd[j]) * float(p.pool_lgd[j])) < 1e-10


def test_tranche_losses_are_bounded_and_ordered() -> None:
    p = model.Params()
    z = np.array([[-2.0, -2.0], [0.0, 0.0], [2.0, 2.0]])
    loss = model.tranche_loss(p, z)
    assert np.all(loss >= 0.0) and np.all(loss <= 1.0)
    assert np.all(loss[2] >= loss[1]) and np.all(loss[1] >= loss[0])     # high factor = bad state = large loss


def test_a_more_correlated_pool_has_a_fatter_senior_tranche_tail() -> None:
    base = model.Params()
    senior = 2
    _, cov_base = model.tranche_moments(base)
    wide = model.Params(**{**model.DEFAULTS, "pool_correlation": (0.45, 0.08)})
    _, cov_wide = model.tranche_moments(wide)
    assert np.sqrt(cov_wide[senior, senior]) > np.sqrt(cov_base[senior, senior])


def test_expected_loss_decreases_with_seniority_within_a_pool() -> None:
    p = model.Params()
    mean_loss, _ = model.tranche_moments(p)
    assert mean_loss[0] > mean_loss[1] > mean_loss[2]
    assert mean_loss[3] > mean_loss[4] > mean_loss[5]
''',
        notes="""The pools are homogeneous and large enough for the Vasicek limit to be
exact, so the model has no idiosyncratic risk — all tranche volatility is
systematic. Spreads are quoted running spreads on the tranche notional; an
upfront payment (common for equity tranches) is not modelled.""",
    ),
    # ------------------------------------------------------------------ 22
    dict(
        index=22,
        family="credit",
        slug="creditrisk-plus-panjer-sector-allocation",
        title="CreditRisk+ Sector Losses with the Panjer Recursion",
        summary="""Sizes the protection sold on six credit sectors with the CreditRisk+
actuarial model: defaults are Poisson with gamma-distributed sector default
rates, so each sector's loss is a compound negative-binomial variable whose
whole distribution is recovered with the Panjer recursion. The model reports
the analytic 99% loss of every sector and allocates across sectors by the
premium net of expected loss per unit of unexpected loss.""",
        math=r"""
**Sector loss.** Defaults in sector $k$ are Poisson with a stochastic rate
$\lambda_{kb}\,\Gamma_k$ in exposure band $b$ (band $b$ loses $b\,L_0$), where
$\Gamma_k \sim \mathrm{Gamma}(\alpha_k, 1/\alpha_k)$ has unit mean and
volatility $\sigma_k = \alpha_k^{-1/2}$. With $m_k = \sum_b \lambda_{kb}$ the
sector loss $L_k = L_0 \sum_b b\,N_{kb}$ is a compound negative binomial: the
total number of defaults has mean $m_k$ and variance $m_k + m_k^2/\alpha_k$,
and a default falls in band $b$ with probability $q_b = \lambda_{kb}/m_k$. Its
moments are

$$
\mathbb E[L_k] = L_0 \sum_b b\,\lambda_{kb}, \qquad
\mathrm{Var}[L_k] = L_0^2\Big[\sum_b b^2\lambda_{kb} + \sigma_k^2 \big(\sum_b b\,\lambda_{kb}\big)^2\Big].
$$

**Panjer recursion.** The count distribution satisfies
$\mathbb P(N = n) = (a + b/n)\,\mathbb P(N = n-1)$ with
$a = m/(m+\alpha)$, $b = (\alpha-1)m/(m+\alpha)$, so the loss distribution on
the integer grid (units of $L_0$) obeys

$$
g(0) = \Big(\frac{\alpha}{\alpha + m}\Big)^{\alpha}, \qquad
g(x) = \sum_{d=1}^{B} \Big(a + \frac{b\,d}{x}\Big)\,q_d\,g(x - d),
$$

and the 99% loss is the smallest $x$ with $\sum_{u \le x} g(u) \ge 0.99$.

**Dependence and allocation.** Sector rates are linked by a Gaussian copula
with correlation $\rho$: $\Gamma_k = F_k^{-1}\big(\Phi(\sqrt\rho\, y + \sqrt{1-\rho}\,e_k)\big)$,
$F_k$ the Gamma cdf. The loss covariance is evaluated by a fixed-seed
simulation of the model, the premium $s_k$ is quoted, and the book is
allocated by long-only mean-variance on $\mu_k = (s_k - \mathbb E[L_k])h$.
The simulation draws the sector rates and Poisson counts directly, so the
expected simulated loss equals $\mathbb E[L_k]$.
""",
        defaults=CRP_BASE,
        params_doc=CRP_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import gamma as gamma_dist, norm",
        weights="long_only",
        risk_test=True,
        sweep=("sector_rate_vol", [0.15, 0.30, 0.50, 0.80]),
        code=MV_LONG_ONLY + r'''
def _sector_arrays(p):
    lam = np.asarray(p.band_default_counts, dtype=float)              # (K, B)
    sizes = np.arange(1, lam.shape[1] + 1, dtype=float)                 # band sizes 1..B
    vol = np.broadcast_to(np.asarray(p.sector_rate_vol, dtype=float), (lam.shape[0],)).copy()
    return lam, sizes, vol


def expected_sector_loss(p):
    """Expected loss of every sector as a fraction of its notional."""
    lam, sizes, _ = _sector_arrays(p)
    return float(p.base_loss) * (lam @ sizes)


def sector_loss_moments(p):
    """Expected loss and standard deviation of every sector's annual loss."""
    lam, sizes, vol = _sector_arrays(p)
    L0 = float(p.base_loss)
    mean = L0 * (lam @ sizes)
    var = L0 ** 2 * ((lam @ sizes ** 2) + vol ** 2 * (lam @ sizes) ** 2)
    return mean, np.sqrt(var)


def panjer_loss_distribution(p, sector, max_units=1200):
    """Probability mass function of one sector's loss in units of base_loss, via Panjer."""
    lam, sizes, vol = _sector_arrays(p)
    row = lam[sector]
    m = row.sum()
    alpha = 1.0 / vol[sector] ** 2
    a = m / (m + alpha)
    b = (alpha - 1.0) * m / (m + alpha)
    q = row / m
    g = np.zeros(max_units + 1)
    g[0] = (alpha / (alpha + m)) ** alpha
    for x in range(1, max_units + 1):
        total = 0.0
        for d in range(1, sizes.size + 1):
            if d > x:
                break
            total += (a + b * d / x) * q[d - 1] * g[x - d]
        g[x] = total
    return g


def sector_var99(p, level=0.99):
    """Analytic 99% loss of every sector as a fraction of notional."""
    lam, _, _ = _sector_arrays(p)
    out = np.zeros(lam.shape[0])
    for k in range(out.size):
        g = panjer_loss_distribution(p, k)
        cdf = np.cumsum(g)
        idx = int(np.searchsorted(cdf, level))
        out[k] = float(p.base_loss) * min(idx, g.size - 1)
    return out


def _sector_rate_draws(p, rng, n):
    """Gamma sector default-rate factors linked by a Gaussian copula, shape (n, K)."""
    lam, _, vol = _sector_arrays(p)
    K = lam.shape[0]
    rho = float(p.sector_correlation)
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    alpha = 1.0 / vol ** 2
    uniform = np.clip(norm.cdf(shock), 1e-12, 1.0 - 1e-12)
    return gamma_dist.ppf(uniform, a=alpha[None, :], scale=1.0 / alpha[None, :])


def _sector_loss_draws(p, rng, n):
    """Annual loss of every sector on n scenarios, shape (n, K)."""
    lam, sizes, _ = _sector_arrays(p)
    rates = _sector_rate_draws(p, rng, n)
    counts = rng.poisson(lam[None, :, :] * rates[:, :, None])         # (n, K, B)
    return float(p.base_loss) * (counts @ sizes)


def _loss_covariance(p, n=30000, seed=9001):
    """Covariance of the sector losses under the Gaussian-copula sector rates."""
    losses = _sector_loss_draws(p, np.random.default_rng(seed), n)
    return np.cov(losses, rowvar=False)


def _moments(p):
    """Per-period moments of the sector protection book."""
    mean, _ = sector_loss_moments(p)
    premium = np.asarray(p.sector_premiums, dtype=float) / 100.0
    h = 1.0 / float(p.ppy)
    mu = (premium - mean) * h
    S = _loss_covariance(p) * h * h + (p.mtm_vol ** 2) * h * np.eye(mean.size)
    return mu, S


def simulate(p, rng):
    """Simulate the sector default rates, the Poisson band counts and the sector losses."""
    w = optimal_weights(p)
    premium = np.asarray(p.sector_premiums, dtype=float) / 100.0
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(premium.size, 1.0 / premium.size)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        loss = _sector_loss_draws(p, rng, n)                        # (n, K)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t] = (premium[None, :] - loss) @ w + noise
        rb[t] = (premium[None, :] - loss) @ wb + noise
    mean, sd = sector_loss_moments(p)
    var99 = sector_var99(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_loss_weighted": float(w @ mean),
            "unexpected_loss_weighted": float(w @ sd),
            "var99_weighted": float(w @ var99),
            "coverage_ratio_weighted": float((w @ (np.asarray(p.sector_premiums) / 100.0)) / max(w @ mean, 1e-12)),
        },
    )
''',
        extra_tests=r'''
def test_expected_loss_and_variance_match_the_compound_negative_binomial() -> None:
    p = model.Params(**{**model.DEFAULTS, "sector_correlation": 0.0})
    mean, sd = model.sector_loss_moments(p)
    losses = model._sector_loss_draws(p, np.random.default_rng(11), 200000)
    assert np.allclose(losses.mean(axis=0), mean, rtol=0.03)
    assert np.allclose(losses.std(axis=0), sd, rtol=0.04)


def test_panjer_distribution_sums_to_one_and_matches_the_mean() -> None:
    p = model.Params()
    mean, _ = model.sector_loss_moments(p)
    for k in range(2):
        g = model.panjer_loss_distribution(p, k)
        assert abs(g.sum() - 1.0) < 1e-6
        analytic = float(p.base_loss) * (np.arange(g.size) @ g)
        assert abs(analytic - mean[k]) < 1e-3


def test_the_panjer_var99_exceeds_the_mean_and_grows_with_the_rate_volatility() -> None:
    p = model.Params()
    mean, _ = model.sector_loss_moments(p)
    var99 = model.sector_var99(p)
    assert np.all(var99 > mean)
    calmer = model.sector_var99(model.Params(**{**model.DEFAULTS, "sector_rate_vol": tuple(0.15 for _ in range(6))}))
    assert np.all(var99 >= calmer)
    assert var99.sum() > calmer.sum()


def test_correlated_sector_rates_raise_the_off_diagonal_covariance() -> None:
    indep = model._loss_covariance(model.Params(**{**model.DEFAULTS, "sector_correlation": 0.0}), n=20000)
    corr = model._loss_covariance(model.Params(**{**model.DEFAULTS, "sector_correlation": 0.6}), n=20000)
    off = ~np.eye(indep.shape[0], dtype=bool)
    assert corr[off].mean() > 0.0
    assert indep[off].mean() < corr[off].mean()
''',
        notes="""The Panjer recursion is run on a finite grid of 1200 loss units; the
probability mass beyond the grid is negligible for the calibrated sectors.
Sector dependence enters only through the default-rate factors — individual
defaults remain independent given the rates, as in the original CSFB model.""",
    ),
    # ------------------------------------------------------------------ 23
    dict(
        index=23,
        family="credit",
        slug="creditportfolioview-macro-linked-pd",
        title="CreditPortfolioView: Macro-Linked Default Probabilities",
        summary="""Allocates a bond book across eight rating buckets with Wilson's
CreditPortfolioView model. Each bucket's default probability is a logistic
function of a persistent macro index, so the current macro state and its
autoregressive persistence determine the whole path of conditional default
probabilities. The model tilts towards the buckets whose quoted spread most
exceeds the macro-conditional expected loss, while the benchmark ignores the
macro state entirely.""",
        math=r"""
**Macro index.** The standardised macro index follows an AR(1) process

$$
x_t = \varphi\,x_{t-1} + \sqrt{1-\varphi^2}\,\varepsilon_t, \qquad \varepsilon_t \sim N(0,1),
$$

so that conditional on the current state $x_0$, $x_t \sim N(\varphi^t x_0,\; 1 - \varphi^{2t})$
and the index is stationary with unit variance. Negative values are downturns.

**Conditional default probabilities.** For rating bucket $k$ with long-run
default probability $\bar p_k$ and sensitivity $b_k$,

$$
p_k(x) = \Lambda\big(\ln\tfrac{\bar p_k}{1-\bar p_k} - b_k\,x\big), \qquad \Lambda(u) = \frac{1}{1+e^{-u}},
$$

which reproduces $\bar p_k$ at $x = 0$ and shifts the log-odds by $-b_k$ per
unit of the macro index, so a downturn ($x < 0$) raises every probability and
the low ratings most. Conditional on $x_t$ defaults are independent across
buckets, so with loss given default $\delta$ the per-period loss of bucket
$k$ has mean $\delta\,p_k(x_t)$ and the joint moments follow from the
distribution of $x_t$:

$$
\mathbb E[p_k(t)] = \sum_n \omega_n\,p_k(\varphi^t x_0 + \sqrt{1-\varphi^{2t}}\,z_n),
$$
$$
\mathrm{Cov}_{kj}(t) = \delta^2\big(\mathbb E[p_k p_j] - \mathbb E[p_k]\mathbb E[p_j]\big) + \delta^2\,\mathbb E[p_k(1-p_k)]\,\mathbf 1\{k=j\},
$$

evaluated with Gauss–Hermite quadrature and averaged over the horizon.

**Allocation.** The quoted spread $s_k$ compensates the long-run loss with a
risk premium, and the book is allocated by long-only mean-variance on
$\mu_k = \tfrac1T\sum_t (s_k - \delta\,\mathbb E[p_k(t)])h$. The simulation
draws the macro path, the conditional Bernoulli defaults and realises
$s_k - \delta D_k(t)$ each period, so the expected simulated loss equals the
quadrature value.
""",
        defaults=CPV_BASE,
        params_doc=CPV_DOC,
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("macro_state", [-1.5, -0.6, 0.0, 1.0]),
        code=MV_LONG_ONLY + r'''
GH_NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(64)
GH_WEIGHTS = GH_WEIGHTS / np.sqrt(2.0 * np.pi)


def conditional_pd(p, x):
    """Default probability of every rating bucket given the macro index x, shape (..., K).

    A downturn (x < 0) raises the log-odds of default by b_k |x|.
    """
    base = np.asarray(p.rating_pd, dtype=float)
    slope = np.asarray(p.rating_sensitivity, dtype=float)
    x = np.asarray(x, dtype=float)[..., None]
    logit = np.log(base / (1.0 - base)) - slope[None, :] * x
    return 1.0 / (1.0 + np.exp(-logit))


def macro_mean_var(p, t):
    """Mean and variance of the macro index at period t given the current state."""
    phi = float(p.macro_persistence)
    return phi ** t * float(p.macro_state), max(1.0 - phi ** (2 * t), 1e-12)


def period_moments(p, t):
    """Expected default probability and covariance of the bucket losses at period t."""
    lgd = float(p.lgd)
    mean_x, var_x = macro_mean_var(p, t)
    x = mean_x + np.sqrt(var_x) * GH_NODES                              # (N,)
    pd = conditional_pd(p, x)                                            # (N, K)
    mean_pd = GH_WEIGHTS @ pd
    cov_pd = (pd.T * GH_WEIGHTS) @ pd - np.outer(mean_pd, mean_pd)
    cov = lgd ** 2 * (cov_pd + np.diag(GH_WEIGHTS @ (pd * (1.0 - pd))))
    return mean_pd, cov


def _moments(p):
    """Per-period moments of the rating book averaged over the conditional macro path."""
    spread = np.asarray(p.rating_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    T = int(p.T)
    h = 1.0 / float(p.ppy)
    mean_pd = np.zeros(spread.size)
    cov = np.zeros((spread.size, spread.size))
    for t in range(1, T + 1):
        mp, c = period_moments(p, t)
        mean_pd += mp / T
        cov += c / T
    mu = (spread - lgd * mean_pd) * h
    S = cov * h * h + (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def simulate(p, rng):
    """Simulate the macro index path, the conditional defaults and the bucket returns."""
    w = optimal_weights(p)
    spread = np.asarray(p.rating_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    phi = float(p.macro_persistence)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(spread.size, 1.0 / spread.size)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    x = np.full(n, float(p.macro_state))
    realised_pd = np.zeros(spread.size)
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * rng.standard_normal(n)
        pd = conditional_pd(p, x)                                       # (n, K)
        defaulted = (rng.random((n, spread.size)) < pd).astype(float)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        ret = spread[None, :] - lgd * defaulted
        r[t] = ret @ w + noise
        rb[t] = ret @ wb + noise
        realised_pd += pd.mean(axis=0) / T
    mean_pd, _ = period_moments(p, 1)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "conditional_pd_weighted": float(w @ mean_pd),
            "long_run_pd_weighted": float(w @ np.asarray(p.rating_pd, dtype=float)),
            "realised_pd_weighted": float(w @ realised_pd),
            "expected_net_spread_weighted": float(w @ (spread - lgd * realised_pd)),
        },
    )
''',
        extra_tests=r'''
def test_the_logit_link_reproduces_the_long_run_pd_at_a_neutral_macro_state() -> None:
    p = model.Params()
    assert np.allclose(model.conditional_pd(p, 0.0), np.asarray(p.rating_pd, dtype=float), rtol=1e-10)


def test_a_downturn_raises_every_default_probability_and_the_low_ratings_most() -> None:
    p = model.Params()
    base = np.asarray(p.rating_pd, dtype=float)
    up = model.conditional_pd(p, 1.0)
    down = model.conditional_pd(p, -1.0)
    assert np.all(up < base)
    assert np.all(down > base)
    assert np.all(np.diff(down - base) > 0.0)                              # absolute increase grows down the scale


def test_the_conditional_mean_is_consistent_with_the_ar_one_process() -> None:
    p = model.Params()
    mean_pd, _ = model.period_moments(p, 1)
    phi = float(p.macro_persistence)
    rng = np.random.default_rng(3)
    x = phi * float(p.macro_state) + np.sqrt(1.0 - phi ** 2) * rng.standard_normal(400000)
    mc = model.conditional_pd(p, x).mean(axis=0)
    assert np.allclose(mc, mean_pd, rtol=0.03, atol=1e-5)


def test_a_zero_sensitivity_removes_the_macro_effect() -> None:
    p = model.Params(**{**model.DEFAULTS, "rating_sensitivity": tuple(0.0 for _ in range(8))})
    mean_pd, cov = model.period_moments(p, 1)
    assert np.allclose(mean_pd, np.asarray(p.rating_pd, dtype=float), rtol=1e-10)
    off = ~np.eye(mean_pd.size, dtype=bool)
    assert np.all(np.abs(cov[off]) < 1e-14)
''',
        notes="""The macro index is a single composite factor; a multi-factor
CreditPortfolioView would replace the scalar logit by a projection on several
macroeconomic variables. Spreads are quoted on long-run probabilities with a
premium, which is what gives the conditional view its edge.""",
    ),
    # ------------------------------------------------------------------ 24
    dict(
        index=24,
        family="credit",
        slug="first-to-default-basket-premium",
        title="First-to-Default Basket Premium Allocation",
        summary="""Sells first-to-default protection on six overlapping baskets of five
obligors. The fair premium of every basket is obtained from the survival
function of the minimum of the obligors' default times under a one-factor
Gaussian copula (Gauss–Hermite quadrature); quoted premiums are the fair
value times a basket-specific multiple. The model concentrates on the baskets
whose premium most exceeds the expected first-default loss per unit of
risk, accounting for the obligors the baskets share.""",
        math=r"""
**First-to-default survival.** Obligor $k$ defaults at $\tau_k$ with
$Q_k(t) = \mathbb P(\tau_k > t) = e^{-\lambda_k t}$, the intensity being implied
by the CDS spread through the recovery-of-par relation. Under the one-factor
Gaussian copula the asset shocks are $x_k = \sqrt\rho\,Z + \sqrt{1-\rho}\,\epsilon_k$
and, conditional on $Z$, the default times are independent, so the survival
function of the basket's first default is

$$
Q_B(t) = \mathbb E_Z\Big[\prod_{k \in B} \Phi\Big(\frac{\Phi^{-1}(Q_k(t)) - \sqrt\rho\,Z}{\sqrt{1-\rho}}\Big)\Big]
\;\approx\; \sum_n \omega_n \prod_{k \in B} \Phi\Big(\frac{\Phi^{-1}(Q_k(t)) - \sqrt\rho\,z_n}{\sqrt{1-\rho}}\Big),
$$

a Gauss–Hermite sum.

**Fair premium.** The protection seller receives $s_B$ per year while the
basket is alive and pays $\delta$ at the first default. Equating the premium
and default legs over the discretised horizon,

$$
s_B^{\text{fair}} = \frac{\delta\,\big(1 - Q_B(T)\big)}{h \sum_{j=1}^{T} Q_B(t_{j-1})},
\qquad \text{quoted } s_B = m_B\,s_B^{\text{fair}}
$$

with $m_B$ the basket's market multiple. Because $Q_B \le Q_k$ for every member,
the basket premium is at least the fair single-name premium of each of its
obligors. The expected annual return of the basket is
$s_B D_B - \delta\,(1 - Q_B(T))/T$ where $D_B = h\sum_j Q_B(t_{j-1})/T$ is the
expected fraction of the horizon during which the premium is earned.

**Allocation.** The baskets share obligors, so their first-default events are
strongly dependent through the common factor. Their loss covariance is
evaluated with a fixed-seed simulation of the copula default times and the
book is allocated by long-only mean-variance. The benchmark simulation draws
the same default times and realises the premium while alive and the loss at
the first default, so the expected simulated loss equals the model value.
""",
        defaults=FTD_BASE,
        params_doc=FTD_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("correlation", [0.05, 0.25, 0.45, 0.70]),
        code=MV_LONG_ONLY + r'''
GH_NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(96)
GH_WEIGHTS = GH_WEIGHTS / np.sqrt(2.0 * np.pi)


def _hazard(p):
    """Default intensity of every obligor implied by its CDS spread (recovery of par)."""
    spread = np.asarray(p.obligor_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    inner = np.clip((np.exp(-spread) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    return -np.log(inner)


def obligor_survival(p, t):
    """Survival probability of every obligor at the times t, shape (len(t), m)."""
    return np.exp(-_hazard(p)[None, :] * np.asarray(t, dtype=float)[:, None])


def basket_survival(p, basket, t):
    """Survival probability of the first-to-default event of one basket at the times t."""
    rho = float(p.correlation)
    q = np.clip(obligor_survival(p, t)[:, list(basket)], 1e-15, 1.0 - 1e-15)  # (T, m)
    trigger = norm.ppf(q)
    cond = norm.cdf((trigger[:, None, :] - np.sqrt(rho) * GH_NODES[None, :, None]) / np.sqrt(1.0 - rho))
    joint = np.exp(np.log(cond).sum(axis=-1))                          # (T, N)
    return joint @ GH_WEIGHTS


def fair_premiums(p):
    """Fair first-to-default premium of every basket and its expected premium duration."""
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    lgd = float(p.lgd)
    grid_prev = np.arange(T) * h                                       # t_{j-1}
    fair = np.zeros(len(p.baskets))
    duration = np.zeros_like(fair)
    for b, basket in enumerate(p.baskets):
        surv_prev = basket_survival(p, basket, grid_prev)
        surv_T = basket_survival(p, basket, np.array([T * h]))[0]
        pv_premium = h * surv_prev.sum()
        fair[b] = lgd * (1.0 - surv_T) / pv_premium
        duration[b] = pv_premium / (T * h)
    return fair, duration


def quoted_premiums(p):
    """Market premium of every basket: fair value times the basket multiple."""
    fair, _ = fair_premiums(p)
    return fair * np.asarray(p.premium_multiple, dtype=float)


def _default_time_draws(p, rng, n):
    """Default times (in years) of every obligor under the Gaussian copula, shape (n, m)."""
    hazard = _hazard(p)
    rho = float(p.correlation)
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, hazard.size))
    uniform = np.clip(norm.cdf(shock), 1e-12, 1.0 - 1e-12)
    return -np.log1p(-uniform) / hazard[None, :]


def basket_period_returns(p, first_default):
    """Per-period return of every basket for given first-default times, shape (n, T, B).

    The quoted premium is earned in every period that starts with the basket
    alive; the loss given default is paid in the period of the first default.
    """
    n = first_default.shape[0]
    T = int(p.T)
    h = 1.0 / float(p.ppy)
    lgd = float(p.lgd)
    quoted = quoted_premiums(p)
    periods = np.arange(1, T + 1) * h
    fd = first_default[:, None, :]                                      # (n, 1, B)
    alive = fd > (periods[None, :, None] - h)                            # (n, T, B)
    hit = alive & (fd <= periods[None, :, None])
    return quoted[None, None, :] * h * alive - lgd * hit


def _moments(p):
    """Per-period moments of the basket book from a fixed-seed copula simulation."""
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    tau = _default_time_draws(p, np.random.default_rng(8080), 40000)
    first_default = np.stack([tau[:, list(b)].min(axis=1) for b in p.baskets], axis=1)
    ret = basket_period_returns(p, first_default)                        # (n, T, B)
    mu = ret.mean(axis=(0, 1))
    cov = np.zeros((len(p.baskets), len(p.baskets)))
    for t in range(T):
        cov += np.cov(ret[:, t, :], rowvar=False) / T
    S = cov + (p.mtm_vol ** 2) * h * np.eye(len(p.baskets))
    return mu, S


def simulate(p, rng):
    """Simulate the copula default times and the resulting basket premiums and losses."""
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(len(p.baskets), 1.0 / len(p.baskets))
    tau = _default_time_draws(p, rng, n)
    first_default = np.stack([tau[:, list(b)].min(axis=1) for b in p.baskets], axis=1)
    ret = basket_period_returns(p, first_default)                        # (n, T, B)
    noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal((T, n))
    r = np.einsum("ntb,b->tn", ret, w) + noise
    rb = np.einsum("ntb,b->tn", ret, wb) + noise
    fair, duration = fair_premiums(p)
    quoted = quoted_premiums(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "quoted_premium_weighted": float(w @ quoted),
            "fair_premium_weighted": float(w @ fair),
            "premium_duration_weighted": float(w @ duration),
            "expected_first_default_loss_weighted": float(w @ (fair * duration)),
        },
    )
''',
        extra_tests=r'''
def test_the_basket_survival_is_below_every_member_survival() -> None:
    p = model.Params()
    t = np.array([0.0, 0.5, 1.0, 3.0, 5.0])
    for basket in p.baskets:
        qb = model.basket_survival(p, basket, t)
        qk = model.obligor_survival(p, t)[:, list(basket)]
        assert np.all(qb <= qk.min(axis=1) + 1e-12)
        assert np.isclose(qb[0], 1.0)
        assert np.all(np.diff(qb) <= 1e-12)                                   # non-increasing in t


def test_higher_correlation_delays_the_first_default_and_lowers_the_fair_premium() -> None:
    low = model.Params(**{**model.DEFAULTS, "correlation": 0.05})
    high = model.Params(**{**model.DEFAULTS, "correlation": 0.60})
    fair_low, _ = model.fair_premiums(low)
    fair_high, _ = model.fair_premiums(high)
    assert np.all(fair_high < fair_low)


def test_the_basket_premium_is_at_least_each_member_single_name_fair_premium() -> None:
    p = model.Params()
    fair, _ = model.fair_premiums(p)
    t_prev = np.arange(int(p.T)) / float(p.ppy)
    q = model.obligor_survival(p, t_prev)
    q_T = model.obligor_survival(p, np.array([float(p.T) / float(p.ppy)]))[0]
    single = float(p.lgd) * (1.0 - q_T) / ((1.0 / float(p.ppy)) * q.sum(axis=0))
    for b, basket in enumerate(p.baskets):
        assert fair[b] >= single[list(basket)].max() - 1e-10


def test_quoted_premiums_are_the_fair_value_times_the_multiple() -> None:
    p = model.Params()
    fair, _ = model.fair_premiums(p)
    assert np.allclose(model.quoted_premiums(p), fair * np.asarray(p.premium_multiple, dtype=float))
''',
        notes="""First-to-default baskets are priced off the same obligor curves as the
single-name CDS, so the model's edge comes entirely from the basket multiples:
rich baskets are sold, cheap ones avoided. Default times are drawn once per
scenario (static copula), which is exact for a terminal-time basket.""",
    ),
    # ------------------------------------------------------------------ 25
    dict(
        index=25,
        family="credit",
        slug="cds-cash-basis-ornstein-uhlenbeck",
        title="CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion",
        summary="""Runs the CDS–cash basis of ten names: buy the cash bond, buy CDS
protection and earn the asset-swap spread minus the CDS premium while the
basis mean-reverts. Each basis follows a correlated Ornstein–Uhlenbeck process,
so the expected return of a basis position is its carry plus the duration-scaled
reversion pull towards the long-run level, minus a small residual default loss.
The model concentrates on the names whose basis is furthest from its mean per
unit of basis volatility.""",
        math=r"""
**Basis dynamics.** The basis of name $k$, $b_k = s^{\text{ASW}}_k - s^{\text{CDS}}_k$
in percent, follows an Ornstein–Uhlenbeck process driven by a common factor and
an idiosyncratic shock,

$$
db_k = \kappa_k\,(\theta_k - b_k)\,dt + \sigma_k\big(\sqrt\rho\,dW + \sqrt{1-\rho}\,dW_k\big),
$$

with mean-reversion speed $\kappa_k$, long-run level $\theta_k$ and volatility
$\sigma_k$. The discretised step over a period $h$ is exact in the mean and
variance: $b_k(t+h) = b_k(t) + \kappa_k(\theta_k - b_k(t))h + \sigma_k\sqrt h\,(\sqrt\rho\,z + \sqrt{1-\rho}\,e_k)$.

**Position P&L.** A long-basis position (long the cash bond, long CDS protection)
earns the basis as carry, is marked to market through the spread duration $D_k$,
and keeps a residual default risk $\eta\,\delta$ that the hedge does not cover
(a recovery mismatch), so per period

$$
R_k(t) = b_k(t)\,h + D_k\,\big(b_k(t+h) - b_k(t)\big) - \eta\,\delta\,\mathbf 1\{\text{default}_k\},
\qquad \mathbb P(\text{default}_k) = \big(1 - e^{-\lambda_k h}\big),
$$

with $\lambda_k$ the CDS-implied intensity. Taking expectations over the OU path, $\mathbb E[b_k(t)] = \theta_k + (b_k(0) - \theta_k)e^{-\kappa_k t}$,
so the expected basis converges within about $1/\kappa_k$ years and the
convergence gain is earned once. Averaged over the $T$ periods the expected
return of name $k$ is

$$
\mu_k = \frac{h}{T}\sum_{t=0}^{T-1} \mathbb E[b_k(t)] + \frac{D_k\,\big(\mathbb E[b_k(T)] - b_k(0)\big)}{T} - \eta\,\delta\,(1 - e^{-\lambda_k h}),
\qquad
\Sigma = \mathrm{diag}(D\sigma\sqrt h)\,\big(\rho\,\mathbf 1\mathbf 1^\top + (1-\rho) I\big)\,\mathrm{diag}(D\sigma\sqrt h),
$$

the OU increment having variance $\sigma_k^2 h$ whatever the current level.

**Allocation.** The book is allocated by long-only mean-variance on these
moments: names far below their long-run level offer a large convergence gain,
names far above face an expected tightening larger than their carry. The
simulation evolves the bases with the exact OU step and realises the carry,
the mark-to-market and the residual default loss, so the expected simulated
reversion equals the model value.
""",
        defaults=BASIS_BASE,
        params_doc=BASIS_DOC,
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("correlation", [0.05, 0.30, 0.60, 0.90]),
        code=MV_LONG_ONLY + r'''
def _basis_arrays(p):
    """Current basis, long-run level, speed, volatility, duration and intensity of every name (decimals)."""
    b0 = np.asarray(p.basis_now, dtype=float) / 100.0
    theta = np.asarray(p.basis_mean, dtype=float) / 100.0
    kappa = np.asarray(p.basis_kappa, dtype=float)
    sigma = np.asarray(p.basis_vol, dtype=float) / 100.0
    duration = np.asarray(p.basis_duration, dtype=float)
    spread = np.asarray(p.cds_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    inner = np.clip((np.exp(-spread) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    hazard = -np.log(inner)
    return b0, theta, kappa, sigma, duration, hazard


def expected_basis_path(p):
    """Expected basis of every name at the start of each period, shape (T, K), and at the horizon."""
    b0, theta, kappa, _, _, _ = _basis_arrays(p)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    t = np.arange(T) * h
    path = theta[None, :] + (b0 - theta)[None, :] * np.exp(-kappa[None, :] * t[:, None])
    end = theta + (b0 - theta) * np.exp(-kappa * T * h)
    return path, end


def expected_reversion(p):
    """Total expected convergence gain of every basis over the horizon, D_k (E[b_k(T)] - b_k(0))."""
    b0, _, _, _, duration, _ = _basis_arrays(p)
    _, end = expected_basis_path(p)
    return duration * (end - b0)


def _moments(p):
    """Per-period moments of the basis book from the exact Ornstein–Uhlenbeck expectations.

    The carry is the average expected basis over the horizon; the convergence
    gain D (E[b(T)] - b(0)) is earned once and is spread over the periods.
    """
    b0, _, _, sigma, duration, hazard = _basis_arrays(p)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    path, _ = expected_basis_path(p)
    carry = path.mean(axis=0) * h
    reversion = expected_reversion(p) * h / (T * h)
    residual = float(p.hedge_residual) * float(p.lgd) * (-np.expm1(-hazard * h))
    mu = carry + reversion - residual
    s = duration * sigma * np.sqrt(h)
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2) + (p.mtm_vol ** 2) * h * np.eye(b0.size)
    return mu, S


def ou_step(p, b, rng):
    """One exact-in-moments Ornstein–Uhlenbeck step of every basis."""
    _, theta, kappa, sigma, _, _ = _basis_arrays(p)
    h = 1.0 / float(p.ppy)
    rho = float(p.correlation)
    eps = np.sqrt(rho) * rng.standard_normal((b.shape[0], 1)) + np.sqrt(1.0 - rho) * rng.standard_normal(b.shape)
    return b + kappa[None, :] * (theta[None, :] - b) * h + sigma[None, :] * np.sqrt(h) * eps


def simulate(p, rng):
    """Simulate the basis paths, the carry, the mark-to-market and the residual default losses."""
    w = optimal_weights(p)
    b0, _, _, _, duration, hazard = _basis_arrays(p)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    K = b0.size
    wb = np.full(K, 1.0 / K)
    residual_lgd = float(p.hedge_residual) * float(p.lgd)
    pd_period = -np.expm1(-hazard * h)
    b = np.tile(b0, (n, 1))
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    reversion_realised = np.zeros(K)
    for t in range(T):
        b_next = ou_step(p, b, rng)
        defaulted = (rng.random((n, K)) < pd_period[None, :]).astype(float)
        ret = b * h + duration[None, :] * (b_next - b) - residual_lgd * defaulted
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t] = ret @ w + noise
        rb[t] = ret @ wb + noise
        reversion_realised += (duration[None, :] * (b_next - b)).mean(axis=0)
        b = b_next
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "current_basis_weighted": float(w @ b0),
            "expected_reversion_weighted": float(w @ expected_reversion(p)),
            "realised_reversion_weighted": float(w @ reversion_realised),
            "residual_pd_weighted": float(w @ pd_period),
        },
    )
''',
        extra_tests=r'''
def test_the_ou_step_has_the_exact_conditional_mean_and_variance() -> None:
    p = model.Params()
    b0, theta, kappa, sigma, _, _ = model._basis_arrays(p)
    h = 1.0 / float(p.ppy)
    b = np.tile(b0, (200000, 1))
    nxt = model.ou_step(p, b, np.random.default_rng(5))
    expected_mean = b0 + kappa * (theta - b0) * h
    assert np.allclose(nxt.mean(axis=0), expected_mean, atol=2e-5)
    assert np.allclose(nxt.std(axis=0), sigma * np.sqrt(h), rtol=0.02)


def test_the_basis_is_stationary_around_its_long_run_level() -> None:
    p = model.Params()
    b0, theta, _, _, _, _ = model._basis_arrays(p)
    rng = np.random.default_rng(9)
    b = np.tile(b0, (20000, 1))
    for _ in range(int(p.T)):
        b = model.ou_step(p, b, rng)
    assert np.allclose(b.mean(axis=0), theta, atol=3e-4)


def test_the_reversion_pull_points_towards_the_long_run_level() -> None:
    p = model.Params()
    b0, theta, _, _, _, _ = model._basis_arrays(p)
    pull = model.expected_reversion(p)
    assert np.all(np.sign(pull) == np.sign(theta - b0))
    assert np.all(pull[np.argsort(theta - b0)[-1]] > 0.0)


def test_a_higher_mean_reversion_speed_strengthens_the_pull_for_a_basis_below_its_mean() -> None:
    p = model.Params()
    b0, theta, _, _, _, _ = model._basis_arrays(p)
    below = int(np.argmax(theta - b0))
    faster = tuple(2.0 * k for k in p.basis_kappa)
    pull_fast = model.expected_reversion(model.Params(**{**model.DEFAULTS, "basis_kappa": faster}))
    pull = model.expected_reversion(p)
    assert pull_fast[below] > pull[below] > 0.0
''',
        notes="""The basis trade is funded at the same rate on both legs, so the carry is
the basis itself. The residual default loss is a recovery mismatch, not a
full default loss — the CDS hedge covers the principal. The allocation is
myopic (based on the current basis); the simulation holds the position.""",
    ),
]
