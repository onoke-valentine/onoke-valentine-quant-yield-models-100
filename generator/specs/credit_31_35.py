"""Credit Derivative Optimization — models 31 to 35."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT_DOC, MV_LONG_ONLY, COPULA_SIM, CREDIT_SIM, PD_MOMENTS

# --------------------------------------------------------------------------- 31
MO_BASE = {
    **BASE,
    "idiosyncratic_intensity": (0.010, 0.012, 0.008, 0.020, 0.015, 0.011, 0.018, 0.006, 0.025, 0.030),
    "shock_susceptibility": (0.95, 0.85, 0.75, 0.15, 0.10, 0.90, 0.70, 0.50, 0.20, 0.10),
    "sector_of_name": (0, 0, 0, 0, 1, 1, 1, 1, 1, 1),
    "sector_shock_rate": (0.06, 0.045),
    "global_shock_rate": 0.02,
    "global_susceptibility": 0.25,
    "market_susceptibility": (0.56, 0.48),
    "lgd": 0.45,
    "risk_premium": 0.50,
    "mtm_vol": 0.02,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
MO_DOC = {
    **BASE_DOC,
    "idiosyncratic_intensity": "Idiosyncratic Poisson default intensity of every name, per year.",
    "shock_susceptibility": "Probability that name k defaults when its sector shock arrives (the model's information).",
    "sector_of_name": "Sector index of every name (0 or 1); each sector has its own shock process.",
    "sector_shock_rate": "Annual arrival rate of the common shock of each sector.",
    "global_shock_rate": "Annual arrival rate of the economy-wide shock.",
    "global_susceptibility": "Probability that any name defaults when the global shock arrives.",
    "market_susceptibility": "Sector-average susceptibility the market attributes to every name in that sector.",
    "lgd": "Loss given default.",
    "risk_premium": "Spread premium over the market's expected loss that the quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 32
CG_BASE = {
    **BASE,
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "asset_drift": 0.04,
    "horizon": 1.0,
    "lgd": 0.45,
    "barrier_variance": (0.10, 0.10, 0.15, 0.20, 0.25, 0.30, 0.20, 0.30, 0.40, 0.50),
    "barrier_variance_scale": 1.0,
    "correlation": 0.18,
    "risk_premium": 0.40,
    "mtm_vol": 0.02,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
CG_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "horizon", "lgd", "correlation")},
    "barrier_variance": "Variance of ln Z, the lognormal barrier multiplier with E[Z] = 1, of every name.",
    "barrier_variance_scale": "Multiplier applied to every barrier variance.",
    "risk_premium": "Spread premium over the Merton expected loss that the market quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 33
LELAND_BASE = {
    **BASE,
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "coupon_rate": (0.0711, 0.0641, 0.0689, 0.0672, 0.0707, 0.0665, 0.0705, 0.0680, 0.0688, 0.0649),
    "asset_drift": 0.04,
    "payout_rate": 0.04,
    "risk_free_rate": 0.04,
    "tax_rate": 0.25,
    "horizon": 1.0,
    "lgd": 0.45,
    "correlation": 0.18,
    "risk_premium": 0.25,
    "mtm_vol": 0.02,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
LELAND_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "horizon", "lgd", "correlation")},
    "coupon_rate": "Annual coupon rate on the face value of every name's perpetual debt.",
    "payout_rate": "Total payout rate of the firm (fraction of firm value) in the Leland model.",
    "risk_free_rate": "Risk-free interest rate.",
    "tax_rate": "Corporate tax rate (the coupon carries a tax shield).",
    "risk_premium": "Spread premium over the Merton expected loss that the market quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 34
STV_BASE = {
    **BASE,
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "rate_beta": (6.0, 6.0, 6.0, 6.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "market_rate_beta": 6.0,
    "asset_drift": 0.04,
    "rate_now": 0.03,
    "rate_mean": 0.03,
    "rate_kappa": 0.60,
    "rate_vol": 0.03,
    "horizon": 1.0,
    "lgd": 0.45,
    "correlation": 0.18,
    "risk_premium": 0.30,
    "mtm_vol": 0.02,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
STV_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "horizon", "lgd", "correlation")},
    "rate_beta": "Sensitivity of every name's log asset value to the cumulative short-rate deviation (duration mismatch; the model's information).",
    "market_rate_beta": "Uniform rate sensitivity the market assumes for every name.",
    "rate_now": "Short rate today.",
    "rate_mean": "Long-run mean of the Vasicek short rate.",
    "rate_kappa": "Mean-reversion speed of the short rate.",
    "rate_vol": "Volatility of the short rate.",
    "risk_premium": "Spread premium over the market's expected loss that the quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 35
COX_BASE = {
    **BASE,
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "profitability": (0.02, -0.03, 0.04, 0.06, 0.08, 0.03, 0.10, 0.09, 0.12, 0.11),
    "base_hazard": 0.004,
    "beta_true": (1.5, 6.0, -6.0),
    "panel_size": 1200,
    "panel_seed": 101,
    "covariate_ranges": ((0.30, 0.95), (0.08, 0.50), (-0.25, 0.25)),
    "censor_min": 0.5,
    "censor_max": 8.0,
    "lgd": 0.45,
    "correlation": 0.18,
    "risk_premium": 0.50,
    "mtm_vol": 0.02,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
COX_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("leverage", "asset_vols", "lgd", "correlation")},
    "profitability": "Profitability covariate (return on assets) of every portfolio name.",
    "base_hazard": "Baseline hazard h0 of the proportional-hazards model, per year.",
    "beta_true": "True log-hazard coefficients of (leverage, volatility, profitability) generating the data.",
    "panel_size": "Number of firms in the estimation panel.",
    "panel_seed": "Seed of the simulated estimation panel.",
    "covariate_ranges": "Uniform sampling ranges of the three covariates in the panel.",
    "censor_min": "Shortest censoring time in the panel, years.",
    "censor_max": "Longest censoring time in the panel, years.",
    "risk_premium": "Spread premium over the market's expected loss that the quotes carry.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

SPECS = [
    dict(
        index=31,
        family="credit",
        slug="marshall-olkin-common-shock-defaults",
        title="Marshall-Olkin Common-Shock Default Dependence",
        summary="""Models default dependence with the Marshall-Olkin shock model: every
name carries an idiosyncratic Poisson default clock, but sector and economy-wide
shocks arrive on their own Poisson processes and trigger several names at once,
so default times share a singular component. The model knows each name's
probability of being carried away by a shock, while the market prices every
name on its sector's average susceptibility plus a premium. The mean-variance
book therefore tilts towards names that are overcharged for shock risk they
do not actually carry, and is compared with an equal-weighted book on the same
shock paths.""",
        math=r"""
**Shock model.** Name $k$ in sector $s(k)$ defaults at the first jump of three
independent Poisson processes: its own clock (rate $\lambda_k$), the sector
clock (rate $\lambda_{s}$, a jump carries $k$ away with probability $\pi_k$)
and the global clock (rate $\lambda_g$, susceptibility $\pi_g$). Summing a
geometric series over the number of shocks in $[0,t]$ gives the marginal and
joint survivals

$$
Q_k(t) = \mathbb E\big[(1-\pi_k)^{N_s(t)}(1-\pi_g)^{N_g(t)}\big]e^{-\lambda_k t}
= e^{-\Lambda_k t}, \qquad
\Lambda_k = \lambda_k + \lambda_s\pi_k + \lambda_g\pi_g,
$$

$$
Q_{kj}(t) = e^{-\Lambda_{kj} t}, \qquad
\Lambda_{kj} = \lambda_k + \lambda_j + \lambda_g(2\pi_g - \pi_g^2) +
\begin{cases}
\lambda_s\,(\pi_k + \pi_j - \pi_k\pi_j), & s(k) = s(j) = s,\\
\lambda_{s(k)}\pi_k + \lambda_{s(j)}\pi_j, & \text{otherwise},
\end{cases}
$$

so $\mathbb P(\tau_k \le t, \tau_j \le t) = 1 - Q_k - Q_j + Q_{kj}$ exceeds the
product of the marginals whenever the two names share a clock: the default-time
copula has a singular component (simultaneous defaults) that Gaussian or
Archimedean copulas cannot reproduce.

**Mispricing.** The market quotes $s_k = \delta\,\Lambda^{mkt}_k (1 + \pi)$ with
$\Lambda^{mkt}_k = \lambda_k + \lambda_s \bar\pi_{s(k)} + \lambda_g \pi_g$, the
sector-average susceptibility $\bar\pi_s$. The model's expected loss is
$\delta\,\Lambda_k$, so the per-period carry is $\delta\big[(1+\pi)\Lambda^{mkt}_k - \Lambda_k\big]h$,
positive for names with $\pi_k < \bar\pi_s$.

**Allocation.** $\mu = (s - \delta\,p)h$ with $p_k = 1 - e^{-\Lambda_k h}$; the
covariance of the per-period losses comes from a fixed-seed simulation of the
shock model, which embeds the co-default spikes. Long-only mean-variance with a
position cap; the simulation draws idiosyncratic, sector and global shocks
independently each period (rolling book) for the model and the benchmark alike.
""",
        defaults=MO_BASE,
        params_doc=MO_DOC,
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("risk_premium", [0.25, 0.50, 0.75, 1.00]),
        code=MV_LONG_ONLY + r'''
def sector_of(p):
    return np.asarray(p.sector_of_name, dtype=int)


def market_intensity(p):
    """Default intensity the market attributes to every name (sector-average susceptibility)."""
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)[sec]
    pi_bar = np.asarray(p.market_susceptibility, dtype=float)[sec]
    return (np.asarray(p.idiosyncratic_intensity, dtype=float) + lam_s * pi_bar
            + float(p.global_shock_rate) * float(p.global_susceptibility))


def total_intensity(p):
    """True Marshall-Olkin default intensity of every name: own clock + sector shock + global shock."""
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)[sec]
    return (np.asarray(p.idiosyncratic_intensity, dtype=float)
            + lam_s * np.asarray(p.shock_susceptibility, dtype=float)
            + float(p.global_shock_rate) * float(p.global_susceptibility))


def pair_intensity(p, k, j):
    """Exponent of the joint survival exp(-Lambda_kj t) of names k and j."""
    lam = np.asarray(p.idiosyncratic_intensity, dtype=float)
    pi = np.asarray(p.shock_susceptibility, dtype=float)
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)
    pi_g = float(p.global_susceptibility)
    out = lam[k] + lam[j] + float(p.global_shock_rate) * (2.0 * pi_g - pi_g ** 2)
    if sec[k] == sec[j]:
        out += lam_s[sec[k]] * (pi[k] + pi[j] - pi[k] * pi[j])
    else:
        out += lam_s[sec[k]] * pi[k] + lam_s[sec[j]] * pi[j]
    return float(out)


def _period_pd(p):
    """Per-period default probability of every name under its total intensity."""
    return -np.expm1(-total_intensity(p) / float(p.ppy))


def _spread_lgd_h(p):
    """Quoted par spreads (decimal), LGD and the period length."""
    quoted = float(p.lgd) * market_intensity(p) * (1.0 + float(p.risk_premium))
    return quoted, float(p.lgd), 1.0 / float(p.ppy)


def loss_draws(p, rng, n):
    """Per-period losses of every name on n scenarios, shape (n, K), with common shocks."""
    h = 1.0 / float(p.ppy)
    sec = sector_of(p)
    lam_s = np.asarray(p.sector_shock_rate, dtype=float)
    pi = np.asarray(p.shock_susceptibility, dtype=float)
    pi_g = float(p.global_susceptibility)
    shocks_s = rng.poisson(lam_s * h, size=(n, lam_s.size))[:, sec]
    shocks_g = rng.poisson(float(p.global_shock_rate) * h, size=(n, 1))
    idio = rng.random((n, pi.size)) < -np.expm1(-np.asarray(p.idiosyncratic_intensity, dtype=float) * h)
    via_sector = rng.random((n, pi.size)) < -np.expm1(np.log1p(-pi)[None, :] * shocks_s)
    via_global = rng.random((n, pi.size)) < -np.expm1(np.log1p(-pi_g) * shocks_g)
    return float(p.lgd) * (idio | via_sector | via_global)


def _moments(p):
    """Per-period mean and covariance of the book; the covariance embeds the co-default spikes."""
    spread, lgd, h = _spread_lgd_h(p)
    mu = spread * h - lgd * _period_pd(p)
    S = np.cov(loss_draws(p, np.random.default_rng(3131), 40000), rowvar=False)
    S += (float(p.mtm_vol) ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the shock-exposed book: model weights against equal weights on identical shocks."""
    spread, _, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    co_default = 0.0
    for t in range(T):
        loss = loss_draws(p, rng, n)
        noise = rng.standard_normal(n) * float(p.mtm_vol) * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss @ w
        rb[t] = (wb @ spread) * h + noise - loss @ wb
        if t == 0:
            co_default = float(np.mean((loss[:, 0] > 0.0) & (loss[:, 1] > 0.0)) * float(p.ppy))
    pd = _period_pd(p) * float(p.ppy)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ pd),
            "EL_annual": float(w @ (float(p.lgd) * pd)),
            "spread_carry": float(w @ spread),
            "co_default_probability_01": co_default,
            "shock_share_of_EL": float(w @ (total_intensity(p) - np.asarray(p.idiosyncratic_intensity, dtype=float))) / max(float(w @ total_intensity(p)), 1e-12),
        },
    )
''',
        extra_tests=r'''
def test_marginal_default_probabilities_match_the_total_intensities() -> None:
    p = model.Params()
    loss = model.loss_draws(p, np.random.default_rng(31), 400000)
    pd = -np.expm1(-model.total_intensity(p) / float(p.ppy))
    assert np.allclose((loss > 0).mean(axis=0), pd, rtol=0.08)


def test_names_sharing_a_sector_clock_default_together_more_often_than_independence() -> None:
    p = model.Params()
    loss = model.loss_draws(p, np.random.default_rng(32), 400000)
    ind = loss > 0
    h = 1.0 / float(p.ppy)
    lam = model.total_intensity(p)

    def closed_joint(a, b):
        return 1.0 - np.exp(-lam[a] * h) - np.exp(-lam[b] * h) + np.exp(-model.pair_intensity(p, a, b) * h)

    k, j = 0, 1                      # same sector: the sector clock produces simultaneous defaults
    joint = (ind[:, k] & ind[:, j]).mean()
    assert joint > ind[:, k].mean() * ind[:, j].mean() * 1.5
    assert abs(joint - closed_joint(k, j)) < 0.1 * closed_joint(k, j)
    m = 7                            # other sector: only the global clock is shared
    joint_m = (ind[:, k] & ind[:, m]).mean()
    assert abs(joint_m - closed_joint(k, m)) < 0.25 * closed_joint(k, m)
    excess_within = joint - ind[:, k].mean() * ind[:, j].mean()
    excess_across = joint_m - ind[:, k].mean() * ind[:, m].mean()
    assert excess_within > 5.0 * max(excess_across, 0.0)


def test_carry_is_increasing_in_the_susceptibility_gap() -> None:
    flat = {"idiosyncratic_intensity": (0.015,) * 10}
    p = model.Params(**{**model.DEFAULTS, **flat, "risk_premium": 0.0})
    quoted, lgd, _ = model._spread_lgd_h(p)
    fair = lgd * model.total_intensity(p)
    pi = np.asarray(p.shock_susceptibility, dtype=float)
    sec = np.asarray(p.sector_of_name, dtype=int)
    gap = np.asarray(p.market_susceptibility, dtype=float)[sec] - pi   # positive: less susceptible than assumed
    carry = quoted - fair
    assert np.allclose(carry, lgd * np.asarray(p.sector_shock_rate, dtype=float)[sec] * gap)
    assert np.all(carry[gap > 0] > 0.0) and np.all(carry[gap < 0] < 0.0)
    priced = model.Params(**{**model.DEFAULTS, **flat})
    quoted_p, lgd_p, _ = model._spread_lgd_h(priced)
    carry_p = quoted_p - lgd_p * model.total_intensity(priced)
    for s in (0, 1):
        order = np.argsort(gap[sec == s])
        assert np.all(np.diff(carry_p[sec == s][order]) >= 0.0)
        assert carry_p[sec == s][order][-1] - carry_p[sec == s][order][0] > 0.01
    assert np.all(quoted_p > quoted)
''',
        notes="""The shock rates and susceptibilities are illustrative; calibrating
them to co-default frequencies (or to index tranche quotes) would be the
natural extension. The rolling-book convention resets the clocks every period,
so the simulation measures the one-period loss distribution rather than the
multi-year default-time dependence of the Marshall-Olkin copula.""",
    ),
    dict(
        index=32,
        family="credit",
        slug="creditgrades-uncertain-default-barrier",
        title="CreditGrades Uncertain-Barrier First-Passage Credit",
        summary="""Prices default with the CreditGrades model: the firm value follows a
geometric Brownian motion and default occurs on the first passage below a
barrier that is a random fraction of the face value (lognormal multiplier with
unit mean and a log-variance that differs across firms). Averaging the Black-Cox first-passage survival over the barrier
distribution gives non-zero short-term default probabilities that a
deterministic-barrier model cannot produce. The market quotes spreads from the
Merton model (default only at maturity) while the model knows each name's
barrier uncertainty; the mean-variance book buys the names whose quotes
overstate their model default probability and is benchmarked against equal
weights on identical copula scenarios.""",
        math=r"""
**Barrier uncertainty.** The unit firm value follows $dV/V = \mu\,dt + \sigma dW$ and
default is the first passage below $B = Z\,(1-\delta)F$ with $F$ the face value,
$\delta$ the loss given default and $Z$ lognormal with $\mathbb E[Z] = 1$ and
$\mathrm{Var}(\ln Z) = v_k$ (the CreditGrades barrier variance). Conditional on $Z$, the Black-Cox survival is

$$
S_{BC}(t; B) = 1 - \Phi\!\Big(\frac{\ln B - \nu t}{\sigma\sqrt t}\Big)
- B^{2\nu/\sigma^2}\,\Phi\!\Big(\frac{\ln B + \nu t}{\sigma\sqrt t}\Big),
\qquad \nu = \mu - \tfrac12\sigma^2,\quad B < 1,
$$

and zero when $B \ge 1$ (immediate default). The CreditGrades survival is the
Gauss-Hermite expectation $Q(t) = \mathbb E_Z\big[S_{BC}(t; Z(1-\delta)F)\big]$.
Because $S_{BC}$ is convex in $\ln B$ around the mean, uncertainty lowers
survival: $\mathbb E_Z[S_{BC}] < S_{BC}(\mathbb E_Z[B])$.

**Mispricing.** The market quotes $s_k = \delta\,PD^{Merton}_k(1+\pi)$ with
$PD^{Merton}_k = \Phi(-DD_k)$, $DD_k = \big(-\ln F_k + (\mu - \sigma_k^2/2)\tau\big)/(\sigma_k\sqrt\tau)$.
The model's annual default probability is $1 - Q_k(\tau)$, converted into a
constant hazard $h_k = -\ln Q_k(\tau)/\tau$ and a per-period probability
$1 - e^{-h_k/ppy}$. Carry per period is $(s_k - \delta\, p_k)h$.

**Allocation.** Long-only mean-variance on a one-factor Gaussian copula of the
default indicators (asset correlation $\rho$) with the model probabilities; the
same copula scenarios drive the equal-weighted benchmark.
""",
        defaults=CG_BASE,
        params_doc=CG_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("barrier_variance_scale", [0.5, 1.0, 1.5, 2.0]),
        code=PD_MOMENTS + MV_LONG_ONLY + COPULA_SIM + CREDIT_SIM + r'''
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(200)
GH_W = GH_W / GH_W.sum()


def first_passage_survival(sigma, barrier, drift, t):
    """Black-Cox survival of a unit firm value above ``barrier`` for ``t`` years (log-drift ``drift``)."""
    sigma = np.asarray(sigma, dtype=float)
    barrier = np.asarray(barrier, dtype=float)
    nu = drift - 0.5 * sigma ** 2
    b = np.log(np.maximum(barrier, 1e-12))
    hit = (norm.cdf((b - nu * t) / (sigma * np.sqrt(t)))
           + np.exp(2.0 * nu * b / sigma ** 2) * norm.cdf((b + nu * t) / (sigma * np.sqrt(t))))
    return np.where(barrier >= 1.0, 0.0, 1.0 - hit)


def barrier_nodes(p):
    """Barrier values (nodes, K) of the Gauss-Hermite grid over the lognormal multiplier."""
    s = np.sqrt(np.asarray(p.barrier_variance, dtype=float) * float(p.barrier_variance_scale))
    z = np.exp(-0.5 * s ** 2 + s * GH_X[:, None])
    return (1.0 - float(p.lgd)) * np.asarray(p.leverage, dtype=float)[None, :] * z


def credit_grades_survival(p, t):
    """Unit-firm-value survival of every name under the uncertain barrier, shape (K,)."""
    sigma = np.asarray(p.asset_vols, dtype=float)[None, :]
    surv = first_passage_survival(sigma, barrier_nodes(p), float(p.asset_drift), float(t))
    return GH_W @ surv


def annual_pd(p):
    """CreditGrades default probability over the horizon."""
    return 1.0 - credit_grades_survival(p, float(p.horizon))


def _hazard(p):
    """Constant hazard reproducing the CreditGrades horizon default probability."""
    pd_annual = np.clip(annual_pd(p), 1e-10, 0.999)
    return -np.log1p(-pd_annual) / float(p.horizon)


def _period_pd(p):
    return -np.expm1(-_hazard(p) / float(p.ppy))


def market_pd(p):
    """Merton (default-at-maturity) probability the market uses for its quotes."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return norm.cdf(-dd)


def quoted_spreads(p):
    return float(p.lgd) * market_pd(p) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted spreads (decimal), LGD and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)
''',
        extra_tests=r'''
def test_black_cox_survival_matches_a_brownian_barrier_crossing_simulation() -> None:
    p = model.Params()
    k = 3
    sigma, barrier, drift = float(p.asset_vols[k]), 0.70, float(p.asset_drift)
    rng = np.random.default_rng(9)
    n, m, dt = 40000, 240, 1.0 / 240
    # Broadie-Glasserman-Kou: a discretely monitored barrier sits at B exp(0.5826 sigma sqrt(dt))
    log_barrier = np.log(barrier) + 0.5826 * sigma * np.sqrt(dt)
    log_v = np.zeros(n)
    hit = np.zeros(n, dtype=bool)
    for _ in range(m):
        log_v += (drift - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        hit |= log_v <= log_barrier
    assert abs((1.0 - hit.mean()) - float(model.first_passage_survival(sigma, barrier, drift, 1.0))) < 0.01


def test_barrier_uncertainty_lowers_survival_and_vanishes_with_the_variance() -> None:
    p = model.Params()
    certain = model.Params(**{**model.DEFAULTS, "barrier_variance_scale": 0.0})
    bc = model.first_passage_survival(np.asarray(p.asset_vols), (1.0 - p.lgd) * np.asarray(p.leverage),
                                      float(p.asset_drift), 1.0)
    assert np.allclose(model.credit_grades_survival(certain, 1.0), bc, rtol=1e-10)
    assert np.all(model.credit_grades_survival(p, 1.0) < bc - 1e-4)
    doubled = model.Params(**{**model.DEFAULTS, "barrier_variance_scale": 2.0})
    assert np.all(model.credit_grades_survival(doubled, 1.0) < model.credit_grades_survival(p, 1.0))
    assert np.all(model.quoted_spreads(p) > float(p.lgd) * model.market_pd(p))


def test_the_barrier_grid_has_unit_mean_and_the_target_variance() -> None:
    p = model.Params()
    z = model.barrier_nodes(p) / ((1.0 - p.lgd) * np.asarray(p.leverage)[None, :])
    assert np.allclose(model.GH_W @ z, 1.0, atol=1e-9)                      # E[Z] = 1
    log_z = np.log(z)
    mean_log = model.GH_W @ log_z
    var_log = model.GH_W @ (log_z ** 2) - mean_log ** 2
    assert np.allclose(var_log, np.asarray(p.barrier_variance), atol=1e-10)  # Var(ln Z) = v
    assert np.allclose(mean_log, -0.5 * np.asarray(p.barrier_variance), atol=1e-10)
''',
        notes="""The Gauss-Hermite grid (200 nodes) integrates the barrier
distribution exactly for practical purposes; the CreditGrades closed form of
Finger et al. (2002) is the analytic limit of the same expectation. Barrier
variances are illustrative — calibrating them to short-dated CDS quotes would
be the natural extension.""",
    ),
    dict(
        index=33,
        family="credit",
        slug="leland-endogenous-default-barrier",
        title="Leland Endogenous-Default-Barrier Credit Portfolio",
        summary="""Uses the Leland (1994) structural model in which the default barrier is
not a covenant but an optimal decision: equity holders service the perpetual
coupon as long as the equity has value and default when the firm value reaches
the barrier that satisfies value matching and smooth pasting. The barrier is a
closed-form function of the coupon, the tax rate, the payout rate and the
asset volatility, so firms with identical leverage but different coupons
default at different points. The market quotes spreads from the Merton model
(default only at maturity at face value); the model's first-passage
probabilities to the endogenous barrier are lower for moderately couponed
firms, and the mean-variance book buys the names where the Merton quote
overstates the default probability most.""",
        math=r"""
**Leland barrier.** With risk-free rate $r$, payout rate $\delta$, tax rate $\tau$
and coupon $C$, the equity of a firm with value $V > V_B$ solves

$$
\tfrac12\sigma^2 V^2 E'' + (r-\delta)V E' - rE + \delta V - C = 0, \qquad E(V_B) = 0,
$$

whose bounded solution is $E(V) = V - (1-\tau)\dfrac{C}{r} + \Big[(1-\tau)\dfrac{C}{r} - V_B\Big]\Big(\dfrac{V}{V_B}\Big)^{-a_1}$,
where $a_1$ is the positive root of $\tfrac12\sigma^2 a(a-1) + (r-\delta)a - r = 0$,

$$
a_1 = \tfrac12 + \frac{r-\delta}{\sigma^2} + \sqrt{\Big(\frac{r-\delta}{\sigma^2} - \tfrac12\Big)^2 + \frac{2r}{\sigma^2}}.
$$

Equity holders choose $V_B$ to maximise $E$; the smooth-pasting condition
$E'(V_B) = 0$ gives the endogenous barrier

$$
V_B = \frac{a_1}{1 + a_1}\,\frac{(1-\tau)C}{r}.
$$

**Default probability.** The annual default probability is the Black-Cox
first-passage probability to $V_B$ under the physical drift
$\nu = (\mu - \delta) - \sigma^2/2$; it is converted into a constant hazard and a
per-period probability $p_k = 1 - e^{-h_k/ppy}$.

**Mispricing and allocation.** The market quotes $s_k = \delta\,PD^{Merton}_k(1+\pi)$
with $PD^{Merton}_k = \Phi(-DD_k)$; carry is $(s_k - \delta\,p_k)h$. Long-only
mean-variance with the one-factor Gaussian copula of default indicators; the
equal-weighted benchmark is simulated on the same scenarios.
""",
        defaults=LELAND_BASE,
        params_doc=LELAND_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("tax_rate", [0.0, 0.15, 0.25, 0.35]),
        code=PD_MOMENTS + MV_LONG_ONLY + COPULA_SIM + CREDIT_SIM + r'''
def root_exponent(p):
    """Positive root a1 of 1/2 sigma^2 a (a - 1) + (r - delta) a - r = 0 for every name."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    r, d = float(p.risk_free_rate), float(p.payout_rate)
    return 0.5 + (r - d) / sigma ** 2 + np.sqrt(((r - d) / sigma ** 2 - 0.5) ** 2 + 2.0 * r / sigma ** 2)


def coupon(p):
    """Annual coupon dollars of every name on a unit firm value."""
    return np.asarray(p.coupon_rate, dtype=float) * np.asarray(p.leverage, dtype=float)


def endogenous_barrier(p):
    """Leland smooth-pasting barrier V_B = a1 (1 - tau) C / (r (1 + a1)) of every name."""
    a1 = root_exponent(p)
    return a1 * (1.0 - float(p.tax_rate)) * coupon(p) / (float(p.risk_free_rate) * (1.0 + a1))


def equity_value(p, k, V):
    """Leland equity value of name k at firm value V (scalar or array)."""
    a1 = float(root_exponent(p)[k])
    r, tau = float(p.risk_free_rate), float(p.tax_rate)
    after_tax = (1.0 - tau) * float(coupon(p)[k]) / r
    v_b = float(endogenous_barrier(p)[k])
    V = np.asarray(V, dtype=float)
    return V - after_tax + (after_tax - v_b) * (V / v_b) ** (-a1)


def first_passage_survival(sigma, barrier, drift, t):
    """Black-Cox survival of a unit firm value above ``barrier`` for ``t`` years."""
    nu = drift - 0.5 * sigma ** 2
    b = np.log(barrier)
    hit = norm.cdf((b - nu * t) / (sigma * np.sqrt(t))) + np.exp(2.0 * nu * b / sigma ** 2) * norm.cdf((b + nu * t) / (sigma * np.sqrt(t)))
    return 1.0 - float(hit)


def annual_pd(p):
    """First-passage default probability over the horizon at the endogenous barrier."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    drift = float(p.asset_drift) - float(p.payout_rate)
    out = np.array([1.0 - first_passage_survival(s, b, drift, float(p.horizon))
                    for s, b in zip(sigma, endogenous_barrier(p))])
    return np.clip(out, 1e-10, 0.999)


def _hazard(p):
    return -np.log1p(-annual_pd(p)) / float(p.horizon)


def _period_pd(p):
    return -np.expm1(-_hazard(p) / float(p.ppy))


def market_pd(p):
    """Merton (default-at-maturity, at face value) probability used by the market."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return norm.cdf(-dd)


def quoted_spreads(p):
    return float(p.lgd) * market_pd(p) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted spreads (decimal), LGD and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)
''',
        extra_tests=r'''
def _equity_with_barrier(p, k, V, v_b):
    """Leland equity value of name k when the barrier is imposed exogenously at v_b."""
    a1 = float(model.root_exponent(p)[k])
    r, tau = float(p.risk_free_rate), float(p.tax_rate)
    after_tax = (1.0 - tau) * float(model.coupon(p)[k]) / r
    return V - after_tax + (after_tax - v_b) * (V / v_b) ** (-a1)


def test_equity_is_worth_nothing_at_the_barrier_and_pastes_smoothly() -> None:
    p = model.Params()
    for k in range(len(p.asset_vols)):
        v_b = float(model.endogenous_barrier(p)[k])
        assert abs(float(model.equity_value(p, k, v_b))) < 1e-12
        eps = 1e-5 * v_b
        slope = (model.equity_value(p, k, v_b + eps) - model.equity_value(p, k, v_b)) / eps
        assert abs(float(slope)) < 1e-3
        assert float(model.equity_value(p, k, 2.0)) > float(model.equity_value(p, k, 1.0))
        optimum = float(model.equity_value(p, k, 1.0))
        assert optimum >= _equity_with_barrier(p, k, 1.0, 1.25 * v_b) - 1e-12
        assert optimum >= _equity_with_barrier(p, k, 1.0, 0.8 * v_b) - 1e-12


def test_the_barrier_is_below_face_and_rises_with_the_coupon() -> None:
    p = model.Params()
    v_b = model.endogenous_barrier(p)
    assert np.all(v_b < np.asarray(p.leverage))
    higher = p.__class__(**{**model.DEFAULTS, "coupon_rate": tuple(1.2 * c for c in p.coupon_rate)})
    assert np.all(model.endogenous_barrier(higher) > v_b)
    assert np.all(model.annual_pd(higher) > model.annual_pd(p))
    no_tax = p.__class__(**{**model.DEFAULTS, "tax_rate": 0.0})
    assert np.all(model.endogenous_barrier(no_tax) > v_b)


def test_first_passage_probability_matches_a_brownian_simulation() -> None:
    p = model.Params()
    k = 1
    sigma, drift = float(p.asset_vols[k]), float(p.asset_drift) - float(p.payout_rate)
    barrier = float(model.endogenous_barrier(p)[k])
    rng = np.random.default_rng(21)
    n, m, dt = 40000, 240, 1.0 / 240
    # Broadie-Glasserman-Kou: a discretely monitored barrier sits at B exp(0.5826 sigma sqrt(dt))
    log_barrier = np.log(barrier) + 0.5826 * sigma * np.sqrt(dt)
    log_v = np.zeros(n)
    hit = np.zeros(n, dtype=bool)
    for _ in range(m):
        log_v += (drift - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        hit |= log_v <= log_barrier
    assert abs(hit.mean() - float(model.annual_pd(p)[k])) < 0.01
''',
        notes="""The Leland barrier here is the fixed-coupon optimum: the coupon
schedule is given and equity holders choose when to stop servicing it. The
endogenous coupon choice of Leland-Toft (1996) — where the barrier also feeds
back into the optimal capital structure — is the natural extension. Coupons are
illustrative and are chosen so that barriers sit between 40% and 80% of firm
value.""",
    ),
    dict(
        index=34,
        family="credit",
        slug="stochastic-rate-merton-stv",
        title="Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer)",
        summary="""Prices default when the firm's floating-rate debt rolls up at a
stochastic short rate (Vasicek) instead of a constant one, the
Shimko-Tejima-Van Deventer extension of Merton: default occurs if the terminal
asset value falls below the face value compounded at the realised short rate,
and firms whose asset values react to rate moves (a duration mismatch measured
by a rate beta) face extra dispersion of the log-coverage ratio. The mean and
variance of the integrated Vasicek rate have closed forms, so the default
probability is a one-line normal CDF. The market quotes spreads from a
Merton distance to default that assumes one uniform rate sensitivity for all
firms; the model, which knows each
name's true rate sensitivity, finds the names the market believes to be
rate-exposed overcharged and tilts the mean-variance book towards them.""",
        math=r"""
**Stochastic rates.** The short rate is Vasicek, $dr = \kappa(\theta - r)dt + \sigma_r dW_r$,
so the realised money-market return over $[0,T]$ is $e^{I_T}$ with
$I_T = \int_0^T r_s\,ds$ Gaussian,

$$
\mathbb E[I_T] = \theta T + (r_0-\theta)\frac{1-e^{-\kappa T}}{\kappa}, \qquad
\mathrm{Var}(I_T) = \frac{\sigma_r^2}{\kappa^2}\Big[T - 2\frac{1-e^{-\kappa T}}{\kappa} + \frac{1-e^{-2\kappa T}}{2\kappa}\Big].
$$

**Default condition.** With floating-rate liabilities the firm defaults at $T$
if $V_T < F\,e^{I_T}$, i.e. if the log-coverage $X = \ln V_T - \ln F - I_T < 0$.
A rate-sensitive firm has $\ln V_T = \ln V_0 + (\mu - \sigma^2/2)T + \sigma W_T - \beta\,(I_T - \mathbb E[I_T])$,
hence

$$
X \sim N\Big(\ln\tfrac{V_0}{F} + (\mu - \tfrac12\sigma^2)T - \mathbb E[I_T],\ \ \sigma^2 T + \beta^2\,\mathrm{Var}(I_T)\Big),
\qquad PD = \Phi\!\Big(-\frac{\ln(V_0/F) + (\mu-\sigma^2/2)T - \mathbb E[I_T]}{\sqrt{\sigma^2 T + \beta^2\mathrm{Var}(I_T)}}\Big).
$$

**Mispricing.** The market sets $DD^{mkt}_k$ with a uniform rate sensitivity
$\bar\beta$ for every name (a duration mismatch of its own making) and quotes
$s_k = \delta\,PD^{mkt}_k(1+\pi)$. Names with $\beta_k < \bar\beta$ are
overcharged, names with $\beta_k > \bar\beta$ undercharged, and the gap is
largest for low-volatility names where the rate term dominates the dispersion.

**Allocation.** Long-only mean-variance with the one-factor Gaussian copula of
default indicators; the benchmark holds every name at equal weight on the same
scenarios. With $\theta = r_0$ the curve is flat and the entire
model-versus-market gap comes from the rate sensitivity $\beta$.
""",
        defaults=STV_BASE,
        params_doc=STV_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("rate_vol", [0.010, 0.030, 0.050, 0.080]),
        code=PD_MOMENTS + MV_LONG_ONLY + COPULA_SIM + CREDIT_SIM + r'''
def integrated_rate_moments(kappa, sigma_r, r0, theta, T):
    """Mean and variance of the integrated short rate int_0^T r_s ds under Vasicek."""
    decay = 1.0 - np.exp(-kappa * T)
    mean = theta * T + (r0 - theta) * decay / kappa
    var = sigma_r ** 2 / kappa ** 2 * (T - 2.0 * decay / kappa + (1.0 - np.exp(-2.0 * kappa * T)) / (2.0 * kappa))
    return float(mean), float(var)


def log_coverage_dispersion(p, beta=None):
    """Standard deviation of the log-coverage X over the horizon; ``beta`` defaults to the model's sensitivities."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    beta = np.asarray(p.rate_beta, dtype=float) if beta is None else np.broadcast_to(np.asarray(beta, dtype=float), sigma.shape)
    T = float(p.horizon)
    _, var = integrated_rate_moments(float(p.rate_kappa), float(p.rate_vol), float(p.rate_now), float(p.rate_mean), T)
    return np.sqrt(sigma ** 2 * T + beta ** 2 * var)


def model_distance_to_default(p):
    """Distance to default with stochastic rates and the name-specific rate sensitivity."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    T = float(p.horizon)
    mean_i, _ = integrated_rate_moments(float(p.rate_kappa), float(p.rate_vol), float(p.rate_now), float(p.rate_mean), T)
    numerator = -np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * T - mean_i
    return numerator / log_coverage_dispersion(p)


def annual_pd(p):
    return np.clip(norm.cdf(-model_distance_to_default(p)), 1e-10, 0.999)


def _hazard(p):
    return -np.log1p(-annual_pd(p)) / float(p.horizon)


def _period_pd(p):
    return -np.expm1(-_hazard(p) / float(p.ppy))


def market_distance_to_default(p):
    """Distance to default the market uses: the uniform rate sensitivity ``market_rate_beta`` for every name."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    T = float(p.horizon)
    mean_i, _ = integrated_rate_moments(float(p.rate_kappa), float(p.rate_vol), float(p.rate_now), float(p.rate_mean), T)
    numerator = -np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * T - mean_i
    return numerator / log_coverage_dispersion(p, float(p.market_rate_beta))


def market_pd(p):
    return norm.cdf(-market_distance_to_default(p))


def quoted_spreads(p):
    return float(p.lgd) * market_pd(p) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted spreads (decimal), LGD and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)
''',
        extra_tests=r'''
def test_integrated_rate_moments_match_a_vasicek_simulation() -> None:
    p = model.Params()
    kappa, sig, r0, th, T = float(p.rate_kappa), float(p.rate_vol), float(p.rate_now), float(p.rate_mean), 1.0
    rng = np.random.default_rng(4)
    n, m, dt = 20000, 200, T / 200
    r = np.full(n, r0)
    integral = np.zeros(n)
    for _ in range(m):
        r = r + kappa * (th - r) * dt + sig * np.sqrt(dt) * rng.standard_normal(n)
        integral += r * dt
    mean, var = model.integrated_rate_moments(kappa, sig, r0, th, T)
    assert abs(integral.mean() - mean) < 0.002
    assert abs(integral.var() - var) < 0.25 * var


def test_deterministic_rates_recover_the_merton_distance_to_default() -> None:
    p = model.Params()
    flat = p.__class__(**{**model.DEFAULTS, "rate_vol": 0.0})
    sigma = np.asarray(flat.asset_vols, dtype=float)
    leverage = np.asarray(flat.leverage, dtype=float)
    T = float(flat.horizon)
    dd = (-np.log(leverage) + (flat.asset_drift - 0.5 * sigma ** 2 - flat.rate_now) * T) / (sigma * np.sqrt(T))
    assert np.allclose(model.model_distance_to_default(flat), dd, rtol=1e-12)
    assert np.allclose(model.market_distance_to_default(flat), dd, rtol=1e-12)


def test_rate_sensitivity_raises_the_default_probability_symmetrically() -> None:
    p = model.Params()
    insensitive = p.__class__(**{**model.DEFAULTS, "rate_beta": (0.0,) * len(p.rate_beta)})
    assert np.all(model.annual_pd(p) >= model.annual_pd(insensitive))
    negative = p.__class__(**{**model.DEFAULTS, "rate_beta": tuple(-b for b in p.rate_beta)})
    assert np.allclose(model.annual_pd(negative), model.annual_pd(p))
    uniform = p.__class__(**{**model.DEFAULTS, "rate_beta": (float(p.market_rate_beta),) * len(p.rate_beta)})
    assert np.allclose(model.annual_pd(uniform), model.market_pd(uniform))
    assert np.all(model.market_pd(p) >= model.annual_pd(p) - 1e-12)
''',
        notes="""The rate volatility (3%) and sensitivities are deliberately large so
that the rate term is visible next to asset volatilities of 10-45%; with
market-calibrated values the effect concentrates in the low-volatility IG
names. A sloped curve ($\theta \ne r_0$) shifts all distances to default
through $\mathbb E[I_T]$ without changing the model-versus-market gap.""",
    ),
    dict(
        index=35,
        family="credit",
        slug="cox-proportional-hazards-credit-scoring",
        title="Cox Proportional-Hazards Credit Scoring Portfolio",
        summary="""Estimates a Cox proportional-hazards credit model on a simulated
panel of firms with censored default times: the default intensity is a
baseline hazard times the exponential of a linear combination of leverage,
volatility and profitability, and the coefficients are fitted by maximising
the partial likelihood. The
portfolio names are then priced with the fitted hazards while the market's
scorecard differentiates names by leverage alone (holding the other covariates
at their sample means). The model's mean-variance book overweights the
profitable, low-volatility names the market overcharges and underweights the
loss-making, volatile names it underprices; the equal-weighted benchmark is
simulated on the same Gaussian-copula default scenarios.""",
        math=r"""
**Proportional hazards.** For firm $i$ with covariates $x_i$ the default
intensity is $h(t \mid x_i) = h_0 \exp(\beta^\top x_i)$. With $D$ the set of
defaults, $t_i$ the observed time and $R_i = \{j : t_j \ge t_i\}$ the risk set,
Cox's partial likelihood is

$$
\ell(\beta) = \sum_{i \in D}\Big[\beta^\top x_i - \ln\sum_{j\in R_i} e^{\beta^\top x_j}\Big],
$$

maximised with BFGS from $\beta = 0$. The estimation panel is simulated from
the true model with uniform censoring: $T_i \sim \mathrm{Exp}(h_i)$,
$C_i \sim U[c_{\min}, c_{\max}]$, observed $\min(T_i, C_i)$ and a default
indicator $T_i \le C_i$.

**Pricing.** The portfolio names' annual default probabilities are
$1 - e^{-h_k}$ with $h_k$ from the fitted coefficients, and the per-period
probability is $1 - e^{-h_k/ppy}$. The market quotes
$s_k = \delta\,(1 - e^{-h^{mkt}_k})(1+\pi)$ where $h^{mkt}_k$ plugs the
portfolio name's leverage into the model with volatility and profitability
frozen at the panel means, so $s_k$ ignores two thirds of the information.

**Allocation.** Long-only mean-variance with the one-factor Gaussian copula of
default indicators generated with the *true* hazards; the benchmark is the
equal-weighted book on the same scenarios.
""",
        defaults=COX_BASE,
        params_doc=COX_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("risk_premium", [0.25, 0.50, 0.75, 1.00]),
        code=MV_LONG_ONLY + COPULA_SIM + CREDIT_SIM + r'''
_FIT_CACHE: dict = {}


def panel_covariates(p):
    """Simulated estimation panel: covariates (M, 3), observed times and default indicators."""
    rng = np.random.default_rng(int(p.panel_seed))
    ranges = np.asarray(p.covariate_ranges, dtype=float)
    X = rng.uniform(ranges[:, 0], ranges[:, 1], size=(int(p.panel_size), ranges.shape[0]))
    hazard = float(p.base_hazard) * np.exp(X @ np.asarray(p.beta_true, dtype=float))
    time = rng.exponential(1.0 / hazard)
    censor = rng.uniform(float(p.censor_min), float(p.censor_max), size=hazard.size)
    return X, np.minimum(time, censor), time <= censor


def negative_partial_log_likelihood(beta, X, time, event):
    """Minus the Cox partial log-likelihood (continuous time, no ties)."""
    eta = X @ np.asarray(beta, dtype=float)
    d = np.where(event)[0]
    at_risk = time[None, :] >= time[d][:, None]
    log_sum = np.log((np.exp(eta)[None, :] * at_risk).sum(axis=1))
    return -float((eta[d] - log_sum).sum())


def fit_coefficients(p):
    """Maximum partial-likelihood coefficients (cached per panel)."""
    key = (int(p.panel_seed), int(p.panel_size), float(p.base_hazard), tuple(p.beta_true),
           tuple(tuple(r) for r in p.covariate_ranges), float(p.censor_min), float(p.censor_max))
    if key not in _FIT_CACHE:
        X, time, event = panel_covariates(p)
        res = minimize(negative_partial_log_likelihood, np.zeros(X.shape[1]), args=(X, time, event),
                       method="BFGS", options={"gtol": 1e-8})
        _FIT_CACHE[key] = res.x
    return _FIT_CACHE[key]


def portfolio_covariates(p):
    return np.column_stack([np.asarray(p.leverage, dtype=float), np.asarray(p.asset_vols, dtype=float),
                            np.asarray(p.profitability, dtype=float)])


def fitted_hazard(p):
    """Annual default hazard of every portfolio name under the fitted Cox model."""
    return float(p.base_hazard) * np.exp(portfolio_covariates(p) @ fit_coefficients(p))


def market_hazard(p):
    """Hazard the market uses: true coefficients on leverage, other covariates frozen at the panel means."""
    ranges = np.asarray(p.covariate_ranges, dtype=float)
    means = 0.5 * (ranges[:, 0] + ranges[:, 1])
    beta = np.asarray(p.beta_true, dtype=float)
    return float(p.base_hazard) * np.exp(beta[0] * np.asarray(p.leverage, dtype=float) + beta[1] * means[1] + beta[2] * means[2])


def true_hazard(p):
    return float(p.base_hazard) * np.exp(portfolio_covariates(p) @ np.asarray(p.beta_true, dtype=float))


def _period_pd(p):
    """Per-period default probability under the true (data-generating) hazards."""
    return -np.expm1(-true_hazard(p) / float(p.ppy))


def _moments(p):
    """Per-period moments under the fitted Cox hazards, i.e. the model's view."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = -np.expm1(-fitted_hazard(p) / float(p.ppy))
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (float(p.mtm_vol) ** 2) * h * np.eye(s.size)
    return mu, S


def quoted_spreads(p):
    return float(p.lgd) * (-np.expm1(-market_hazard(p))) * (1.0 + float(p.risk_premium))


def _spread_lgd_h(p):
    """Quoted spreads (decimal), LGD and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)
''',
        extra_tests=r'''
def test_partial_likelihood_recovers_the_coefficients_and_beats_the_truth() -> None:
    p = model.Params()
    beta_hat = model.fit_coefficients(p)
    truth = np.asarray(p.beta_true, dtype=float)
    assert np.all(np.abs(beta_hat - truth) < 1.25)
    X, time, event = model.panel_covariates(p)
    assert model.negative_partial_log_likelihood(beta_hat, X, time, event) <= \
        model.negative_partial_log_likelihood(truth, X, time, event) + 1e-9
    assert beta_hat[0] > 0.0 and beta_hat[1] > 0.0 and beta_hat[2] < 0.0


def test_the_panel_reproduces_the_cox_survival_function() -> None:
    p = model.Params()
    X, time, event = model.panel_covariates(p)
    hazard = float(p.base_hazard) * np.exp(X @ np.asarray(p.beta_true, dtype=float))
    t = float(p.censor_min)
    expected = float(np.mean(1.0 - np.exp(-hazard * t)))
    assert abs(float(np.mean(time <= t)) - expected) < 0.02
    assert 0.1 < float(event.mean()) < 0.5


def test_the_market_scorecard_ignores_profitability_and_volatility() -> None:
    p = model.Params()
    h_mkt = model.market_hazard(p)
    order = np.argsort(np.asarray(p.leverage))
    assert np.all(np.diff(h_mkt[order]) >= 0.0) and np.all(np.diff(h_mkt[order][::2]) > 0.0)
    shocked = p.__class__(**{**model.DEFAULTS, "profitability": tuple(v - 0.1 for v in p.profitability)})
    assert np.all(model.market_hazard(shocked) == h_mkt)
    assert np.all(model.fitted_hazard(shocked) > model.fitted_hazard(p))
''',
        notes="""The panel is simulated from the same proportional-hazards
model that prices the portfolio, so the only estimation error is sampling
noise (about 330 defaults on 1200 firms). With real data the model would be
refit quarterly and the coefficient uncertainty carried into the allocation.""",
    ),
]
