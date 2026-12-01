"""Credit Derivative Optimization — models 03 to 06."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, COPULA_SIM

SPECS = [
    # ------------------------------------------------------------------ 03
    dict(
        index=3,
        family="credit",
        slug="black-cox-first-passage",
        title="Black-Cox First-Passage Credit Portfolio",
        summary="""Replaces the Merton 'default only at horizon' assumption with the
Black-Cox (1976) first-passage model: the obligor defaults the moment its asset
value touches a safety-covenant barrier, which strictly raises default
probabilities for every obligor and therefore the yield required to hold the
bond. The closed-form survival probability feeds a long-only mean-variance
allocation across the ten obligors.""",
        math=r"""
**First-passage default.** Asset value follows $dV = \mu V\,dt + \sigma V\,dW$
and default occurs at the first hitting time of the barrier
$B_k = \kappa F_k$, where $\kappa$ is the safety covenant and $F_k = L_k V_k$
the face value of debt. The survival probability over horizon $\tau$ is

$$
S_k(\tau) = \Phi\!\left(\frac{\ln(V_k/B_k) + (\mu-\tfrac12\sigma_k^2)\tau}{\sigma_k\sqrt\tau}\right)
- \left(\frac{B_k}{V_k}\right)^{2\mu/\sigma_k^2 - 1}
 \Phi\!\left(\frac{\ln(B_k/V_k) + (\mu-\tfrac12\sigma_k^2)\tau}{\sigma_k\sqrt\tau}\right),
$$

so $P_k = 1 - S_k(\tau) > \Phi(-\mathrm{DD}_k)$: a barrier that can be touched
*before* the horizon always defaults at least as often as a terminal test.
Because $V_k = 1$ and $F_k = L_k$, only the ratio $B_k/V_k = \kappa L_k$ enters.

The annual probability is converted to the per-period probability through the
implied hazard $\lambda_k = -\ln(1-P_k)/\tau$, $p_k = 1-e^{-\lambda_k h}$, and
defaults are simulated with a one-factor Gaussian copula
$a_k = \sqrt\rho Z + \sqrt{1-\rho}\,\varepsilon_k$, default iff $a_k < -\Phi^{-1}(1-p_k)$.

**Optimisation.** $\max_{\mathbf w}\ \mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
with $\mu_k = s_k h - p_k\,\mathrm{LGD}$ and
$\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\,\mathrm{diag}(\mathbf s^2) + \sigma^2_{\text{mtm}} h I$,
$s_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$, subject to $\sum w_k = 1$, $0\le w_k\le w_{\max}$.
""",
        defaults={**BASE, **CREDIT, "covenant": 0.90},
        params_doc={**CREDIT_DOC, "covenant": "Safety covenant: barrier = covenant * debt face value."},
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("covenant", [0.80, 0.90, 1.00, 1.10]),
        code=MV_LONG_ONLY + COPULA_SIM + r'''
def _barrier(p):
    """Safety-covenant barrier as a fraction of asset value: B = kappa * F."""
    return float(p.covenant) * np.asarray(p.leverage, dtype=float)


def _survival(sigma, barrier, mu, tau):
    """Black-Cox survival probability of a GBM with an absorbing lower barrier."""
    s = sigma * np.sqrt(tau)
    drift = mu - 0.5 * sigma ** 2
    d_up = (np.log(1.0 / barrier) + drift * tau) / s
    d_dn = (np.log(barrier) + drift * tau) / s
    exponent = 2.0 * mu / sigma ** 2 - 1.0
    return norm.cdf(d_up) - barrier ** exponent * norm.cdf(d_dn)


def _first_passage_pd(p):
    """Annual first-passage PD, per-period PD and implied hazard per obligor."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    tau = float(p.horizon)
    h = 1.0 / float(p.ppy)
    pd_annual = np.clip(1.0 - _survival(sigma, _barrier(p), p.asset_drift, tau), 1e-10, 0.999)
    hazard = -np.log1p(-pd_annual) / tau
    return pd_annual, -np.expm1(-hazard * h), hazard


def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def _merton_pd(p):
    """Terminal-horizon Merton PD, reported for comparison with the barrier PD."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return norm.cdf(-dd)


def _moments(p):
    """Per-period mean vector and one-factor covariance implied by barrier PDs."""
    spread, lgd, h = _spread_lgd_h(p)
    _, pd, _ = _first_passage_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the first-passage portfolio under a Gaussian copula."""
    spread, lgd, h = _spread_lgd_h(p)
    pd_annual, pd, hazard = _first_passage_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    r = (w @ spread) * h + noise - losses["model"]
    rb = (wb @ spread) * h + noise - losses["bench"]
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_annual_weighted": float(w @ pd_annual),
            "PD_merton_weighted": float(w @ _merton_pd(p)),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "UL_annual": float(losses["model"].std() * np.sqrt(p.ppy)),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_first_passage_dominates_merton_when_the_barrier_is_the_face_value() -> None:
    """With B = F the event 'touch the barrier' contains 'finish below F'."""
    pd_fp, _, _ = model._first_passage_pd(model.Params(**{**model.DEFAULTS, "covenant": 1.0}))
    merton = model._merton_pd(model.Params())
    assert np.all(pd_fp >= merton - 1e-12)


def test_a_higher_barrier_raises_the_default_probability() -> None:
    low = model._first_passage_pd(model.Params(**{**model.DEFAULTS, "covenant": 0.70}))[0]
    high = model._first_passage_pd(model.Params(**{**model.DEFAULTS, "covenant": 1.15}))[0]
    assert np.all(high > low)


def test_survival_probability_is_in_the_unit_interval() -> None:
    sigma = np.asarray(model.DEFAULTS["asset_vols"], dtype=float)
    barrier = 0.9 * np.asarray(model.DEFAULTS["leverage"], dtype=float)
    surv = model._survival(sigma, barrier, model.DEFAULTS["asset_drift"], 1.0)
    assert np.all((surv > 0.0) & (surv < 1.0))


def test_survival_of_a_far_away_barrier_is_close_to_one() -> None:
    sigma = np.asarray(model.DEFAULTS["asset_vols"], dtype=float)
    surv = model._survival(sigma, np.full(sigma.size, 1e-6), 0.0, 1.0)
    assert np.all(surv > 0.98)
''',
    ),
    # ------------------------------------------------------------------ 04
    dict(
        index=4,
        family="credit",
        slug="jarrow-turnbull-reduced-form",
        title="Jarrow-Turnbull Reduced-Form Intensity Portfolio",
        summary="""Takes the observed credit spreads as given and inverts the
Jarrow-Turnbull (1995) reduced-form pricing formula to recover each obligor's
risk-neutral default intensity, then scales it by a per-name risk-premium
multiple to obtain physical default times. Default times are drawn *exactly*
from exponentials with a lognormal frailty, so the model reproduces the observed
term structure of spreads and only differs from the market in the risk premium
it assigns to each name.""",
        math=r"""
**Reduced-form pricing.** Under the Jarrow-Turnbull recovery-of-par model a
defaultable zero-coupon bond with recovery $\delta$ and risk-neutral intensity
$\lambda^{\mathbb Q}_k$ is worth

$$
P_k(0,\tau) = e^{-r\tau}\left[\delta + (1-\delta)e^{-\lambda^{\mathbb Q}_k \tau}\right] = e^{-(r+s_k)\tau},
$$

where $s_k$ is the observed credit spread. Equating the two expressions and
solving for the intensity gives the *spread-implied risk-neutral hazard*

$$
\lambda^{\mathbb Q}_k \;=\; -\frac{1}{\tau}\ln\!\left(\frac{e^{-s_k\tau}-\delta}{1-\delta}\right).
$$

**Physical default times.** The risk-neutral intensity is scaled by the
name-specific risk-premium multiple $m_k$ to obtain the physical intensity
$\lambda_k = m_k\lambda^{\mathbb Q}_k$. Default times are drawn exactly from

$$
\tau_k \sim \mathrm{Exp}\!\left(\lambda_k\, e^{\sigma_F Z_n - \sigma_F^2/2}\right),
\qquad Z_n \sim N(0,1),
$$

so a scenario-wide lognormal frailty induces default correlation, with
$P(\tau_k \le \tau) = 1 - e^{-\lambda_k \tau}$ and tail dependence controlled
by $\sigma_F$. Expected loss per period is $p_k\,\mathrm{LGD}$ with
$p_k = 1-e^{-\lambda_k h}$.

**Optimisation.** Long-only mean-variance on $\mu_k = s_k h - p_k\mathrm{LGD}$
and the frailty-induced covariance
$\Sigma = \mathbf s\mathbf s^\top\,(e^{\sigma_F^2}-1) + \mathrm{diag}(\mathbf s^2) + \sigma^2_{\text{mtm}} h I$
with $s_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$.
""",
        defaults={
            **BASE,
            **CREDIT,
            "recovery": 0.55,
            "frailty_vol": 0.6,
            "premium_multiple": (0.80, 0.98, 0.75, 1.00, 0.45, 1.00, 0.30, 0.99, 0.40, 1.00),
            "max_renewals": 3,
        },
        params_doc={
            **CREDIT_DOC,
            "recovery": "Recovery of par in the Jarrow-Turnbull pricing formula.",
            "frailty_vol": "Volatility of the lognormal scenario frailty (drives default correlation).",
            "premium_multiple": "Physical over risk-neutral intensity of each obligor (cheap names below one).",
            "max_renewals": "Maximum number of defaults simulated per obligor over the horizon.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("frailty_vol", [0.3, 0.6, 0.9, 1.2]),
        code=MV_LONG_ONLY + r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, 1.0 - float(p.recovery), 1.0 / float(p.ppy)


def _risk_neutral_hazard(p):
    """Jarrow-Turnbull intensity implied by the observed credit spreads."""
    spread, _, _ = _spread_lgd_h(p)
    tau = float(p.horizon)
    rec = float(p.recovery)
    inner = np.clip((np.exp(-spread * tau) - rec) / (1.0 - rec), 1e-8, 1.0)
    return -np.log(inner) / tau


def _physical_hazard(p):
    """Physical default intensity: risk-neutral hazard times the risk premium."""
    return np.asarray(p.premium_multiple, dtype=float) * _risk_neutral_hazard(p)


def _period_pd(p):
    """Per-period default probability implied by the physical intensity."""
    hazard = _physical_hazard(p)
    return -np.expm1(-hazard / float(p.ppy))


def _moments(p):
    """Per-period moments including the frailty-induced default covariance.

    With a lognormal frailty the per-period default probability is random with
    Var(p_k) ~= p_k^2 (exp(sigma_F^2) - 1), so the common part of the loss
    covariance is driven by LGD * p_k rather than by the Bernoulli dispersion
    sqrt(p(1-p)), which only contributes to the diagonal.
    """
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    f = float(p.frailty_vol)
    common = lgd * pd
    S = (np.exp(f ** 2) - 1.0) * np.outer(common, common)
    S += np.diag(lgd ** 2 * pd * (1.0 - pd))
    S += (p.mtm_vol ** 2) * h * np.eye(pd.size)
    return mu, S


def _default_periods(p, rng, hazard, n):
    """Default periods of a truncated renewal process, shape (R, n, K).

    Inter-default times are exponential with the scenario frailty multiplying
    the intensity, so the number of defaults of an obligor over the horizon is
    (approximately) Poisson with a random common rate.
    """
    f = float(p.frailty_vol)
    frailty = np.exp(f * rng.standard_normal((n, 1)) - 0.5 * f ** 2)
    rate = hazard[None, :] * frailty
    h = 1.0 / float(p.ppy)
    gaps = rng.exponential(scale=1.0, size=(int(p.max_renewals), n, hazard.size)) / rate[None, :, :]
    times = np.cumsum(gaps, axis=0)
    return np.floor(times / h).astype(int)


def simulate(p, rng):
    """Simulate the reduced-form portfolio: spread carry minus renewal defaults."""
    spread, lgd, h = _spread_lgd_h(p)
    hazard = _physical_hazard(p)
    w = optimal_weights(p)
    K = hazard.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    periods = _default_periods(p, rng, hazard, n)
    valid = periods < T
    loss = np.zeros((T, n))
    loss_b = np.zeros((T, n))
    r_idx, n_idx, k_idx = np.nonzero(valid)
    when = periods[valid]
    np.add.at(loss, (when, n_idx), w[k_idx] * lgd)
    np.add.at(loss_b, (when, n_idx), wb[k_idx] * lgd)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    rn = _risk_neutral_hazard(p)
    return Outcome(
        r=(w @ spread) * h + noise - loss,
        rb=(wb @ spread) * h + noise - loss_b,
        w=w,
        extra={
            "hazard_Q_weighted": float(w @ rn),
            "hazard_P_weighted": float(w @ hazard),
            "EL_annual": float(loss.mean() * p.ppy),
            "UL_annual": float(loss.std() * np.sqrt(p.ppy)),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_risk_neutral_hazard_is_monotone_in_the_spread() -> None:
    """A wider spread must imply a higher risk-neutral default intensity."""
    hazard = model._risk_neutral_hazard(model.Params())
    spreads = np.asarray(model.DEFAULTS["spreads"], dtype=float)
    order = np.argsort(spreads)
    assert np.all(np.diff(hazard[order]) > 0.0)


def test_pricing_formula_round_trips() -> None:
    """Re-pricing with the inverted hazard must reproduce the input spread."""
    spread, _, _ = model._spread_lgd_h(model.Params())
    rec = float(model.DEFAULTS["recovery"])
    tau = float(model.DEFAULTS["horizon"])
    lam = model._risk_neutral_hazard(model.Params())
    implied = -np.log(rec + (1.0 - rec) * np.exp(-lam * tau)) / tau
    assert np.allclose(implied, spread, atol=1e-10)


def test_physical_intensity_is_the_risk_neutral_one_times_the_multiple() -> None:
    hazard_p = model._physical_hazard(model.Params())
    hazard_q = model._risk_neutral_hazard(model.Params())
    multiple = np.asarray(model.DEFAULTS["premium_multiple"], dtype=float)
    assert np.allclose(hazard_p, multiple * hazard_q)
    assert np.all(hazard_p <= hazard_q + 1e-12)
''',
    ),
    # ------------------------------------------------------------------ 05
    dict(
        index=5,
        family="credit",
        slug="cir-stochastic-hazard",
        title="CIR Stochastic-Hazard Credit Portfolio",
        summary="""Models the default intensity of every obligor as an affine function
of a single Cox-Ingersoll-Ross factor, so credit spreads are stochastic and
positively correlated. The CIR factor is simulated *exactly* with its
non-central chi-square transition law, which keeps intensities positive without
any discretisation bias, and the resulting time-varying default probabilities
drive both the allocation and the loss simulation.""",
        math=r"""
**Stochastic intensity.** A single CIR factor drives all default intensities:

$$
dX_t = \kappa(\theta - X_t)\,dt + \xi\sqrt{X_t}\,dW_t,
\qquad
\lambda_k(t) = a_k + b_k X_t \;\ge\; 0,
$$

with $a_k > 0$, $b_k \ge 0$. The CIR transition law over a step $h$ is *exact*:

$$
X_{t+h} \;=\; c\,\chi'^2_{d}(\nu), \qquad
c = \frac{\xi^2(1-e^{-\kappa h})}{4\kappa},\quad
d = \frac{4\kappa\theta}{\xi^2},\quad
\nu = \frac{X_t e^{-\kappa h}}{c},
$$

i.e. a non-central chi-square with $d$ degrees of freedom and non-centrality
$\nu$. Conditional on the factor path the per-period default probability is

$$
p_k(t) = 1 - e^{-\lambda_k(t)\,h},
$$

and because the factor is common to all obligors, defaults cluster exactly when
the credit cycle deteriorates. The conditional survival to $\tau$ is affine as
well, $P(\tau_k > \tau \mid X_0) = e^{A(\tau) + B(\tau)X_0}$.

**Allocation.** Long-only mean-variance with $\mu_k = s_k h - \bar p_k \mathrm{LGD}$
evaluated at the long-run factor level $\theta$, and the one-factor covariance
augmented by the intensity covariance
$\mathrm{Cov}(\lambda_j,\lambda_k) = b_j b_k\,\mathrm{Var}(X)$,
$\mathrm{Var}(X) = \theta\xi^2/(2\kappa)$.
""",
        defaults={
            **BASE,
            **CREDIT,
            "kappa": 1.20,
            "theta": 0.035,
            "cir_vol": 0.09,
            "hazard_base": (0.005, 0.004, 0.004, 0.003, 0.003, 0.002, 0.002, 0.001, 0.001, 0.001),
            "hazard_slope": (1.30, 1.05, 1.00, 0.85, 0.70, 0.60, 0.45, 0.35, 0.25, 0.15),
        },
        params_doc={
            **CREDIT_DOC,
            "kappa": "Mean-reversion speed of the CIR factor.",
            "theta": "Long-run level of the CIR factor.",
            "cir_vol": "Volatility of the CIR factor (Feller condition 2*kappa*theta > cir_vol^2).",
            "hazard_base": "Idiosyncratic default intensity of each obligor.",
            "hazard_slope": "Sensitivity of each obligor's intensity to the CIR factor.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import ncx2, norm",
        weights="long_only",
        risk_test=True,
        sweep=("theta", [0.015, 0.035, 0.055, 0.075]),
        code=MV_LONG_ONLY + r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def _cir_paths(p, rng, n, T):
    """Exact simulation of the CIR factor via its non-central chi-square law."""
    kappa, theta, xi = float(p.kappa), float(p.theta), float(p.cir_vol)
    h = 1.0 / float(p.ppy)
    c = xi ** 2 * (1.0 - np.exp(-kappa * h)) / (4.0 * kappa)
    dof = 4.0 * kappa * theta / xi ** 2
    x = np.full(n, theta)
    out = np.empty((T, n))
    for t in range(T):
        noncentrality = x * np.exp(-kappa * h) / c
        x = c * ncx2.rvs(dof, noncentrality, random_state=rng)
        out[t] = x
    return out


def _stationary_moments(p):
    """Long-run mean and variance of the CIR factor."""
    return float(p.theta), float(p.theta) * float(p.cir_vol) ** 2 / (2.0 * float(p.kappa))


def _mean_hazard(p):
    """Intensity of each obligor evaluated at the long-run factor level."""
    level, _ = _stationary_moments(p)
    return np.asarray(p.hazard_base, dtype=float) + np.asarray(p.hazard_slope, dtype=float) * level


def _moments(p):
    """Per-period moments including the intensity covariance of the CIR factor."""
    spread, lgd, h = _spread_lgd_h(p)
    _, var_x = _stationary_moments(p)
    hazard = _mean_hazard(p)
    slope = np.asarray(p.hazard_slope, dtype=float)
    pd = -np.expm1(-hazard * h)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    cov_int = np.outer(slope, slope) * var_x * h ** 2
    S = cov_int + np.diag(s ** 2) + (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Simulate the CIR factor and the resulting clustered defaults."""
    spread, lgd, h = _spread_lgd_h(p)
    base = np.asarray(p.hazard_base, dtype=float)
    slope = np.asarray(p.hazard_slope, dtype=float)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    x = _cir_paths(p, rng, n, T)
    hazard = base[None, :] + slope[None, :] * x[:, :, None]      # (T, n, K)
    loss = np.zeros((T, n))
    loss_b = np.zeros((T, n))
    for t in range(T):
        pd = -np.expm1(-hazard[t] * h)
        defaulted = (rng.random((n, K)) < pd).astype(float)
        loss[t] = defaulted @ (w * lgd)
        loss_b[t] = defaulted @ (wb * lgd)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=(w @ spread) * h + noise - loss,
        rb=(wb @ spread) * h + noise - loss_b,
        w=w,
        extra={
            "hazard_mean_weighted": float(w @ _mean_hazard(p)),
            "factor_mean": float(x.mean()),
            "factor_std": float(x.std()),
            "EL_annual": float(loss.mean() * p.ppy),
            "UL_annual": float(loss.std() * np.sqrt(p.ppy)),
        },
    )
''',
        extra_tests=r'''
def test_cir_factor_stays_positive_and_mean_reverts() -> None:
    rng = np.random.default_rng(3)
    paths = model._cir_paths(model.Params(n_paths=4000), rng, 4000, int(model.DEFAULTS["T"]))
    assert np.all(paths >= 0.0)
    assert abs(paths.mean() - model.DEFAULTS["theta"]) < 0.01


def test_higher_factor_level_raises_the_default_intensity() -> None:
    low = model._mean_hazard(model.Params(**{**model.DEFAULTS, "theta": 0.01}))
    high = model._mean_hazard(model.Params(**{**model.DEFAULTS, "theta": 0.08}))
    assert np.all(high > low)


def test_feller_condition_is_satisfied() -> None:
    """2*kappa*theta > cir_vol^2 keeps the CIR factor strictly positive."""
    p = model.Params()
    assert 2.0 * p.kappa * p.theta > p.cir_vol ** 2
''',
    ),
    # ------------------------------------------------------------------ 06
    dict(
        index=6,
        family="credit",
        slug="vasicek-single-factor-capital",
        title="Vasicek Single-Factor Economic-Capital Portfolio",
        summary="""Uses the Vasicek (1987) one-factor credit model in its
large-homogeneous-portfolio limit, where the whole loss distribution collapses
to a single formula, to compute expected loss, unexpected loss and 99.9%
economic capital analytically. Positions are then sized so that the book
maximises yield per unit of economic capital — the RAROC objective — and the
result is compared with an equal-weighted book on simulated Vasicek losses.""",
        math=r"""
**Vasicek one-factor loss.** Each obligor defaults when its standardised asset
return falls below $\Phi^{-1}(p_k)$, with $a_k = \sqrt\rho Z+\sqrt{1-\rho}\varepsilon_k$.
Conditional on the systematic factor $Z$ the probability of default is

$$
p_k(Z) = \Phi\!\left(\frac{\Phi^{-1}(p_k) - \sqrt{\rho}\,Z}{\sqrt{1-\rho}}\right),
$$

so the portfolio default rate of a large homogeneous portfolio is itself
$F^{-1}$-distributed and the $\alpha$-quantile of the loss fraction has the
closed form

$$
q_\alpha = \Phi\!\left(\frac{\Phi^{-1}(\bar p) + \sqrt{\rho}\,\Phi^{-1}(\alpha)}{\sqrt{1-\rho}}\right),
\qquad
\mathrm{EL} = \bar p\,\mathrm{LGD},\quad
\mathrm{EC}_{99.9} = \mathrm{LGD}\,(q_{0.999} - \bar p).
$$

**RAROC allocation.** With spread income $s_k$, expected loss
$\mathrm{EL}_k = p_k\mathrm{LGD}$ and idiosyncratic unexpected loss
$\mathrm{UL}_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$ the risk-adjusted return on
capital of obligor $k$ is

$$
\mathrm{RAROC}_k = \frac{s_k - \mathrm{EL}_k}{\mathrm{UL}_k},
$$

and the long-only mean-variance allocation
$\max_{\mathbf w}\mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
with $\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2)$
maximises portfolio RAROC for a given capital budget.
""",
        defaults={
            **BASE,
            **CREDIT,
            "capital_quantile": 0.999,
            "capital_ratio": 0.08,
        },
        params_doc={
            **CREDIT_DOC,
            "capital_quantile": "Confidence level of the economic-capital charge.",
            "capital_ratio": "Capital held per unit of unexpected loss (Basel-style).",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("correlation", [0.05, 0.15, 0.25, 0.35]),
        code=MV_LONG_ONLY + r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def _default_probability(p):
    """Annual Merton PD and its per-period counterpart."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    pd_annual = np.clip(norm.cdf(-dd), 1e-10, 0.999)
    hazard = -np.log1p(-pd_annual) / tau
    return pd_annual, -np.expm1(-hazard / float(p.ppy))


def _conditional_pd(p, z, pd_period):
    """Vasicek conditional default probability given the systematic factor."""
    rho = float(p.correlation)
    return norm.cdf((norm.ppf(pd_period)[None, :] - np.sqrt(rho) * z[:, None]) / np.sqrt(1.0 - rho))


def loss_quantile(p_bar, rho, alpha):
    """Closed-form alpha-quantile of the Vasicek portfolio loss fraction."""
    return norm.cdf((norm.ppf(p_bar) + np.sqrt(rho) * norm.ppf(alpha)) / np.sqrt(1.0 - rho))


def economic_capital(p, weights=None):
    """EL, 99.9% UL and economic capital of the (weighted) book."""
    spread, lgd, h = _spread_lgd_h(p)
    pd_annual, pd = _default_probability(p)
    w = np.full(pd.size, 1.0 / pd.size) if weights is None else np.asarray(weights, dtype=float)
    p_bar = float(w @ pd_annual)
    q = float(loss_quantile(p_bar, float(p.correlation), float(p.capital_quantile)))
    el = p_bar * lgd
    ul = (q - p_bar) * lgd
    return el, ul, float(p.capital_ratio) * ul, p_bar


def _moments(p):
    """Per-period moments used by the mean-variance allocation."""
    spread, lgd, h = _spread_lgd_h(p)
    _, pd = _default_probability(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Simulate Vasicek defaults period by period from the conditional PD."""
    spread, lgd, h = _spread_lgd_h(p)
    pd_annual, pd = _default_probability(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    loss = np.zeros((T, n))
    loss_b = np.zeros((T, n))
    for t in range(T):
        z = rng.standard_normal(n)
        cond = _conditional_pd(p, z, pd)
        defaulted = (rng.random((n, K)) < cond).astype(float)
        loss[t] = defaulted @ (w * lgd)
        loss_b[t] = defaulted @ (wb * lgd)
    el, ul, ec, p_bar = economic_capital(p, w)
    income = float(w @ spread)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=(w @ spread) * h + noise - loss,
        rb=(wb @ spread) * h + noise - loss_b,
        w=w,
        extra={
            "PD_annual_weighted": p_bar,
            "EL_annual": float(el),
            "UL_999": float(ul),
            "EC_999": float(ec),
            "RAROC": float((income - el) / max(ul, 1e-9)),
        },
    )
''',
        extra_tests=r'''
def test_vasicek_loss_quantile_is_monotone_in_the_confidence_level() -> None:
    p_bar, rho = 0.05, 0.15
    assert model.loss_quantile(p_bar, rho, 0.999) > model.loss_quantile(p_bar, rho, 0.99)


def test_higher_correlation_raises_economic_capital() -> None:
    low = model.economic_capital(model.Params(**{**model.DEFAULTS, "correlation": 0.05}))
    high = model.economic_capital(model.Params(**{**model.DEFAULTS, "correlation": 0.40}))
    assert high[1] > low[1]


def test_conditional_pd_is_in_the_unit_interval() -> None:
    pd_annual, pd = model._default_probability(model.Params())
    z = np.linspace(-4.0, 4.0, 41)
    cond = model._conditional_pd(model.Params(), z, pd)
    assert np.all((cond >= 0.0) & (cond <= 1.0))
''',
    ),
]
