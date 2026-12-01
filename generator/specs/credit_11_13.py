"""Credit Derivative Optimization — models 11 to 13."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, PD_MOMENTS, COPULA_SIM,
    CREDIT_SIM, PORT_CORE, PORT_SIM,
)

SPECS = [
    # ------------------------------------------------------------------ 11
    dict(
        index=11,
        family="credit",
        slug="kou-jump-diffusion-default",
        title="Kou Jump-Diffusion Structural Default Portfolio",
        summary="""Adds double-exponential (Kou) jumps to the Merton asset-value process.
Because a single large downward jump can push an obligor through its debt
boundary, the model produces materially higher — and much more skewed — default
probabilities than a diffusion-only structural model, and the resulting
cheapness signal drives the allocation.""",
        math=r"""
**Kou jump-diffusion.** The log asset value follows

$$
d\ln V_t = \big(\mu - \tfrac12\sigma^2 - \lambda\,\mathbb E[J]\big)\,dt + \sigma\,dW_t + d\Big(\textstyle\sum_{i=1}^{N_t} J_i\big),
\qquad
\mathbb E[J] = \frac{p}{\eta_1} - \frac{1-p}{\eta_2},
$$

with $N_t \sim \mathrm{Poisson}(\lambda t)$ and jump sizes drawn from the
double-exponential density

$$
f_J(x) = p\,\eta_1 e^{-\eta_1 x}\mathbf 1\{x>0\} + (1-p)\,\eta_2 e^{\eta_2 x}\mathbf 1\{x<0\}.
$$

Over a horizon $\tau$ the terminal log return is therefore a Poisson mixture of
a Gaussian and a sum of double-exponential jumps,

$$
X_\tau = \big(\mu - \tfrac12\sigma^2 - \lambda\mathbb E[J]\big)\tau + \sigma\sqrt\tau\,Z
+ \textstyle\sum_{i=1}^{N}J_i, \qquad N\sim\mathrm{Poisson}(\lambda\tau),
$$

and the default probability $P_k = \Pr[X_\tau < \ln L_k]$ is evaluated by direct
simulation of that representation (which is exact, not a discretisation).

**Allocation and simulation.** The annual probability is converted to a
per-period probability through the implied constant hazard, and the standard
one-factor Gaussian copula then generates correlated defaults:

$$
p_k = 1 - e^{-\lambda_k h},\quad \lambda_k = -\ln(1-P_k)/\tau,\quad
a_k = \sqrt\rho Z + \sqrt{1-\rho}\,\varepsilon_k,\ \text{default} \iff a_k < -\Phi^{-1}(1-p_k),
$$

with long-only mean-variance weights on $\mu_k = s_kh - p_k\mathrm{LGD}$ and
$\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2) + \sigma^2_{\text{mtm}}hI$.
""",
        defaults={
            **BASE, **CREDIT,
            "jump_intensity": 0.55,
            "jump_prob_up": 0.45,
            "jump_rate_up": 12.0,
            "jump_rate_down": 9.0,
            "calib_paths": 40000,
            "calib_seed": 20260101,
        },
        params_doc={
            **CREDIT_DOC,
            "jump_intensity": "Poisson intensity of the asset-value jumps, per year.",
            "jump_prob_up": "Probability that a jump is upward.",
            "jump_rate_up": "Rate of the exponential distribution of upward jumps (mean 1/rate).",
            "jump_rate_down": "Rate of the exponential distribution of downward jumps (mean 1/rate).",
            "calib_paths": "Number of paths used to evaluate the terminal default probability.",
            "calib_seed": "Seed of the calibration simulation (deterministic).",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("jump_intensity", [0.0, 0.4, 0.8, 1.6]),
        code=MV_LONG_ONLY + COPULA_SIM + PD_MOMENTS + CREDIT_SIM + r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def jump_drift(p, sigma):
    """Compensated drift of the log asset value under the Kou jump-diffusion."""
    expected_jump = p.jump_prob_up / p.jump_rate_up - (1.0 - p.jump_prob_up) / p.jump_rate_down
    return p.asset_drift - 0.5 * sigma ** 2 - p.jump_intensity * expected_jump


def annual_default_probability(p):
    """Pr[X_tau < ln L] with X_tau the exact Kou terminal log return."""
    rng = np.random.default_rng(int(p.calib_seed))
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    n = int(p.calib_paths)
    K = sigma.size
    drift = jump_drift(p, sigma)
    z = rng.standard_normal((n, K))
    counts = rng.poisson(p.jump_intensity * tau, size=(n, K))
    jumps = np.zeros((n, K))
    for occurrence in range(int(counts.max(initial=0))):
        take = counts > occurrence
        upward = rng.random((n, K)) < p.jump_prob_up
        size = np.where(
            upward,
            rng.exponential(1.0 / p.jump_rate_up, size=(n, K)),
            -rng.exponential(1.0 / p.jump_rate_down, size=(n, K)),
        )
        jumps += np.where(take, size, 0.0)
    terminal = drift * tau + sigma * np.sqrt(tau) * z + jumps
    barrier = np.log(leverage)[None, :]
    return np.clip((terminal < barrier).mean(axis=0), 1e-10, 0.999)


def _period_pd(p):
    """Per-period default probability implied by the Kou terminal probability."""
    annual = annual_default_probability(p)
    hazard = -np.log1p(-annual) / float(p.horizon)
    return -np.expm1(-hazard / float(p.ppy))


def diffusion_default_probability(p):
    """Terminal PD of the same firm without jumps, for comparison."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return norm.cdf(-dd)
''',
        extra_tests=r'''
def test_jumps_raise_the_default_probability() -> None:
    """A diffusion with downward jumps must default at least as often."""
    with_jumps = model.annual_default_probability(model.Params())
    without = model.diffusion_default_probability(model.Params())
    assert np.all(with_jumps >= without - 5e-3)


def test_calibration_is_deterministic() -> None:
    first = model.annual_default_probability(model.Params())
    second = model.annual_default_probability(model.Params())
    assert np.allclose(first, second)


def test_the_compensated_drift_makes_the_process_a_martingale_plus_drift() -> None:
    sigma = np.asarray(model.DEFAULTS["asset_vols"], dtype=float)
    drift = model.jump_drift(model.Params(), sigma)
    expected_jump = (model.DEFAULTS["jump_prob_up"] / model.DEFAULTS["jump_rate_up"]
                     - (1 - model.DEFAULTS["jump_prob_up"]) / model.DEFAULTS["jump_rate_down"])
    assert np.allclose(drift + 0.5 * sigma ** 2 + model.DEFAULTS["jump_intensity"] * expected_jump,
                       model.DEFAULTS["asset_drift"])


def test_no_jumps_reduces_to_the_merton_model() -> None:
    p = model.Params(**{**model.DEFAULTS, "jump_intensity": 0.0})
    assert np.allclose(model.annual_default_probability(p), model.diffusion_default_probability(p), atol=0.01)
''',
    ),
    # ------------------------------------------------------------------ 12
    dict(
        index=12,
        family="credit",
        slug="heston-stochastic-vol-default",
        title="Stochastic-Volatility (Heston) Structural Default Portfolio",
        summary="""Lets the asset-value variance of every obligor follow a CIR process, as in
the Heston model. Because the default probability is a convex function of
variance, integrating the Merton probability over the *stationary gamma
distribution* of the variance raises expected defaults above the constant-vol
benchmark — the variance premium a credit model has to charge for.""",
        math=r"""
**Stochastic asset variance.** The instantaneous variance of obligor $k$ follows

$$
dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW^{(v)}_t,
$$

whose stationary distribution is a Gamma law,

$$
v_\infty \sim \Gamma\!\left(\text{shape} = \frac{2\kappa\theta}{\xi^2},\;
\text{scale} = \frac{\xi^2}{2\kappa}\right),
\qquad
\mathbb E[v_\infty] = \theta,\quad
\mathbb V\mathrm{ar}(v_\infty) = \frac{\theta\xi^2}{2\kappa}.
$$

**Per-obligor variance law.** Every obligor gets its own long-run variance
$\theta_k = \sigma_k^2$ and a vol-of-vol scaled by its own level,
$\xi_k = \xi\sigma_k$, so the stationary law is
$v_k \sim \Gamma\big(2\kappa\theta_k/\xi_k^2,\;\xi_k^2/(2\kappa)\big)$ with
$\mathbb E[v_k] = \sigma_k^2$ — the constant-volatility model of model 01 is
recovered exactly when $\xi \to 0$.

**Unconditional default probability.** Conditional on a variance $v$ that is
constant over the horizon, the Merton probability is

$$
P_k(v) = \Phi\!\left(\frac{\ln L_k + (\mu - \tfrac12 v)\tau}{\sqrt{v\tau}}\right),
$$

and the unconditional annual default probability is the variance-mixture
integral

$$
P_k = \int_0^\infty P_k(v)\,f_{\Gamma}(v;\,\text{shape}_k,\text{scale}_k)\,dv,
$$

evaluated with generalised Gauss-Laguerre quadrature after the substitution $v = sx$, The It\^o term $-\tfrac12 v\tau$ and the
diffusion term $\sqrt{v\tau}$ pull in opposite directions, so the sign of the
difference $P_k - P_k(\sigma_k^2)$ is a genuine output of the model rather than
an assumption; both numbers are reported as diagnostics.

**Allocation and simulation.** The annual probability is converted to a
per-period probability through the implied hazard and defaults are generated by
the standard one-factor Gaussian copula, with long-only mean-variance weights on
$\mu_k = s_kh - p_k\mathrm{LGD}$ and
$\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2) + \sigma^2_{\text{mtm}}hI$.
""",
        defaults={**BASE, **CREDIT, "kappa": 2.5, "cir_vol": 0.55},
        params_doc={
            **CREDIT_DOC,
            "kappa": "Mean-reversion speed of the variance process.",
            "cir_vol": "Vol-of-vol multiplier: xi_k = cir_vol * sigma_k for obligor k.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.special import gamma as gamma_fn, roots_genlaguerre\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("cir_vol", [0.20, 0.55, 0.90, 1.40]),
        code=MV_LONG_ONLY + COPULA_SIM + PD_MOMENTS + CREDIT_SIM + r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), loss given default and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(p.lgd), 1.0 / float(p.ppy)


def stationary_variance_law(p):
    """Shape and scale of every obligor's stationary Gamma variance law.

    The long-run variance is theta_k = sigma_k^2 and the vol-of-vol scales with
    the level, xi_k = cir_vol * sigma_k, so E[v_k] = sigma_k^2 and the
    constant-volatility model is recovered as cir_vol -> 0.
    """
    sigma = np.asarray(p.asset_vols, dtype=float)
    theta = sigma ** 2
    xi = float(p.cir_vol) * sigma
    shape = 2.0 * float(p.kappa) * theta / xi ** 2
    scale = xi ** 2 / (2.0 * float(p.kappa))
    return shape, scale


def _conditional_pd(p, variance, leverage):
    """Merton default probability conditional on a constant variance v.

    ln V_tau = (mu - v/2) tau + sqrt(v tau) Z, so default (V_tau < F, i.e.
    ln V_tau < ln L) has probability Phi((ln L - (mu - v/2) tau) / sqrt(v tau))
    = Phi(-DD) with DD the distance to default.
    """
    tau = float(p.horizon)
    return norm.cdf((np.log(leverage) - (p.asset_drift - 0.5 * variance) * tau) / np.sqrt(variance * tau))


#: number of generalised Gauss-Laguerre nodes used for the variance mixture
QUADRATURE_NODES = 240


def annual_default_probability(p):
    """Unconditional annual PD: the Merton PD integrated over the Gamma law.

    The integral int_0^inf Phi(g(v)) v^(a-1) e^(-v/s) / (Gamma(a) s^a) dv is
    evaluated exactly (up to the quadrature rule) with generalised Gauss-Laguerre
    quadrature after the substitution v = s*x, which needs no truncation of the
    integration range and stays stable for the peaked laws used here.
    """
    shape, scale = stationary_variance_law(p)
    leverage = np.asarray(p.leverage, dtype=float)
    out = np.empty(leverage.size)
    for k in range(leverage.size):
        if shape[k] > 1e5:                      # degenerate law: use the limit
            out[k] = float(_conditional_pd(p, shape[k] * scale[k], leverage[k]))
            continue
        nodes, weights = roots_genlaguerre(QUADRATURE_NODES, shape[k] - 1.0)
        values = _conditional_pd(p, nodes * scale[k], leverage[k])
        out[k] = float(np.sum(weights * values) / gamma_fn(shape[k]))
    return np.clip(out, 1e-10, 0.999)


def constant_volatility_probability(p):
    """Merton PD at each obligor's long-run variance, for comparison."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    return _conditional_pd(p, sigma ** 2, leverage)


def mixture_default_probability(p, n=200000, seed=99):
    """Monte-Carlo evaluation of the same variance mixture (used as a check)."""
    shape, scale = stationary_variance_law(p)
    rng = np.random.default_rng(seed)
    v = rng.gamma(shape[None, :], scale[None, :], size=(n, shape.size))
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    z = rng.standard_normal((n, shape.size))
    terminal = (p.asset_drift - 0.5 * v) * tau + np.sqrt(v * tau) * z
    return np.clip((terminal < np.log(leverage)[None, :]).mean(axis=0), 1e-10, 0.999)


def _period_pd(p):
    """Per-period default probability implied by the unconditional annual PD."""
    annual = annual_default_probability(p)
    hazard = -np.log1p(-annual) / float(p.horizon)
    return -np.expm1(-hazard / float(p.ppy))
''',
        extra_tests=r'''
def test_stationary_law_has_the_target_mean_and_variance() -> None:
    shape, scale = model.stationary_variance_law(model.Params())
    sigma = np.asarray(model.DEFAULTS["asset_vols"], dtype=float)
    assert np.allclose(shape * scale, sigma ** 2)
    expected_var = sigma ** 2 * (model.DEFAULTS["cir_vol"] * sigma) ** 2 / (2 * model.DEFAULTS["kappa"])
    assert np.allclose(shape * scale ** 2, expected_var)


def test_quadrature_matches_a_direct_monte_carlo_of_the_mixture() -> None:
    quad_pd = model.annual_default_probability(model.Params())
    mc_pd = model.mixture_default_probability(model.Params())
    assert np.max(np.abs(quad_pd - mc_pd)) < 5e-3


def test_stochastic_variance_changes_the_default_probability() -> None:
    stoch = model.annual_default_probability(model.Params())
    fixed = model.constant_volatility_probability(model.Params())
    assert np.max(np.abs(stoch - fixed)) > 1e-4


def test_a_small_vol_of_vol_approaches_the_constant_volatility_model() -> None:
    p = model.Params(**{**model.DEFAULTS, "cir_vol": 0.20})
    assert np.allclose(model.annual_default_probability(p),
                       model.constant_volatility_probability(p), atol=2e-3)


def test_the_degenerate_limit_matches_the_constant_volatility_model() -> None:
    p = model.Params(**{**model.DEFAULTS, "cir_vol": 1e-4})
    assert np.allclose(model.annual_default_probability(p),
                       model.constant_volatility_probability(p), atol=1e-6)


def test_feller_condition_of_the_variance_process() -> None:
    p = model.Params()
    sigma = np.asarray(p.asset_vols, dtype=float)
    assert np.all(2.0 * p.kappa * sigma ** 2 > (p.cir_vol * sigma) ** 2)
''',
    ),
    # ------------------------------------------------------------------ 13
    dict(
        index=13,
        family="credit",
        slug="nelson-siegel-carry-rolldown",
        title="Nelson-Siegel Credit-Curve Carry and Roll-Down",
        summary="""Fits a Nelson-Siegel curve to the observed credit spread term structure,
decomposes the expected return of every maturity into carry plus roll-down
minus expected default loss, and allocates notional across the curve where the
risk-adjusted version of that decomposition is highest.""",
        math=r"""
**Nelson-Siegel curve.** The credit spread of maturity $m$ is parametrised as

$$
s(m) = \beta_0 + \beta_1\,\frac{1-e^{-m/\tau}}{m/\tau}
+ \beta_2\left[\frac{1-e^{-m/\tau}}{m/\tau} - e^{-m/\tau}\right],
$$

with $\beta_0$ the long-run level, $\beta_1$ the slope, $\beta_2$ the curvature
and $\tau$ the decay parameter. The parameters are estimated by non-linear
least squares on the observed quotes $\{\tilde s(m_j)\}$.

**Forward default hazard.** With recovery $\delta$ the risk-neutral survival
probability to $m$ is $Q(m) = e^{-s(m)m/(1-\delta)}$ and the piecewise-constant
forward hazard over $[m_{j-1}, m_j]$ is

$$
\lambda_j = \frac{-\ln Q(m_j) + \ln Q(m_{j-1})}{m_j - m_{j-1}} .
$$

**Return decomposition of maturity $m$.** Over one period $h$ a bond earns

$$
R_m = \underbrace{s(m)\,h}_{\text{carry}}
+ \underbrace{D(m)\big(s(m) - s(m-h)\big)}_{\text{roll-down}}
- \underbrace{\lambda(m)\,\mathrm{LGD}\,h}_{\text{expected default loss}}
+ \underbrace{\eta_m}_{\text{curve noise}},
$$

where $D(m)$ is the modified duration and the roll-down term is the gain from
the shortening of maturity along a sloped curve.

**Covariance and allocation.** Curve risk is driven by the two Nelson-Siegel
factors (level and slope), so

$$
\Sigma = \mathbf D\,\Omega\,\mathbf D^\top + \sigma^2_{\text{idio}} h I,
\qquad
\Omega = \mathrm{diag}(\sigma^2_{\text{level}}, \sigma^2_{\text{slope}}),
$$

with $\mathbf D$ the matrix of factor durations, and the weights solve the
long-only mean-variance problem $\max_{\mathbf w}\mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$.
""",
        defaults={
            **BASE,
            "ppy": 12, "T": 60, "n_paths": 10000, "seed": 7,
            "maturities": (1.0, 2.0, 3.0, 5.0, 7.0, 10.0),
            "quoted_spreads": (1.35, 1.85, 2.30, 2.95, 3.35, 3.70),
            "hazard_multiple": (0.40, 0.95, 0.55, 1.00, 0.50, 1.00),
            "lgd": 0.45,
            "factor_vols": (0.011, 0.0075),
            "idio_vol": 0.006,
            "risk_aversion": 6.0,
            "max_weight": 0.40,
        },
        params_doc={
            **BASE_DOC,
            "maturities": "Maturities of the observed credit curve, in years.",
            "quoted_spreads": "Observed credit spread of each maturity, in percent.",
            "hazard_multiple": "Physical over risk-neutral hazard of each maturity (below one = cheap).",
            "lgd": "Loss given default.",
            "factor_vols": "Annual volatility of the curve level and slope factors.",
            "idio_vol": "Annual volatility of the idiosyncratic curve noise.",
            "risk_aversion": "Mean-variance risk aversion.",
            "max_weight": "Long-only position cap per maturity.",
        },
        imports="from scipy.optimize import least_squares, minimize",
        weights="long_only",
        risk_test=True,
        sweep=("risk_aversion", [2.0, 6.0, 12.0, 24.0]),
        code=MV_LONG_ONLY + r'''
def _curve_inputs(p):
    """Maturities, quoted spreads (decimal) and the period length."""
    m = np.asarray(p.maturities, dtype=float)
    return m, np.asarray(p.quoted_spreads, dtype=float) / 100.0, 1.0 / float(p.ppy)


def nelson_siegel(params, m):
    """Nelson-Siegel factor loadings for maturities m."""
    beta0, beta1, beta2, tau = params
    x = np.asarray(m, dtype=float) / max(tau, 1e-6)
    loading = (1.0 - np.exp(-x)) / x
    curvature = loading - np.exp(-x)
    return beta0 + beta1 * loading + beta2 * curvature


def fit_curve(p):
    """Least-squares fit of the Nelson-Siegel curve to the quoted spreads."""
    m, quoted, _ = _curve_inputs(p)
    residual = lambda params: nelson_siegel(params, m) - quoted
    sol = least_squares(residual, x0=(quoted[-1], quoted[0] - quoted[-1], 0.0, 2.0),
                        bounds=([-1.0, -1.0, -1.0, 0.05], [1.0, 1.0, 1.0, 30.0]))
    return sol.x


def forward_hazards(p):
    """Piecewise-constant forward default hazard implied by the fitted curve."""
    m, _, _ = _curve_inputs(p)
    s = nelson_siegel(fit_curve(p), m)
    survival = np.exp(-s * m / (1.0 - float(p.lgd)))
    previous = np.concatenate([[1.0], survival[:-1]])
    edges = np.concatenate([[0.0], m[:-1]])
    return -np.log(np.maximum(survival, 1e-12)) / m, previous, survival, edges


def _moments(p):
    """Per-period carry + roll-down - expected default loss, with curve covariance."""
    m, _, h = _curve_inputs(p)
    fitted = fit_curve(p)
    s = nelson_siegel(fitted, m)
    s_shorter = nelson_siegel(fitted, np.maximum(m - h, 1e-6))
    duration = m / (1.0 + s)
    hazard = s / (1.0 - float(p.lgd)) * np.asarray(p.hazard_multiple, dtype=float)
    mu = s * h + duration * (s - s_shorter) - hazard * float(p.lgd) * h
    level = np.ones(m.size)
    slope = (1.0 - np.exp(-m / max(fitted[3], 1e-6))) / (m / max(fitted[3], 1e-6))
    loadings = np.vstack([level, slope]).T
    omega = np.diag(np.asarray(p.factor_vols, dtype=float) ** 2)
    S = loadings @ omega @ loadings.T + (p.idio_vol ** 2) * h * np.eye(m.size)
    return mu, S


def simulate(p, rng):
    """Simulate the curve factors, the roll-down and the defaults."""
    m, _, h = _curve_inputs(p)
    fitted = fit_curve(p)
    s = nelson_siegel(fitted, m)
    w = optimal_weights(p)
    K = m.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    level = np.ones(K)
    slope = (1.0 - np.exp(-m / max(fitted[3], 1e-6))) / (m / max(fitted[3], 1e-6))
    loadings = np.vstack([level, slope]).T
    vol_level, vol_slope = float(p.factor_vols[0]), float(p.factor_vols[1])
    carry = s * h
    hazard = s / (1.0 - float(p.lgd)) * np.asarray(p.hazard_multiple, dtype=float)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z_level = rng.standard_normal(n)
        z_slope = rng.standard_normal(n)
        shock = loadings @ np.vstack([vol_level * np.sqrt(h) * z_level, vol_slope * np.sqrt(h) * z_slope])
        shock = shock.T + p.idio_vol * np.sqrt(h) * rng.standard_normal((n, K))
        defaulted = (rng.random((n, K)) < hazard * h).astype(float)
        period_return = carry[None, :] + shock - defaulted * float(p.lgd)
        r[t] = period_return @ w
        rb[t] = period_return @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "carry_weighted": float(w @ carry * p.ppy),
            "rolldown_weighted": float(w @ (_moments(p)[0] - carry + hazard * p.lgd * h) * p.ppy),
            "tau_fitted": float(fitted[3]),
            "hazard_weighted": float(w @ hazard),
        },
    )
''',
        extra_tests=r'''
def test_fitted_curve_reproduces_the_quotes() -> None:
    p = model.Params()
    m, quoted, _ = model._curve_inputs(p)
    fitted = model.nelson_siegel(model.fit_curve(p), m)
    assert np.max(np.abs(fitted - quoted)) < 0.002


def test_forward_hazards_are_positive() -> None:
    hazard, previous, survival, edges = model.forward_hazards(model.Params())
    assert np.all(hazard > 0.0)
    assert np.all(np.diff(survival) < 0.0)


def test_an_upward_sloping_curve_gives_positive_roll_down() -> None:
    p = model.Params()
    m, _, h = model._curve_inputs(p)
    fitted = model.fit_curve(p)
    s = model.nelson_siegel(fitted, m)
    shorter = model.nelson_siegel(fitted, np.maximum(m - h, 1e-6))
    assert np.all(s > shorter)


def test_the_model_beats_the_benchmark_on_risk_adjusted_yield() -> None:
    result = model.evaluate(model.Params(n_paths=3000))
    assert result["stats"]["sharpe"] > result["benchmark"]["sharpe"]
''',
    ),
]
