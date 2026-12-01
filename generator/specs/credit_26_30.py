"""Credit Derivative Optimization — models 26 to 30."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, MERTON_PD

_CREDIT_NO_CORR = {k: v for k, v in CREDIT.items() if k != "correlation"}
_CREDIT_DOC_NO_CORR = {k: v for k, v in CREDIT_DOC.items() if k != "correlation"}

# --------------------------------------------------------------------------- 26
GUMBEL_BASE = {
    **BASE,
    **_CREDIT_NO_CORR,
    "gumbel_theta": 2.5,
}
GUMBEL_DOC = {
    **_CREDIT_DOC_NO_CORR,
    "gumbel_theta": "Gumbel copula parameter (1 = independent; larger = more dependence and tail dependence).",
}

# --------------------------------------------------------------------------- 27
CIR_BASE = {
    **BASE,
    "kappa": 1.2,
    "sigma": 0.15,
    "lgd": 0.45,
    "intensity_now": (0.012, 0.045, 0.020, 0.070, 0.008, 0.110, 0.030, 0.150),
    "intensity_mean": (0.015, 0.030, 0.025, 0.050, 0.010, 0.080, 0.030, 0.120),
    "quoted_1y": (0.595, 1.759, 0.982, 2.828, 0.389, 4.430, 1.334, 6.186),
    "quoted_3y": (0.642, 1.514, 1.058, 2.442, 0.432, 3.931, 1.357, 5.774),
    "quoted_5y": (1.342, 1.814, 2.120, 2.539, 1.105, 3.569, 2.245, 5.579),
    "correlation": 0.15,
    "mtm_vol": 0.01,
    "risk_aversion": 5.0,
    "max_weight": 0.35,
}
CIR_DOC = {
    **BASE_DOC,
    "kappa": "Mean-reversion speed of every default intensity, per year.",
    "sigma": "Volatility coefficient of every default intensity (Cox-Ingersoll-Ross diffusion).",
    "lgd": "Loss given default.",
    "intensity_now": "Current default intensity of every name, per year (the simulated truth).",
    "intensity_mean": "Long-run default intensity of every name, per year (the simulated truth).",
    "quoted_1y": "Quoted 1-year CDS spread of every name, in percent (used for calibration).",
    "quoted_3y": "Quoted 3-year CDS spread of every name, in percent (used for calibration).",
    "quoted_5y": "Quoted 5-year CDS spread of every name, in percent (the traded maturity).",
    "correlation": "Asset correlation of the Gaussian copula linking the defaults given the intensities.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 28
HAWKES_BASE = {
    **BASE,
    "baseline_intensity": (0.02894, 0.05781, 0.01450, 0.10594, 0.01894, 0.14406, 0.04781, 0.00450),
    "excitation_self": 0.60,
    "excitation_cross": 0.30,
    "excitation_decay": 8.0,
    "sector_of_name": (0, 0, 0, 0, 1, 1, 1, 1),
    "lgd": 0.45,
    "quoted_spreads": (4.06, 2.305, 2.80, 3.34, 2.935, 3.70, 5.50, 0.64),
    "substeps": 4,
    "mtm_vol": 0.01,
    "risk_aversion": 5.0,
    "max_weight": 0.35,
}
HAWKES_DOC = {
    **BASE_DOC,
    "baseline_intensity": "Exogenous (background) default intensity of every name, per year.",
    "excitation_self": "Intensity added by a name's own default (self-excitation), per year.",
    "excitation_cross": "Intensity added by a default of another name in the same sector, per year.",
    "excitation_decay": "Exponential decay rate of the excitation, per year.",
    "sector_of_name": "Sector index of every name (cross-excitation acts within a sector).",
    "lgd": "Loss given default.",
    "quoted_spreads": "Quoted CDS spread of every name, in percent.",
    "substeps": "Simulation sub-steps per period (Ogata thinning is approximated by an Euler grid).",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 29
REGIME_BASE = {
    **BASE,
    "pd_expansion": (0.003, 0.006, 0.010, 0.018, 0.030, 0.050, 0.080, 0.120),
    "downturn_multiple": (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0),
    "p_to_downturn": 0.03,
    "p_to_expansion": 0.08,
    "downturn_probability_now": 0.10,
    "lgd": 0.45,
    "quoted_spreads": (0.604, 0.842, 1.587, 2.067, 5.050, 5.475, 12.327, 11.787),
    "correlation": 0.10,
    "mtm_vol": 0.01,
    "risk_aversion": 5.0,
    "max_weight": 0.35,
}
REGIME_DOC = {
    **BASE_DOC,
    "pd_expansion": "Annual default probability of every name in the expansion regime.",
    "downturn_multiple": "Multiplier of the expansion default probability in the downturn regime.",
    "p_to_downturn": "Monthly probability of switching from expansion to downturn.",
    "p_to_expansion": "Monthly probability of switching from downturn to expansion.",
    "downturn_probability_now": "Probability the model assigns to being in the downturn regime today.",
    "lgd": "Loss given default.",
    "quoted_spreads": "Quoted CDS spread of every name, in percent (set on the unconditional PD).",
    "correlation": "Asset correlation of the Gaussian copula linking defaults within a regime.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 30
RECOVERY_BASE = {
    **BASE,
    **_CREDIT_NO_CORR,
    "correlation": 0.18,
    "lgd_mean": (0.55, 0.40, 0.65, 0.30, 0.70, 0.25, 0.50, 0.35, 0.60, 0.45),
    "lgd_vol": (0.20, 0.08, 0.25, 0.06, 0.28, 0.05, 0.15, 0.10, 0.22, 0.07),
    "lgd_vol_scale": 1.0,
    "spreads": (11.97, 8.14, 11.40, 5.70, 3.91, 2.49, 1.76, 1.86, 0.68, 0.90),
}
RECOVERY_BASE.pop("lgd")
RECOVERY_DOC = {
    **{k: v for k, v in CREDIT_DOC.items() if k != "lgd"},
    "correlation": "One-factor asset correlation of the Gaussian copula linking the defaults.",
    "lgd_mean": "Mean of the beta-distributed loss given default of every obligor.",
    "lgd_vol": "Volatility of the beta-distributed loss given default of every obligor.",
    "lgd_vol_scale": "Multiplier applied to every recovery volatility (the sensitivity knob).",
}

SPECS = [
    # ------------------------------------------------------------------ 26
    dict(
        index=26,
        family="credit",
        slug="gumbel-survival-copula-defaults",
        title="Tail-Dependent Defaults with the Gumbel Survival Copula",
        summary="""Allocates a default-risky bond book when co-defaults are driven by the
Gumbel survival copula — an Archimedean copula with explicit upper tail
dependence, so that the probability of several obligors defaulting together
is bounded away from zero even for very rare events. Default indicators are
sampled with the Marshall–Olkin stable-mixture algorithm; the one-period
loss covariance comes from a fixed-seed copula simulation and the book is
allocated by long-only mean-variance on the carry net of expected loss.""",
        math=r"""
**Gumbel copula.** The Gumbel copula with parameter $\theta \ge 1$ is the
Archimedean copula with generator $\varphi(u) = (-\ln u)^\theta$,

$$
C_\theta(u_1,\dots,u_K) = \exp\Big(-\Big[\sum_{k}\big(-\ln u_k\big)^{\theta}\Big]^{1/\theta}\Big),
\qquad \tau_K = 1 - \frac{1}{\theta}, \qquad
\lambda_U = 2 - 2^{1/\theta},
$$

with Kendall's tau $\tau_K$ and upper tail dependence $\lambda_U > 0$ for
$\theta > 1$ (the Gaussian copula has $\lambda_U = 0$).

**Defaults.** Obligor $k$ defaults in a period when $U_k > 1 - p_k$ with
$(U_1,\dots,U_K) \sim C_\theta$ and $p_k$ the one-period default probability
of the Merton distance-to-default model, so that $\mathbb P(\text{default}_k) = p_k$
and co-defaults inherit the upper tail dependence. For two obligors the
joint default probability has the closed form

$$
\mathbb P(D_i = D_j = 1) = 2p - 1 + \exp\big(-2^{1/\theta}\,(-\ln(1-p))\big), \qquad p_i = p_j = p.
$$

**Sampling (Marshall–Olkin).** Let $V$ be positive stable with Laplace
transform $\mathbb E[e^{-sV}] = e^{-s^{1/\theta}}$ (Chambers–Mallows–Stuck
with $\alpha = 1/\theta$, skewness 1) and $E_k$ independent exponentials;
then $U_k = \exp\big(-(E_k/V)^{1/\theta}\big)$ has the Gumbel copula $C_\theta$.

**Allocation.** The per-period return of obligor $k$ is $s_k h - \delta D_k$,
with moments $\mu_k = (s_k - \delta p_k)h$ and a covariance $\Sigma$ obtained
from a fixed-seed copula simulation of $D$; the book is allocated by long-only
mean-variance. The benchmark simulation uses the same copula draws.
""",
        defaults=GUMBEL_BASE,
        params_doc=GUMBEL_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import kendalltau, norm, multivariate_normal",
        weights="long_only",
        risk_test=True,
        sweep=("gumbel_theta", [1.0, 1.5, 2.5, 4.0]),
        code=MV_LONG_ONLY + MERTON_PD + r'''
def gumbel_sample(p, rng, n):
    """Uniforms of the K obligors from the Gumbel copula (Marshall-Olkin stable mixture)."""
    K = np.asarray(p.spreads).size
    a = 1.0 / float(p.gumbel_theta)                     # stable index alpha = 1/theta
    V = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=(n, 1))
    W = rng.exponential(size=(n, 1))
    stable = (np.sin(a * (0.5 * np.pi + V)) / np.cos(V) ** (1.0 / a)) \
        * (np.cos(V - a * (0.5 * np.pi + V)) / W) ** ((1.0 - a) / a)
    E = rng.exponential(size=(n, K))
    return np.exp(-(E / stable) ** a)                   # psi(E / V) with psi(t) = exp(-t^a)


def default_indicators(p, rng, pd, n):
    """Default indicators on n scenarios, shape (n, K): survival Gumbel copula, tail-dependent."""
    U = gumbel_sample(p, rng, n)
    return U > (1.0 - pd)[None, :]


def loss_draws(p, pd, n, seed):
    """Per-period loss of every obligor on n fixed-seed scenarios, shape (n, K)."""
    lgd = float(p.lgd)
    return default_indicators(p, np.random.default_rng(seed), pd, n).astype(float) * lgd


def joint_default_probability(p, pd_level):
    """Closed-form joint default probability of two obligors with equal PD under the survival Gumbel copula."""
    theta = float(p.gumbel_theta)
    q = -np.log(1.0 - pd_level)
    return 2.0 * pd_level - 1.0 + np.exp(-(2.0 ** (1.0 / theta)) * q)


def gaussian_joint_default_probability(p, pd_level):
    """Joint default probability of the Gaussian copula with the same Kendall's tau."""
    theta = float(p.gumbel_theta)
    tau = 1.0 - 1.0 / theta
    rho = np.sin(0.5 * np.pi * tau)
    x = norm.ppf(pd_level)
    return float(multivariate_normal.cdf([x, x], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]))


def _moments(p):
    """Per-period moments of the book: carry net of expected loss, Gumbel copula covariance."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = (spread - lgd * pd) * h
    S = np.cov(loss_draws(p, pd, 40000, 3030), rowvar=False)
    S += (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def simulate(p, rng):
    """Monte-Carlo of the default-risky bond book under the Gumbel survival copula."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    losses_sum = np.zeros(K)
    co_default = 0.0
    for t in range(T):
        ind = default_indicators(p, rng, pd, n).astype(float)
        losses_sum += ind.mean(axis=0)
        co_default += float(np.mean((ind[:, 0] > 0) & (ind[:, 1] > 0))) / T
        loss = ind @ (w * lgd)
        loss_b = ind @ (wb * lgd)
        noise = rng.standard_normal(n) * p.mtm_vol * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss
        rb[t] = (wb @ spread) * h + noise - loss_b
    realised_pd = losses_sum / T
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ pd),
            "realised_PD_weighted": float(w @ realised_pd),
            "EL_annual": float(w @ realised_pd) * lgd * float(p.ppy),
            "co_default_probability_01": co_default,
            "gumbel_tail_dependence": float(2.0 - 2.0 ** (1.0 / float(p.gumbel_theta))),
        },
    )
''',
        extra_tests=r'''
def test_the_gumbel_sample_has_the_right_kendall_tau_and_tail_dependence() -> None:
    from scipy.stats import kendalltau

    for theta in (1.5, 3.0):
        p = model.Params(**{**model.DEFAULTS, "gumbel_theta": theta})
        U = model.gumbel_sample(p, np.random.default_rng(1), 200000)[:, :2]
        tau = kendalltau(U[:, 0], U[:, 1]).statistic
        assert abs(tau - (1.0 - 1.0 / theta)) < 0.01
        assert np.all((U > 0.0) & (U < 1.0))
        assert abs(U.mean() - 0.5) < 0.01


def test_theta_one_reproduces_independent_defaults() -> None:
    p = model.Params(**{**model.DEFAULTS, "gumbel_theta": 1.0})
    ind = model.default_indicators(p, np.random.default_rng(2), model._period_pd(p), 200000)
    pd = model._period_pd(p)
    assert np.allclose(ind.mean(axis=0), pd, rtol=0.05, atol=3e-4)
    joint = np.mean(ind[:, 0] & ind[:, 1])
    assert abs(joint - pd[0] * pd[1]) < 3e-5


def test_the_gumbel_copula_dominates_the_gaussian_copula_in_the_joint_tail() -> None:
    p = model.Params()
    level = 0.01
    gumbel = model.joint_default_probability(p, level)
    gaussian = model.gaussian_joint_default_probability(p, level)
    assert gumbel > gaussian > level ** 2


def test_the_joint_default_probability_is_monotone_in_theta() -> None:
    probs = [model.joint_default_probability(model.Params(**{**model.DEFAULTS, "gumbel_theta": th}), 0.01)
             for th in (1.0, 1.5, 2.5, 4.0)]
    assert np.all(np.diff(probs) >= -1e-12)
''',
        notes="""The Gumbel copula is symmetric in its tail dependence (only the upper
tail, which is why it is applied to the survival indicators); asymmetric
dependence between sectors would need a skewed Archimedean or a factor copula.""",
    ),
    # ------------------------------------------------------------------ 27
    dict(
        index=27,
        family="credit",
        slug="cir-intensity-cds-curve-relative-value",
        title="Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value",
        summary="""Fits a Cox–Ingersoll–Ross default intensity to the 1-year and 3-year CDS
quotes of every name with the affine survival probability, prices the 5-year
premium off the fitted curve and sells protection where the quoted 5-year
spread is richest relative to the model. Defaults are simulated from the
exact non-central chi-square transition of the intensity, so the realised
losses come from the same stochastic-intensity world the model prices.""",
        math=r"""
**CIR intensity.** The default intensity of name $k$ follows

$$
dr_t = \kappa\,(\bar r - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t,
$$

and the survival probability is affine in the current intensity,
$Q(0,t) = e^{A(t) - B(t)\,r_0}$ with $\gamma = \sqrt{\kappa^2 + 2\sigma^2}$ and

$$
B(t) = \frac{2(e^{\gamma t}-1)}{(\gamma+\kappa)(e^{\gamma t}-1)+2\gamma},
\qquad
A(t) = \frac{2\kappa\bar r}{\sigma^2}\ln\frac{2\gamma e^{(\kappa+\gamma)t/2}}{(\gamma+\kappa)(e^{\gamma t}-1)+2\gamma}.
$$

**Par spread.** With continuous premiums the par CDS spread of maturity $T$ is

$$
s(T) = \delta\,\frac{1 - Q(0,T)}{\int_0^T Q(0,t)\,dt},
$$

the integral being evaluated with Gauss–Legendre quadrature. For $\sigma \to 0$ this
reduces to the deterministic-intensity spread.

**Calibration and relative value.** For every name the pair $(r_0, \bar r)$ is
solved so that the model reprices the quoted 1-year and 3-year spreads (a
two-dimensional root solve in log-parameters, both spreads being monotone in
$r_0$ and $\bar r$). The fitted curve prices the 5-year spread
$s^{\text{fair}}_5$, and the richness of the name is $s^{\text{quoted}}_5 - s^{\text{fair}}_5$.

**Allocation and simulation.** Selling 5-year protection earns the quoted
spread and pays the realised default losses, so $\mu_k = (s^{\text{quoted}}_{5,k} - s^{\text{fair}}_{5,k})h$,
with the loss covariance from a fixed-seed simulation. The simulation evolves
the intensities with the exact transition $r_{t+h} = c\,\chi'^2_d(\lambda_c)$,
$c = \frac{\sigma^2}{4\kappa}(1-e^{-\kappa h})$, $d = 4\kappa\bar r/\sigma^2$,
$\lambda_c = \frac{4\kappa e^{-\kappa h}}{\sigma^2(1-e^{-\kappa h})}\,r_t$, and draws the
defaults from a Gaussian copula with conditional probabilities
$1 - e^{-r_{k,t} h}$.
""",
        defaults=CIR_BASE,
        params_doc=CIR_DOC,
        imports="from scipy.optimize import least_squares, minimize, root\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("kappa", [0.5, 1.2, 2.0, 3.0]),
        code=MV_LONG_ONLY + r'''
GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def cir_survival(kappa, sigma, r0, r_mean, t):
    """Affine CIR survival probability exp(A(t) - B(t) r0); r0 and r_mean broadcast against t."""
    gamma = np.sqrt(kappa ** 2 + 2.0 * sigma ** 2)
    t = np.asarray(t, dtype=float)
    e = np.exp(gamma * t) - 1.0
    denom = (gamma + kappa) * e + 2.0 * gamma
    B = 2.0 * e / denom
    A = (2.0 * kappa * np.asarray(r_mean, dtype=float)) / sigma ** 2 \
        * np.log(2.0 * gamma * np.exp((kappa + gamma) * t / 2.0) / denom)
    return np.exp(np.asarray(A) - np.asarray(B) * np.asarray(r0, dtype=float))


def par_spread(kappa, sigma, r0, r_mean, maturity, lgd):
    """Par CDS spread of a given maturity for scalar intensity parameters."""
    nodes = 0.5 * maturity * (GL_NODES + 1.0)
    weights = 0.5 * maturity * GL_WEIGHTS
    q = cir_survival(kappa, sigma, r0, r_mean, nodes)
    q_T = float(cir_survival(kappa, sigma, r0, r_mean, np.array([maturity]))[0])
    return lgd * (1.0 - q_T) / (weights @ q)


def calibrate(p, k):
    """Fit (r0, r_mean) of name k to its 1-year and 3-year quotes.

    A two-dimensional root solve in log-parameters; the quoted spreads are
    monotone in both parameters, so the system has a unique solution.
    """
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    q1 = float(p.quoted_1y[k]) / 100.0
    q3 = float(p.quoted_3y[k]) / 100.0

    def residual(log_params):
        r0, r_mean = np.exp(log_params)
        return [par_spread(kappa, sigma, r0, r_mean, 1.0, lgd) - q1,
                par_spread(kappa, sigma, r0, r_mean, 3.0, lgd) - q3]

    sol = root(residual, np.log([0.5 * (q1 + q3) / lgd, 0.5 * (q1 + q3) / lgd]), method="hybr", tol=1e-14)
    if not sol.success or not np.all(np.isfinite(sol.x)):
        sol = least_squares(lambda x: residual(x), np.log([0.02, 0.03]), bounds=(np.log([1e-7, 1e-6]), np.log([5.0, 3.0])), xtol=1e-15, ftol=1e-15)
    return float(np.exp(sol.x[0])), float(np.exp(sol.x[1]))


def fair_5y(p):
    """Model 5-year fair spread of every name from the calibrated curve."""
    out = np.zeros(len(p.quoted_5y))
    for k in range(out.size):
        r0, r_mean = calibrate(p, k)
        out[k] = par_spread(float(p.kappa), float(p.sigma), r0, r_mean, 5.0, float(p.lgd))
    return out


def richness(p):
    """Quoted minus model 5-year spread of every name (positive = rich)."""
    return np.asarray(p.quoted_5y, dtype=float) / 100.0 - fair_5y(p)


def _intensity_step(p, r, rng):
    """Exact non-central chi-square transition of every intensity over one period."""
    kappa, sigma = float(p.kappa), float(p.sigma)
    h = 1.0 / float(p.ppy)
    c = sigma ** 2 * (1.0 - np.exp(-kappa * h)) / (4.0 * kappa)
    df = 4.0 * kappa * np.asarray(p.intensity_mean, dtype=float) / sigma ** 2
    nonc = r * 4.0 * kappa * np.exp(-kappa * h) / (sigma ** 2 * (1.0 - np.exp(-kappa * h)))
    return c * rng.noncentral_chisquare(df[None, :], nonc)


def _default_draws(p, r, rng):
    """Default indicators given the intensities: Gaussian copula on the conditional PDs."""
    rho = float(p.correlation)
    h = 1.0 / float(p.ppy)
    K = r.shape[1]
    pd = -np.expm1(-r * h)
    shock = np.sqrt(rho) * rng.standard_normal((r.shape[0], 1)) + np.sqrt(1.0 - rho) * rng.standard_normal(r.shape)
    return norm.cdf(shock) < pd


def period_return_draws(p, n, T, seed):
    """Per-period returns of every name on n fixed-seed scenarios, shape (n, T, K)."""
    rng = np.random.default_rng(seed)
    quoted = np.asarray(p.quoted_5y, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    r_now = np.broadcast_to(np.asarray(p.intensity_now, dtype=float), (n, quoted.size)).copy()
    out = np.zeros((n, T, quoted.size))
    for t in range(T):
        defaulted = _default_draws(p, r_now, rng).astype(float)
        out[:, t, :] = quoted[None, :] * h - lgd * defaulted
        r_now = _intensity_step(p, r_now, rng)
    return out


def _moments(p):
    """Per-period moments of the 5-year protection book."""
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    ret = period_return_draws(p, 20000, T, 4141)
    mu = richness(p) * h
    cov = np.zeros((mu.size, mu.size))
    for t in range(T):
        cov += np.cov(ret[:, t, :], rowvar=False) / T
    S = cov + (p.mtm_vol ** 2) * h * np.eye(mu.size)
    return mu, S


def simulate(p, rng):
    """Simulate the CIR intensities, the copula defaults and the protection-seller returns."""
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    K = len(p.quoted_5y)
    wb = np.full(K, 1.0 / K)
    quoted = np.asarray(p.quoted_5y, dtype=float) / 100.0
    lgd = float(p.lgd)
    r_now = np.broadcast_to(np.asarray(p.intensity_now, dtype=float), (n, K)).copy()
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    intensity_sum = np.zeros(K)
    for t in range(T):
        defaulted = _default_draws(p, r_now, rng).astype(float)
        ret = quoted[None, :] * h - lgd * defaulted
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t] = ret @ w + noise
        rb[t] = ret @ wb + noise
        intensity_sum += r_now.mean(axis=0)
        r_now = _intensity_step(p, r_now, rng)
    rich = richness(p)
    fair = fair_5y(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "quoted_5y_weighted": float(w @ quoted),
            "fair_5y_weighted": float(w @ fair),
            "richness_weighted": float(w @ rich),
            "average_intensity_weighted": float(w @ (intensity_sum / T)),
        },
    )
''',
        extra_tests=r'''
def test_the_cir_survival_reduces_to_the_deterministic_intensity() -> None:
    kappa, sigma, lgd = float(model.DEFAULTS["kappa"]), float(model.DEFAULTS["sigma"]), float(model.DEFAULTS["lgd"])
    r0 = np.asarray(model.DEFAULTS["intensity_now"])
    r_mean = np.asarray(model.DEFAULTS["intensity_mean"])
    t = np.array([1.0, 3.0, 5.0])
    det = np.exp(-(r_mean[:, None] * t[None, :] + (r0 - r_mean)[:, None] * (1.0 - np.exp(-kappa * t[None, :])) / kappa))
    assert np.allclose(model.cir_survival(kappa, 1e-3, r0[:, None], r_mean[:, None], t[None, :]), det, rtol=1e-5)


def test_calibration_reprices_the_one_and_three_year_quotes() -> None:
    p = model.Params()
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    for k in range(len(p.quoted_1y)):
        r0, r_mean = model.calibrate(p, k)
        assert abs(model.par_spread(kappa, sigma, r0, r_mean, 1.0, lgd) - float(p.quoted_1y[k]) / 100.0) < 1e-6
        assert abs(model.par_spread(kappa, sigma, r0, r_mean, 3.0, lgd) - float(p.quoted_3y[k]) / 100.0) < 1e-6
        assert r0 > 0.0 and r_mean > 0.0


def test_the_par_spread_increases_with_the_intensity_and_its_mean() -> None:
    p = model.Params()
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    low = model.par_spread(kappa, sigma, 0.01, 0.02, 5.0, lgd)
    assert model.par_spread(kappa, sigma, 0.02, 0.02, 5.0, lgd) > low
    assert model.par_spread(kappa, sigma, 0.01, 0.04, 5.0, lgd) > low


def test_the_true_intensity_process_satisfies_the_feller_condition_and_the_affine_survival() -> None:
    """Feller holds; sigma -> 0 collapses the affine survival to the deterministic
    mean-reverting integral; A(t), B(t) from the closed form solve the Riccati ODEs."""
    p = model.Params()
    kappa, sigma = float(p.kappa), float(p.sigma)
    assert np.all(2.0 * kappa * np.asarray(p.intensity_mean) >= sigma ** 2)

    t = np.array([[1.0, 3.0, 5.0]])
    r0 = np.linspace(0.01, 0.15, 4)[:, None]
    r_mean = np.linspace(0.02, 0.10, 4)[:, None]
    integral = r_mean * t + (r0 - r_mean) * (1.0 - np.exp(-kappa * t)) / kappa   # sigma -> 0: r_s = r_mean + (r0 - r_mean) e^{-kappa s}
    assert np.allclose(model.cir_survival(kappa, 1e-3, r0, r_mean, t), np.exp(-integral), rtol=1e-5)

    # A(t), B(t) recovered from the closed form must solve the Riccati system
    # B' = 1 - kappa B - sigma^2 B^2 / 2,  A' = -kappa theta B  (B(0) = A(0) = 0)
    from scipy.integrate import solve_ivp

    theta = float(p.intensity_mean[3])
    grid = np.linspace(0.0, 5.0, 501)
    sol = solve_ivp(lambda t, y: [1.0 - kappa * y[0] - 0.5 * sigma ** 2 * y[0] ** 2, -kappa * theta * y[0]],
                    (0.0, 5.0), [0.0, 0.0], t_eval=grid, rtol=1e-11, atol=1e-13)
    q_lo = model.cir_survival(kappa, sigma, 0.01, theta, grid)
    q_hi = model.cir_survival(kappa, sigma, 0.15, theta, grid)
    B = (np.log(q_lo) - np.log(q_hi)) / 0.14
    A = np.log(q_lo) + 0.01 * B
    assert np.allclose(B, sol.y[0], rtol=1e-6, atol=1e-8)
    assert np.allclose(A, sol.y[1], rtol=1e-6, atol=1e-8)


def test_the_fitted_curve_recovers_the_true_five_year_spread() -> None:
    p = model.Params()
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    truth = np.array([model.par_spread(kappa, sigma, float(p.intensity_now[k]), float(p.intensity_mean[k]), 5.0, lgd)
                      for k in range(len(p.quoted_5y))])
    assert np.allclose(model.fair_5y(p), truth, rtol=0.05)
''',
        notes="""The 5-year quote is the traded maturity and carries a name-specific
richness; the 1- and 3-year quotes are near fair. The simulated truth uses
the exact chi-square transition, so the realised expected loss equals the
model's fair spread up to the rolling-book discretisation.""",
    ),
    # ------------------------------------------------------------------ 28
    dict(
        index=28,
        family="credit",
        slug="hawkes-self-exciting-default-intensity",
        title="Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation",
        summary="""Models default contagion with a multivariate Hawkes process: every default
permanently raises the baseline intensity of the defaulting name and of its
sector peers, with an exponential decay. The stationary intensity is the
linear system (I − Α)⁻¹μ, the quoted spreads are set on it and the model sells
protection on the names whose spread most exceeds their stationary expected
loss per unit of clustered-loss volatility.""",
        math=r"""
**Hawkes intensity.** The default intensity of name $k$ is

$$
\lambda_k(t) = \mu_k + \sum_{j}\int_{0}^{t} \alpha_{kj}\,e^{-\beta(t-s)}\,dN_j(s),
\qquad
\alpha_{kj} = \begin{cases}\alpha^{\text{self}} & k = j\\ \alpha^{\text{cross}} & \text{same sector},\ k \ne j\\ 0 & \text{otherwise,}\end{cases}
$$

so a default of name $j$ adds $\alpha_{kj}$ to the intensity of name $k$, decaying at rate $\beta$.
Over a sub-step $\Delta$ the intensity is updated exactly in distribution-free form as

$$
\lambda(t+\Delta) = \mu + (\lambda(t) - \mu)e^{-\beta\Delta} + c_\Delta\,\alpha\,\Delta N(t+\Delta),
\qquad \Delta N_k \sim \mathrm{Bernoulli}\big(1 - e^{-\lambda_k(t)\Delta}\big),
$$

where the jump is rescaled by $c_\Delta = (1-e^{-\beta\Delta})/(\beta\Delta)$: an event at the
start of a sub-step adds $c_\Delta\alpha\,\Delta/(1-e^{-\beta\Delta}) = \alpha/\beta$ of
intensity-time over the remaining grid, so the discrete scheme has exactly the
continuous-time stationary intensity $(I - \alpha/\beta)^{-1}\mu$ instead of inflating it.

**Stationary intensity.** Taking expectations, $\mathbb E[\lambda] = \mu + \mathrm{A}\,\mathbb E[\lambda]$
with $\mathrm{A}_{kj} = \alpha_{kj}/\beta$, hence

$$
\bar\lambda = (I - \mathrm{A})^{-1}\mu, \qquad \text{stable iff } \rho(\mathrm{A}) < 1,
$$

$\rho(\mathrm{A})$ the spectral radius (the branching ratio). Clustering makes
the loss distribution over-dispersed: for the same mean its variance exceeds
that of the Poisson model obtained with $\alpha = 0$.

**Allocation.** The quoted spread $s_k$ compensates the stationary expected loss
$\delta\bar\lambda_k$ with a name-specific multiple, so $\mu_k = (s_k - \delta\bar\lambda_k)h$;
the covariance comes from a fixed-seed simulation of the Hawkes losses and the
book is allocated by long-only mean-variance. The benchmark simulation uses the
same intensity paths.
""",
        defaults=HAWKES_BASE,
        params_doc=HAWKES_DOC,
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("excitation_cross", [0.0, 0.3, 0.6, 1.0]),
        code=MV_LONG_ONLY + r'''
def excitation_matrix(p):
    """Alpha_{kj}: intensity added to name k by a default of name j, shape (K, K)."""
    sector = np.asarray(p.sector_of_name, dtype=int)
    K = sector.size
    same = (sector[:, None] == sector[None, :])
    A = np.where(np.eye(K, dtype=bool), float(p.excitation_self),
                 np.where(same, float(p.excitation_cross), 0.0))
    return A


def branching_ratio(p):
    """Spectral radius of A / beta: the process is stable when it is below one."""
    return float(np.max(np.abs(np.linalg.eigvals(excitation_matrix(p) / float(p.excitation_decay)))))


def stationary_intensity(p):
    """Long-run default intensity of every name, (I - A/beta)^-1 mu."""
    mu = np.asarray(p.baseline_intensity, dtype=float)
    K = mu.size
    A = excitation_matrix(p) / float(p.excitation_decay)
    return np.linalg.solve(np.eye(K) - A, mu)


def _loss_draws(p, rng, n):
    """Monthly loss counts of every name on n scenarios, shape (n, T, K), from the Hawkes simulation."""
    mu = np.asarray(p.baseline_intensity, dtype=float)
    K = mu.size
    T = int(p.T)
    h = 1.0 / float(p.ppy)
    m = int(p.substeps)
    dt = h / m
    beta = float(p.excitation_decay)
    alpha = excitation_matrix(p)
    jump_scale = (1.0 - np.exp(-beta * dt)) / (beta * dt)   # keeps the discrete stationary intensity exact
    lam = np.broadcast_to(mu, (n, K)).copy()
    counts = np.zeros((n, T, K))
    intensity_sum = np.zeros(K)
    for t in range(T):
        for _ in range(m):
            events = (rng.random((n, K)) < -np.expm1(-lam * dt)).astype(float)
            lam = mu[None, :] + (lam - mu[None, :]) * np.exp(-beta * dt) + events @ (alpha * jump_scale).T
            counts[:, t, :] += events
        intensity_sum += lam.mean(axis=0)
    return counts, intensity_sum / T


def _moments(p):
    """Per-period moments of the protection book under Hawkes clustering."""
    spread = np.asarray(p.quoted_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    lam = stationary_intensity(p)
    mu = (spread - lgd * lam) * h
    counts, _ = _loss_draws(p, np.random.default_rng(5151), 20000)
    losses = lgd * counts
    cov = np.zeros((spread.size, spread.size))
    for t in range(T):
        cov += np.cov(losses[:, t, :], rowvar=False) / T
    S = cov + (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def simulate(p, rng):
    """Simulate the self-exciting intensities, the default counts and the protection-seller returns."""
    w = optimal_weights(p)
    spread = np.asarray(p.quoted_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    n, T = int(p.n_paths), int(p.T)
    K = spread.size
    wb = np.full(K, 1.0 / K)
    counts, intensity_mean = _loss_draws(p, rng, n)                  # (n, T, K)
    ret = spread[None, None, :] * h - lgd * counts
    noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal((T, n))
    r = np.einsum("ntk,k->tn", ret, w) + noise
    rb = np.einsum("ntk,k->tn", ret, wb) + noise
    lam = stationary_intensity(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "stationary_intensity_weighted": float(w @ lam),
            "simulated_intensity_weighted": float(w @ intensity_mean),
            "branching_ratio": branching_ratio(p),
            "expected_loss_weighted": float(w @ (lgd * lam)),
        },
    )
''',
        extra_tests=r'''
def test_the_branching_ratio_is_below_one_and_grows_with_the_excitation() -> None:
    p = model.Params()
    assert model.branching_ratio(p) < 1.0
    stronger = model.Params(**{**model.DEFAULTS, "excitation_cross": 1.0, "excitation_self": 1.0})
    assert model.branching_ratio(stronger) > model.branching_ratio(p)


def test_the_simulated_intensity_converges_to_the_stationary_intensity() -> None:
    p = model.Params(**{**model.DEFAULTS, "excitation_self": 0.0, "excitation_cross": 0.0})
    assert np.allclose(model.stationary_intensity(p), np.asarray(p.baseline_intensity, dtype=float))
    p = model.Params()
    counts, intensity_mean = model._loss_draws(p, np.random.default_rng(3), 40000)
    assert np.allclose(intensity_mean, model.stationary_intensity(p), rtol=0.06)


def test_clustering_makes_the_losses_over_dispersed() -> None:
    p = model.Params()
    lam = model.stationary_intensity(p)
    poisson = model.Params(**{**model.DEFAULTS, "excitation_self": 0.0, "excitation_cross": 0.0,
                              "baseline_intensity": tuple(lam.tolist())})
    counts_h, _ = model._loss_draws(p, np.random.default_rng(4), 30000)
    counts_p, _ = model._loss_draws(poisson, np.random.default_rng(4), 30000)
    assert np.allclose(counts_h.mean(axis=(0, 1)), counts_p.mean(axis=(0, 1)), rtol=0.05)
    assert np.all(counts_h.sum(axis=1).var(axis=0) > counts_p.sum(axis=1).var(axis=0))


def test_the_stationary_intensity_increases_with_the_baseline() -> None:
    p = model.Params()
    higher = model.Params(**{**model.DEFAULTS, "baseline_intensity": tuple(1.2 * np.asarray(p.baseline_intensity))})
    assert np.all(model.stationary_intensity(higher) > model.stationary_intensity(p))
''',
        notes="""Ogata's thinning is approximated by a four-sub-step Euler grid per
month; the branching ratio of the calibrated excitation keeps the process far from
instability. Defaults are treated as renewing events of a
rolling book, so a name can be hit more than once.""",
    ),
    # ------------------------------------------------------------------ 29
    dict(
        index=29,
        family="credit",
        slug="markov-regime-switching-credit-spreads",
        title="Markov Regime-Switching Default Probabilities",
        summary="""Runs a credit book through a two-state Hamilton business cycle: an
expansion and a downturn regime with their own default probabilities, linked
by a monthly transition matrix. The model knows the regime probabilities, so
it prices every name on the regime-weighted path of default probabilities and
tilts away from the downturn-sensitive names; the benchmark is priced on the
unconditional probabilities and holds everything.""",
        math=r"""
**Regime chain.** The state $S_t \in \{0 (\text{expansion}), 1 (\text{downturn})\}$ is a Markov chain with

$$
P = \begin{pmatrix}1 - p_{01} & p_{01}\\ p_{10} & 1 - p_{10}\end{pmatrix},
\qquad \pi P = \pi, \qquad \pi_1 = \frac{p_{01}}{p_{01} + p_{10}},
$$

$\pi$ the stationary distribution. Given today's downturn probability $q$,
the probability of a downturn at the start of period $t$ is
$q_t = \big(q\,P^{\,t-1}\big)_1$.

**Regime-dependent defaults.** Name $k$ defaults with monthly probability $1-(1-p_k^{(0)})^h$ in an
expansion and $1-(1-m_k p_k^{(0)})^h$ in a downturn ($p_k^{(0)}$, $m_k p_k^{(0)}$ the
annual regime probabilities), so conditional on the regime path

$$
\mathbb E[p_k] = \frac1T \sum_{t=1}^{T}\big[(1 - q_t)\,p_k^{(0)} + q_t\,m_k\,p_k^{(0)}\big],
$$

and the quoted spread is set on the unconditional probability
$\bar p_k = (1-\pi_1)p_k^{(0)} + \pi_1 m_k p_k^{(0)}$ with a risk premium, which
is what gives the regime view its edge when $q \ne \pi_1$.

**Allocation.** $\mu_k = (s_k - \delta\,\mathbb E[p_k])h$ with the covariance of the
per-period losses from a fixed-seed simulation of the chain; long-only
mean-variance. The simulation draws the regime path from $q$ and the defaults
from a Gaussian copula with the regime's probabilities.
""",
        defaults=REGIME_BASE,
        params_doc=REGIME_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("downturn_probability_now", [0.05, 0.10, 0.40, 0.80]),
        code=MV_LONG_ONLY + r'''
def transition_matrix(p):
    """Monthly regime transition matrix; state 0 = expansion, 1 = downturn."""
    p01, p10 = float(p.p_to_downturn), float(p.p_to_expansion)
    return np.array([[1.0 - p01, p01], [p10, 1.0 - p10]])


def stationary_distribution(p):
    """Stationary regime probabilities, shape (2,)."""
    P = transition_matrix(p)
    pi = np.linalg.solve(np.eye(2) - P.T + np.ones((2, 2)), np.ones(2))
    return pi / pi.sum()


def regime_pd(p):
    """Monthly default probability of every name in each regime, shape (2, K).

    The annual regime probabilities p are converted with 1 - (1 - p)^h so that
    twelve independent months in one regime reproduce the annual probability.
    """
    base = np.asarray(p.pd_expansion, dtype=float)
    mult = np.asarray(p.downturn_multiple, dtype=float)
    annual = np.vstack([base, base * mult])
    h = 1.0 / float(p.ppy)
    return -np.expm1(np.log1p(-annual) * h)


def downturn_path(p):
    """Probability of a downturn at the start of every period, shape (T,)."""
    P = transition_matrix(p)
    q = np.array([1.0 - float(p.downturn_probability_now), float(p.downturn_probability_now)])
    out = np.zeros(int(p.T))
    state = q.copy()
    for t in range(out.size):
        out[t] = state[1]
        state = state @ P
    return out


def expected_pd(p):
    """Regime-weighted default probability of every name averaged over the horizon."""
    path = downturn_path(p)
    pd = regime_pd(p)
    return ((1.0 - path)[:, None] * pd[0][None, :] + path[:, None] * pd[1][None, :]).mean(axis=0)


def unconditional_pd(p):
    """Long-run default probability of every name under the stationary regime distribution."""
    pi = stationary_distribution(p)
    pd = regime_pd(p)
    return pi[0] * pd[0] + pi[1] * pd[1]


def _regime_paths(p, rng, n):
    """Regime at the start of every period on n scenarios, shape (n, T): 0 expansion, 1 downturn."""
    P = transition_matrix(p)
    T = int(p.T)
    q = float(p.downturn_probability_now)
    state = (rng.random(n) < q).astype(np.int64)
    out = np.zeros((n, T), dtype=np.int64)
    for t in range(T):
        out[:, t] = state
        u = rng.random(n)
        state = np.where(state == 0, (u < P[0, 1]).astype(np.int64), (u >= P[1, 0]).astype(np.int64))
    return out


def _loss_draws(p, rng, n):
    """Per-period default indicators on n scenarios from the regime paths and the copula, shape (n, T, K)."""
    paths = _regime_paths(p, rng, n)
    pd = regime_pd(p)
    rho = float(p.correlation)
    K = pd.shape[1]
    T = int(p.T)
    out = np.zeros((n, T, K))
    for t in range(T):
        p_t = pd[paths[:, t]]                                      # (n, K)
        shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
        out[:, t, :] = (norm.cdf(shock) < p_t).astype(float)
    return out


def _moments(p):
    """Per-period moments of the book with regime-weighted expected losses."""
    spread = np.asarray(p.quoted_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    mu = spread * h - lgd * expected_pd(p)                    # expected_pd is monthly
    ind = _loss_draws(p, np.random.default_rng(2929), 20000)
    cov = np.zeros((spread.size, spread.size))
    for t in range(T):
        cov += np.cov(ind[:, t, :], rowvar=False) / T
    S = lgd ** 2 * cov + (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def simulate(p, rng):
    """Simulate the regime path, the regime-conditional defaults and the bond returns."""
    w = optimal_weights(p)
    spread = np.asarray(p.quoted_spreads, dtype=float) / 100.0
    lgd = float(p.lgd)
    h = 1.0 / float(p.ppy)
    n, T = int(p.n_paths), int(p.T)
    K = spread.size
    wb = np.full(K, 1.0 / K)
    ind = _loss_draws(p, rng, n)
    ret = spread[None, None, :] * h - lgd * ind
    noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal((T, n))
    r = np.einsum("ntk,k->tn", ret, w) + noise
    rb = np.einsum("ntk,k->tn", ret, wb) + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_pd_weighted": float(w @ expected_pd(p)),
            "unconditional_pd_weighted": float(w @ unconditional_pd(p)),
            "realised_pd_weighted": float(w @ ind.mean(axis=(0, 1))),
            "stationary_downturn_probability": float(stationary_distribution(p)[1]),
        },
    )
''',
        extra_tests=r'''
def test_the_stationary_distribution_is_invariant_under_the_transition_matrix() -> None:
    p = model.Params()
    pi = model.stationary_distribution(p)
    assert np.allclose(pi @ model.transition_matrix(p), pi)
    assert np.isclose(pi.sum(), 1.0)
    assert 0.0 < pi[1] < 1.0


def test_the_downturn_path_converges_to_the_stationary_probability() -> None:
    p = model.Params(**{**model.DEFAULTS, "T": 240})
    path = model.downturn_path(p)
    assert np.isclose(path[-1], model.stationary_distribution(p)[1], atol=1e-6)


def test_the_regime_weighted_default_probability_is_between_the_two_regimes() -> None:
    p = model.Params()
    pd = model.regime_pd(p)
    exp_pd = model.expected_pd(p)
    assert np.all(exp_pd >= pd[0]) and np.all(exp_pd <= pd[1])
    assert np.all(model.unconditional_pd(p) >= pd[0])


def test_the_simulated_regime_frequencies_match_the_analytic_path() -> None:
    p = model.Params()
    paths = model._regime_paths(p, np.random.default_rng(6), 200000)
    assert abs(paths[:, 0].mean() - float(p.downturn_probability_now)) < 0.005
    assert abs(paths[:, 1].mean() - model.downturn_path(p)[1]) < 0.005
''',
        notes="""The regime is observed with the model's probability $q$ (in practice a
Hamilton filter output). Spreads are quoted on unconditional probabilities, so
the edge is the difference between $q$ and the stationary downturn probability.""",
    ),
    # ------------------------------------------------------------------ 30
    dict(
        index=30,
        family="credit",
        slug="stochastic-recovery-beta-lgd",
        title="Stochastic Recovery: Beta-Distributed Loss Given Default",
        summary="""Prices recovery risk explicitly. Each obligor's loss given default is a
beta variable with its own mean and volatility, so the default loss has a
second source of randomness on top of the Bernoulli default event. The
allocation maximises the spread carry net of expected loss with a covariance
that includes the recovery variance — the benchmark ignores it and
over-weights the names with the most uncertain recovery.""",
        math=r"""
**Beta recovery.** The loss given default of obligor $k$ is
$\delta_k \sim \mathrm{Beta}(a_k, b_k)$ with mean $m_k$ and volatility $v_k$,

$$
a_k = m_k\Big(\frac{m_k(1-m_k)}{v_k^2} - 1\Big), \qquad b_k = (1-m_k)\Big(\frac{m_k(1-m_k)}{v_k^2} - 1\Big),
\qquad \mathbb E[\delta_k^2] = m_k^2 + v_k^2 .
$$

**Default loss moments.** With $D_k$ the Bernoulli default indicator (Merton
distance-to-default probability $p_k$, Gaussian copula across obligors) the
period loss $L_k = \delta_k D_k$ has

$$
\mathbb E[L_k] = m_k p_k, \qquad
\mathrm{Var}[L_k] = \mathbb E[\delta_k^2]\,p_k - m_k^2 p_k^2 = \underbrace{m_k^2 p_k(1-p_k)}_{\text{default risk}} + \underbrace{v_k^2 p_k}_{\text{recovery risk}},
$$

and across obligors $\mathrm{Cov}[L_i, L_j] = m_i m_j\,\mathrm{Cov}[D_i, D_j]$,
the one-factor copula giving $\mathrm{Cov}[D_i,D_j] \approx \rho\,s_i s_j$ with
$s_k = \sqrt{p_k(1-p_k)}$ and $(1-\rho)$ on the diagonal.

**Allocation.** $\mu_k = (s_k - m_k p_k)h$ and $\Sigma$ as above; long-only
mean-variance. The simulation draws the default indicators from the copula and
an independent beta recovery for every default, so the simulated loss variance
reproduces the decomposition.
""",
        defaults=RECOVERY_BASE,
        params_doc=RECOVERY_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("lgd_vol_scale", [0.25, 0.50, 1.00, 1.50]),
        code=MV_LONG_ONLY + MERTON_PD + r'''
def _spread_lgd_h(p):
    """Annual spreads (decimal), the average mean LGD and the period length."""
    return np.asarray(p.spreads, dtype=float) / 100.0, float(np.mean(p.lgd_mean)), 1.0 / float(p.ppy)


def beta_parameters(p):
    """Shape parameters (a, b) of every obligor's beta-distributed loss given default."""
    m = np.asarray(p.lgd_mean, dtype=float)
    v = np.asarray(p.lgd_vol, dtype=float) * float(p.lgd_vol_scale)
    v = np.minimum(v, np.sqrt(m * (1.0 - m)) * 0.98)
    common = m * (1.0 - m) / v ** 2 - 1.0
    return m * common, (1.0 - m) * common


def lgd_moments(p):
    """Mean and second moment of every obligor's loss given default."""
    a, b = beta_parameters(p)
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1.0))
    return mean, mean ** 2 + var


def loss_moments(p):
    """Analytic mean and covariance of the per-period default loss vector."""
    spread, _, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mean_lgd, second_lgd = lgd_moments(p)
    rho = float(p.correlation)
    mean = mean_lgd * pd
    var = second_lgd * pd - mean_lgd ** 2 * pd ** 2
    s = mean_lgd * np.sqrt(pd * (1.0 - pd))
    cov = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    cov[np.diag_indices_from(cov)] = var
    return mean, cov


def _moments(p):
    """Per-period moments of the book with recovery risk in the covariance."""
    spread, _, h = _spread_lgd_h(p)
    mean, cov = loss_moments(p)
    mu = (spread - mean) * h
    S = cov + (p.mtm_vol ** 2) * h * np.eye(spread.size)
    return mu, S


def _loss_draws(p, rng, n, pd):
    """Per-period default loss of every obligor on n scenarios, shape (n, K)."""
    K = pd.size
    rho = float(p.correlation)
    a, b = beta_parameters(p)
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    defaulted = (norm.cdf(shock) < pd[None, :]).astype(float)
    recovery_draw = rng.beta(a[None, :], b[None, :], size=(n, K))
    return defaulted * recovery_draw


def simulate(p, rng):
    """Simulate copula defaults with beta-distributed recoveries and the bond returns."""
    spread, _, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    loss_sum = np.zeros(K)
    for t in range(T):
        loss_k = _loss_draws(p, rng, n, pd)                          # (n, K)
        loss_sum += loss_k.mean(axis=0)
        loss = loss_k @ w
        loss_b = loss_k @ wb
        noise = rng.standard_normal(n) * p.mtm_vol * np.sqrt(h)
        r[t] = (w @ spread) * h + noise - loss
        rb[t] = (wb @ spread) * h + noise - loss_b
    mean_lgd, _ = lgd_moments(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_weighted": float(w @ pd),
            "expected_lgd_weighted": float(w @ mean_lgd),
            "EL_annual": float(w @ (loss_sum / T)) * float(p.ppy),
            "UL_annual": float(np.sqrt(w @ loss_moments(p)[1] @ w) * np.sqrt(float(p.ppy))),
        },
    )
''',
        extra_tests=r'''
def test_the_beta_parameters_reproduce_the_requested_mean_and_volatility() -> None:
    p = model.Params()
    a, b = model.beta_parameters(p)
    assert np.all(a > 0.0) and np.all(b > 0.0)
    assert np.allclose(a / (a + b), np.asarray(p.lgd_mean, dtype=float), rtol=1e-8)
    assert np.allclose(np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0))), np.asarray(p.lgd_vol, dtype=float), rtol=1e-6)


def test_the_loss_variance_decomposes_into_default_and_recovery_risk() -> None:
    p = model.Params()
    mean, cov = model.loss_moments(p)
    pd = model._period_pd(p)
    m = np.asarray(p.lgd_mean, dtype=float)
    v = np.asarray(p.lgd_vol, dtype=float)
    assert np.allclose(mean, m * pd)
    assert np.allclose(np.diag(cov), m ** 2 * pd * (1.0 - pd) + v ** 2 * pd, rtol=1e-8)


def test_the_simulated_loss_moments_match_the_analytics() -> None:
    p = model.Params()
    mean, cov = model.loss_moments(p)
    losses = model._loss_draws(p, np.random.default_rng(12), 400000, model._period_pd(p))
    assert np.allclose(losses.mean(axis=0), mean, rtol=0.06, atol=4e-5)
    assert np.allclose(losses.var(axis=0), np.diag(cov), rtol=0.05, atol=1e-6)


def test_the_allocation_prefers_the_name_with_the_certain_recovery() -> None:
    two = {**model.DEFAULTS, "spreads": (6.0, 6.0), "asset_vols": (0.3, 0.3), "leverage": (0.65, 0.65),
           "lgd_mean": (0.45, 0.45), "lgd_vol": (0.05, 0.25), "max_weight": 0.6, "risk_aversion": 20.0}
    w = model.optimal_weights(model.Params(**two))
    assert w[0] > w[1]
''',
        notes="""The volatility sweep scales every recovery volatility by
`lgd_vol_scale` (1.0 at the base case). Recovery draws are independent of the
default event and across obligors; a correlation between recovery and
macroeconomic conditions (bad states → low recoveries) would be the natural
extension.""",
    ),
]
