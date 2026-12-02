"""Credit Derivative Optimization — models 14 and 15."""
from __future__ import annotations

from _common import BASE, BASE_DOC, MV_LONG_ONLY

SPECS = [
    # ------------------------------------------------------------------ 14
    dict(
        index=14,
        family="credit",
        slug="credit-spread-option-premium",
        title="Credit-Spread Option Premium Harvesting",
        summary="""A yield-enhancement model that sells calls on credit spreads across the
volatility skew. Each option is valued with the Black-76 formula on the spread
forward, the expected payoff is valued with the *physical* spread volatility,
and notional is allocated across the strikes where implied volatility most
exceeds the volatility that actually realises — the volatility risk premium.""",
        math=r"""
**Black-76 on the spread forward.** A European call on the credit spread with
strike $K$ and maturity $T$ is worth

$$
C(\sigma) = e^{-rT}\big[F\,\Phi(d_1) - K\,\Phi(d_2)\big], \qquad
d_{1,2} = \frac{\ln(F/K) \pm \tfrac12\sigma^2 T}{\sigma\sqrt T},
$$

with $F$ the forward spread and $\sigma$ the spread volatility. The seller
receives $C(\sigma_{\text{imp}})$ up front and pays $\max(S_T-K,0)$ at expiry,
where under the physical measure

$$
S_T = F\,e^{-\frac12\sigma_P^2T + \sigma_P\sqrt T\,Z}, \qquad Z\sim N(0,1),
\qquad
\mathbb E[\max(S_T-K,0)] = C(\sigma_P)\big|_{r=0}.
$$

**Expected edge per cycle.** Selling one option and holding it to expiry earns

$$
\mu = e^{-rT}C(\sigma_{\text{imp}}) - C(\sigma_P),
$$

which is positive exactly when the implied volatility sold exceeds the physical
volatility realised, net of the discounting of the premium. Each period of the
simulation is one full option cycle, so the reported yield is the annualised
return of a continuously rolled short-call programme.

**Allocation across the skew.** The payoff of option $i$ has spread elasticity
(dollar delta) $\Delta_i = F\,\Phi(d_{1,i})$, so the covariance of the payoffs
is driven by the common spread factor,

$$
\Sigma = \boldsymbol\Delta\,\boldsymbol\Delta^\top\,\sigma_P^2 T
+ \mathrm{diag}\big(\sigma_{\text{idio}}^2\,\boldsymbol\Delta^2\big),
$$

and notional is allocated by long-only mean-variance optimisation
$\max_{\mathbf w}\mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
subject to $\sum_i w_i = 1$ and $0 \le w_i \le w_{\max}$.
""",
        defaults={
            **BASE,
            "ppy": 1, "T": 5, "n_paths": 10000, "seed": 7,
            "forward_spread": 2.40,
            "strikes": (2.00, 2.40, 2.80, 3.20),
            "implied_vols": (0.72, 0.88, 1.02, 1.18),
            "physical_vol": 0.45,
            "maturity_years": 1.0,
            "risk_free": 0.03,
            "idio_vol": 0.12,
            "risk_aversion": 6.0,
            "max_weight": 0.50,
        },
        params_doc={
            **BASE_DOC,
            "forward_spread": "Forward credit spread of the underlying, in percent.",
            "strikes": "Strike of each sold call option, in percent.",
            "implied_vols": "Implied volatility at which each strike is sold (the skew).",
            "physical_vol": "Volatility of the spread that actually realises.",
            "maturity_years": "Maturity of every option cycle, in years.",
            "risk_free": "Risk-free discount rate applied to the premium received.",
            "idio_vol": "Idiosyncratic volatility of each option's payoff.",
            "risk_aversion": "Mean-variance risk aversion.",
            "max_weight": "Long-only position cap per strike.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("physical_vol", [0.30, 0.45, 0.65, 0.90]),
        code=MV_LONG_ONLY + r'''
def black_call(forward, strike, maturity, vol, rate=0.0):
    """Black-76 value of a European call on the spread forward."""
    total_vol = vol * np.sqrt(maturity)
    d1 = (np.log(forward / strike) + 0.5 * total_vol ** 2) / total_vol
    d2 = d1 - total_vol
    return np.exp(-rate * maturity) * (forward * norm.cdf(d1) - strike * norm.cdf(d2))


def _option_inputs(p):
    """Forward spread, strikes (decimal), implied vols and the option maturity."""
    strike = np.asarray(p.strikes, dtype=float) / 100.0
    vols = np.asarray(p.implied_vols, dtype=float)
    return float(p.forward_spread) / 100.0, strike, vols, float(p.maturity_years)


def expected_edge(p):
    """Premium received minus the expected payoff, per option cycle."""
    forward, strike, vols, maturity = _option_inputs(p)
    premium = black_call(forward, strike, maturity, vols, p.risk_free)
    payoff = black_call(forward, strike, maturity, float(p.physical_vol))
    return premium, payoff, premium - payoff


def _moments(p):
    """Per-cycle expected edge and the delta-driven payoff covariance."""
    forward, strike, vols, maturity = _option_inputs(p)
    _, _, mu = expected_edge(p)
    total_vol = float(p.physical_vol) * np.sqrt(maturity)
    d1 = (np.log(forward / strike) + 0.5 * total_vol ** 2) / total_vol
    delta = forward * norm.cdf(d1)
    S = np.outer(delta, delta) * float(p.physical_vol) ** 2 * maturity
    S += np.diag((p.idio_vol * delta) ** 2)
    return mu, S


def simulate(p, rng):
    """One option cycle per period: collect the premium, pay the expiry payoff."""
    forward, strike, vols, maturity = _option_inputs(p)
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    K = strike.size
    wb = np.full(K, 1.0 / K)
    premium, payoff, mu = expected_edge(p)
    total_vol = float(p.physical_vol) * np.sqrt(maturity)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        z = rng.standard_normal(n)
        terminal = forward * np.exp(-0.5 * total_vol ** 2 + total_vol * z)
        idio = rng.standard_normal((n, K)) * float(p.idio_vol)
        realised = np.maximum(terminal[:, None] * (1.0 + idio) - strike[None, :], 0.0)
        cycle = premium[None, :] - realised
        r[t] = cycle @ w
        rb[t] = cycle @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "premium_weighted": float(w @ premium),
            "expected_payoff_weighted": float(w @ payoff),
            "expected_edge_weighted": float(w @ mu),
            "vol_premium_weighted": float(w @ (vols - p.physical_vol)),
        },
    )
''',
        extra_tests=r'''
def test_black_call_value_is_monotone_in_volatility() -> None:
    low = model.black_call(0.024, 0.025, 1.0, 0.4, 0.03)
    high = model.black_call(0.024, 0.025, 1.0, 0.8, 0.03)
    assert high > low


def test_deep_out_of_the_money_options_are_worth_less() -> None:
    values = [model.black_call(0.024, k / 100.0, 1.0, 0.9, 0.03) for k in (2.0, 2.4, 2.8, 3.2)]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_the_edge_is_positive_when_implied_exceeds_physical_volatility() -> None:
    _, _, mu = model.expected_edge(model.Params())
    assert np.all(mu > 0.0)


def test_the_edge_vanishes_when_implied_equals_physical_volatility_and_rates_are_zero() -> None:
    p = model.Params(**{**model.DEFAULTS, "physical_vol": 0.88, "risk_free": 0.0,
                        "implied_vols": (0.88, 0.88, 0.88, 0.88)})
    _, _, mu = model.expected_edge(p)
    assert np.allclose(mu, 0.0, atol=1e-12)
''',
    ),
    # ------------------------------------------------------------------ 15
    dict(
        index=15,
        family="credit",
        slug="cds-curve-bootstrapping-flattener",
        title="CDS Curve Bootstrapping and Flattener Trade",
        summary="""Bootstraps the piecewise-constant hazard term structure from a CDS
curve, measures how far each quoted maturity sits from a smooth Nelson-Siegel
fit, and packages the mispricing into duration-neutral flattener trades: long
the cheap maturity, short the long end, zero net duration. Notional is then
allocated across the packages by mean-variance optimisation, so the
risk-adjusted yield comes from the curve rather than from directional spread
exposure.""",
        math=r"""
**Smooth curve and relative value.** A Nelson-Siegel curve

$$
s(m) = \beta_0 + \beta_1\frac{1-e^{-m/\tau}}{m/\tau}
+ \beta_2\left[\frac{1-e^{-m/\tau}}{m/\tau} - e^{-m/\tau}\right]
$$

is fitted to the quoted par spreads by least squares. The relative-value
residual of maturity $j$ is $\epsilon_j = \tilde s_j - s(m_j)$, positive when
the market pays more than the smooth curve implies (cheap).

**Hazard bootstrapping.** With recovery $\delta$, discount rate $r$ and
piecewise-constant hazards $\lambda_i$ on $[T_{i-1},T_i]$ the survival
probability is $Q(t)=\exp\big(-\sum_i\lambda_i(t-T_{i-1})^+\big)$ and the two
legs of a par CDS of maturity $T_j$ satisfy

$$
s_j \sum_{i\le j}\int_{T_{i-1}}^{T_i} e^{-rt}Q(t)\,dt
= (1-\delta)\sum_{i\le j}\lambda_i\int_{T_{i-1}}^{T_i} e^{-rt}Q(t)\,dt ,
$$

where each integral has the closed form
$\frac{1-e^{-(r+\lambda_i)(T_i-T_{i-1})}}{r+\lambda_i}$. The equation is linear
in the last unknown hazard $\lambda_j$, so the curve is bootstrapped recursively
from the front end.

**Duration-neutral packages.** With modified durations $D_j$, the package that
is long maturity $j$ against the longest maturity $K$ has weights

$$
\pi_j = \frac{D_K}{D_K - D_j}, \qquad
\pi_K = -\frac{D_j}{D_K - D_j},
\qquad\text{so that}\quad \sum_k \pi_k D_k = 0,
$$

i.e. no first-order exposure to a parallel shift. Its expected one-period return
combines the relative-value carry $\sum_k\pi_k\epsilon_kh$, the roll-down
$\sum_k\pi_kD_k(s_k-s_k^{(h)})$ and the expected default loss
$-\sum_k\pi_k\lambda_k(1-\delta)h$. Its risk is the exposure to the curve level
and slope factors,

$$
\Sigma = \mathbf{P}\,\mathbf{D}\,\Omega\,\mathbf{D}\,\mathbf{P}^\top h
+ \mathbf{P}\,\mathrm{diag}(\sigma^2_{\text{idio}}\mathbf{D}^2)\,\mathbf{P}^\top h,
\qquad \Omega = \mathrm{diag}(\sigma^2_{\text{level}},\sigma^2_{\text{slope}}),
$$

with $\mathbf{P}$ the matrix of package weights. Allocation across packages is
long-only mean-variance with $\sum_j w_j = 1$.
""",
        defaults={
            **BASE,
            "ppy": 12, "T": 60, "n_paths": 10000, "seed": 7,
            "maturities": (1.0, 2.0, 3.0, 5.0, 7.0, 10.0),
            "quoted_spreads": (1.28, 1.96, 2.24, 3.10, 3.28, 3.78),
            "recovery": 0.40,
            "risk_free": 0.03,
            "level_vol": 0.0060,
            "slope_vol": 0.0090,
            "idio_vol": 0.0040,
            "risk_aversion": 5.0,
            "max_weight": 0.60,
        },
        params_doc={
            **BASE_DOC,
            "maturities": "Maturities of the CDS curve, in years.",
            "quoted_spreads": "Quoted par CDS spread of each maturity, in percent.",
            "recovery": "Recovery rate of the reference entity.",
            "risk_free": "Risk-free discount rate.",
            "level_vol": "Annual volatility of the curve level factor.",
            "slope_vol": "Annual volatility of the curve slope factor.",
            "idio_vol": "Annual volatility of the idiosyncratic spread noise.",
            "risk_aversion": "Mean-variance risk aversion.",
            "max_weight": "Long-only cap on the weight of each flattener package.",
        },
        imports="from scipy.optimize import brentq, least_squares, minimize",
        weights="long_short",
        risk_test=False,
        sweep=("slope_vol", [0.005, 0.009, 0.014, 0.020]),
        code=MV_LONG_ONLY + r'''
def _curve(p):
    """Maturities, quoted spreads (decimal) and the period length."""
    m = np.asarray(p.maturities, dtype=float)
    return m, np.asarray(p.quoted_spreads, dtype=float) / 100.0, 1.0 / float(p.ppy)


def _nelson_siegel(params, m):
    """Nelson-Siegel factor expansion of the credit curve."""
    beta0, beta1, beta2, tau = params
    x = np.asarray(m, dtype=float) / max(tau, 1e-6)
    loading = (1.0 - np.exp(-x)) / x
    return beta0 + beta1 * loading + beta2 * (loading - np.exp(-x))


def smooth_curve(p):
    """Nelson-Siegel fit to the quoted curve: the model's idea of fair value."""
    m, quoted, _ = _curve(p)
    sol = least_squares(lambda x: _nelson_siegel(x, m) - quoted,
                        x0=(quoted[-1], quoted[0] - quoted[-1], 0.0, 2.0),
                        bounds=([-1.0, -1.0, -1.0, 0.05], [1.0, 1.0, 1.0, 30.0]))
    return sol.x


def relative_value(p):
    """Quoted spread minus the smooth fitted spread, per maturity."""
    m, quoted, _ = _curve(p)
    return quoted - _nelson_siegel(smooth_curve(p), m)


def leg_integrals(m, hazard, maturity, rate):
    """Premium-leg and default-leg annuities under piecewise-constant hazards."""
    edges = np.concatenate([[0.0], m[m < maturity], [maturity]])
    premium, default, survival = 0.0, 0.0, 1.0
    for i in range(edges.size - 1):
        t0, t1 = edges[i], edges[i + 1]
        lam = hazard[min(i, hazard.size - 1)]
        if t1 <= t0:
            continue
        annuity = (1.0 - np.exp(-(rate + lam) * (t1 - t0))) / (rate + lam)
        discount = np.exp(-rate * t0)
        premium += survival * discount * annuity
        default += survival * discount * lam * annuity
        survival *= np.exp(-lam * (t1 - t0))
    return premium, default


def bootstrap_hazards(p, spreads=None):
    """Piecewise-constant hazard rates implied by a par CDS curve."""
    m, quoted, _ = _curve(p)
    curve = quoted if spreads is None else np.asarray(spreads, dtype=float)
    rate, recovery = float(p.risk_free), float(p.recovery)
    hazard = np.zeros(m.size)
    for j in range(m.size):
        def residual(x):
            trial = hazard.copy()
            trial[j] = x
            premium, default = leg_integrals(m, trial, m[j], rate)
            return premium * curve[j] - (1.0 - recovery) * default

        upper = 1.0
        while residual(upper) * residual(1e-9) > 0.0 and upper < 1000.0:
            upper *= 2.0
        hazard[j] = brentq(residual, 1e-9, upper, xtol=1e-13, rtol=1e-13)
    return hazard


def average_hazards(p, spreads=None):
    """Average hazard over the life of each maturity: -ln Q(m) / m.

    A rolling book earns the par spread of the maturity it holds and bears the
    *average* expected loss rate over that maturity, so these are the hazards
    that enter the carry calculation (the forward hazards drive the pricing).
    """
    m = np.asarray(p.maturities, dtype=float)
    hazard = bootstrap_hazards(p, spreads)
    edges = np.concatenate([[0.0], m[:-1]])
    survival = np.exp(-np.cumsum(hazard * (m - edges)))
    return -np.log(np.maximum(survival, 1e-12)) / m


def durations(p):
    """Modified duration of each maturity of the credit curve."""
    m, quoted, _ = _curve(p)
    return m / (1.0 + quoted)


def package_weights(p):
    """Matrix of duration-neutral flattener packages, one per short maturity."""
    D = durations(p)
    K = D.size
    P = np.zeros((K - 1, K))
    for j in range(K - 1):
        P[j, j] = D[-1] / (D[-1] - D[j])
        P[j, -1] = -D[j] / (D[-1] - D[j])
    return P


def _moments(p):
    """Expected return and covariance of every flattener package, per period."""
    m, quoted, h = _curve(p)
    D = durations(p)
    P = package_weights(p)
    params = smooth_curve(p)
    smooth = _nelson_siegel(params, m)
    shorter = _nelson_siegel(params, np.maximum(m - h, 1e-6))
    residual = relative_value(p)
    rolldown = D * (smooth - shorter)
    hazard = average_hazards(p, smooth)
    maturity_return = quoted * h + rolldown - hazard * (1.0 - float(p.recovery)) * h
    loadings = np.vstack([np.ones(m.size), m / m[-1]]).T
    omega = np.diag([float(p.level_vol) ** 2, float(p.slope_vol) ** 2])
    cov = (D ** 2)[:, None] * (loadings @ omega @ loadings.T) * (D ** 2)[None, :]
    cov += np.diag((float(p.idio_vol) * D) ** 2)
    return P @ maturity_return, (P @ cov @ P.T) * h


def simulate(p, rng):
    """Simulate the curve factors, the roll-down and the defaults per package."""
    m, quoted, h = _curve(p)
    D = durations(p)
    P = package_weights(p)
    w = optimal_weights(p)
    n, T = int(p.n_paths), int(p.T)
    K = m.size
    wb = np.full(K - 1, 1.0 / (K - 1))
    params = smooth_curve(p)
    smooth = _nelson_siegel(params, m)
    shorter = _nelson_siegel(params, np.maximum(m - h, 1e-6))
    carry = quoted * h + D * (smooth - shorter)
    hazard = average_hazards(p, smooth)
    loadings = np.vstack([np.ones(K), m / m[-1]]).T
    vols = np.array([float(p.level_vol), float(p.slope_vol)])
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        factors = rng.standard_normal((n, 2)) * vols[None, :] * np.sqrt(h)
        shock = (factors @ loadings.T) * D[None, :]
        shock += rng.standard_normal((n, K)) * float(p.idio_vol) * np.sqrt(h) * D[None, :]
        defaulted = (rng.random((n, K)) < hazard[None, :] * h).astype(float) * (1.0 - float(p.recovery))
        maturity_return = carry[None, :] + shock - defaulted
        package_return = maturity_return @ P.T
        r[t] = package_return @ w
        rb[t] = package_return @ wb
    maturity_weights = P.T @ w
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "net_duration": float(maturity_weights @ D),
            "rv_carry_weighted": float(w @ (P @ (quoted - smooth)) * p.ppy),
            "avg_hazard_10y": float(hazard[-1]),
            "max_package_leverage": float(np.abs(P).sum(axis=1).max()),
        },
    )
''',
        extra_tests=r'''
def test_smooth_curve_is_close_to_the_quotes() -> None:
    p = model.Params()
    m, quoted, _ = model._curve(p)
    fitted = model._nelson_siegel(model.smooth_curve(p), m)
    assert np.max(np.abs(fitted - quoted)) < 0.003


def test_bootstrapped_hazards_reprice_the_smooth_curve() -> None:
    p = model.Params()
    m, quoted, _ = model._curve(p)
    smooth = model._nelson_siegel(model.smooth_curve(p), m)
    hazard = model.bootstrap_hazards(p, smooth)
    recovery, rate = float(p.recovery), float(p.risk_free)
    for j in range(m.size):
        premium, default = model.leg_integrals(m, hazard, m[j], rate)
        assert abs(premium * smooth[j] - (1 - recovery) * default) < 1e-9


def test_every_package_is_duration_neutral() -> None:
    P = model.package_weights(model.Params())
    D = model.durations(model.Params())
    assert np.allclose(P @ D, 0.0, atol=1e-12)
    assert np.allclose(P.sum(axis=1), 1.0)


def test_relative_value_residuals_have_both_signs() -> None:
    residual = model.relative_value(model.Params())
    assert residual.max() > 0.0 and residual.min() < 0.0


def test_average_hazards_reprice_the_par_spreads() -> None:
    """For a par curve the average hazard times (1 - recovery) is the spread."""
    p = model.Params()
    m, quoted, _ = model._curve(p)
    smooth = model._nelson_siegel(model.smooth_curve(p), m)
    avg = model.average_hazards(p, smooth)
    assert np.max(np.abs(avg * (1.0 - float(p.recovery)) - smooth)) < 5e-3


def test_hazards_are_positive_and_finite() -> None:
    hazard = model.bootstrap_hazards(model.Params())
    assert np.all(hazard > 0.0) and np.all(np.isfinite(hazard))
''',
    ),
]
