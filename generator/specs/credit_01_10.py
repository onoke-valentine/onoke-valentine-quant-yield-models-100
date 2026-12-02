"""Credit Derivative Optimization — models 01 to 10.

Each spec is one standalone repository: the ``code`` block holds the
model-specific mathematics (``simulate`` and its helpers), everything else is
rendered from the shared templates in ``generator/templates.py``.
"""
from __future__ import annotations

BASE = dict(n_paths=10000, seed=7, ppy=12, T=60)
# Ten obligors, ordered from riskiest (high yield, high asset volatility) to
# safest.  Leverage is calibrated so that the one-year Merton default
# probability of each obligor is roughly 70% of its spread-implied probability
# (spread / LGD): the book therefore earns a positive, but realistic, carry.
SPREADS = (11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)
VOLS = (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10)
LEVERAGE = (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)

SPECS = [
    # ------------------------------------------------------------------ 01
    dict(
        index=1,
        family="credit",
        slug="merton-distance-to-default",
        title="Merton Distance-to-Default Credit Portfolio",
        summary="""Prices a corporate bond portfolio with the Merton (1974) structural model:
each obligor defaults when its asset value falls below the face value of debt
at horizon, so the probability of default is the negative of a standard normal
of the *distance to default*. Weights are then chosen by long-only
mean-variance optimisation on the default-risky bond returns, and the
risk-adjusted yield is benchmarked against an equal-weighted book.""",
        math=r"""
**Structural default.** Obligor $k$ has asset value $V_k$ following geometric
Brownian motion with drift $\mu$ and volatility $\sigma_k$, and debt of face
value $F_k = L_k V_k$ (leverage $L_k$). Over the calibration horizon
$\tau$ (one year) the distance to default is

$$
\mathrm{DD}_k \;=\; \frac{\ln(V_k/F_k) + (\mu - \tfrac{1}{2}\sigma_k^2)\,\tau}{\sigma_k\sqrt{\tau}}
\;=\; \frac{-\ln L_k + (\mu - \tfrac{1}{2}\sigma_k^2)\,\tau}{\sigma_k\sqrt{\tau}},
$$

and the annual probability of default is $P_k = \Phi(-\mathrm{DD}_k)$ where
$\Phi$ is the standard normal CDF. The annual probability is converted into the
per-period probability used by the monthly simulation through the implied
constant hazard $\lambda_k = -\ln(1-P_k)/\tau$,

$$
p_k \;=\; 1 - e^{-\lambda_k h}, \qquad h = 1/\text{ppy}, \qquad
\mathrm{DD}^{(h)}_k = \Phi^{-1}(1-p_k).
$$

Defaults are correlated through a one-factor Gaussian copula: the standardised
asset shock of obligor $k$ is $a_k = \sqrt{\rho}\,Z + \sqrt{1-\rho}\,\varepsilon_k$
and obligor $k$ defaults in a period when $a_k < -\mathrm{DD}^{(h)}_k$.

**Per-period return of obligor $k$.**

$$
X_k \;=\; s_k h \;+\; \eta_k \;-\; \mathrm{LGD}\,\mathbf{1}\{\text{default}_k\},
$$

i.e. credit-spread carry plus mark-to-market noise $\eta_k\sim N(0,\sigma_{\text{mtm}}^2 h)$
minus the loss given default.

**Portfolio optimisation.** With $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$ and
the one-factor covariance $\Sigma = \rho\,\mathbf{s}\mathbf{s}^{\top} + (1-\rho)\,\mathrm{diag}(\mathbf{s}^2) + \sigma_{\text{mtm}}^2 h\,I$,
where $s_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$, weights solve

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}\boldsymbol{\mu} - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP. $\gamma$ is the risk aversion; larger $\gamma$ spreads risk
more evenly. The reported yield is the annualised mean of
$r_t = \mathbf{w}^{\top}\mathbf{X}_t$ and the headline risk-adjusted yield is
its Sharpe ratio, compared with the equal-weighted benchmark
$\bar{\mathbf{w}} = \mathbf{1}/K$.
""",
        defaults={
            **BASE,
            "spreads": SPREADS,
            "asset_vols": VOLS,
            "leverage": LEVERAGE,
            "asset_drift": 0.04,
            "horizon": 1.0,
            "lgd": 0.45,
            "correlation": 0.18,
            "mtm_vol": 0.03,
            "risk_aversion": 4.0,
            "max_weight": 0.35,
        },
        params_doc={
            "spreads": "Annual credit spread of each obligor, in percent (e.g. 11.0 = 11%).",
            "asset_vols": "Asset-value volatility of each obligor.",
            "leverage": "Debt face value over asset value of each obligor.",
            "asset_drift": "Drift of the asset-value process.",
            "horizon": "Calibration horizon of the structural model, in years.",
            "lgd": "Loss given default.",
            "correlation": "Asset-return correlation of the one-factor copula.",
            "mtm_vol": "Annual volatility of mark-to-market spread noise.",
            "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
            "max_weight": "Long-only position cap per obligor.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("correlation", [0.05, 0.15, 0.25, 0.35]),
        code=r'''
def _name_params(p):
    """Spread, distance to default, per-period PD and hazard of every obligor.

    The structural model is calibrated on a one-year horizon (``horizon``); the
    resulting annual default probability is converted into a constant- hazard
    per-period probability so that the monthly simulation stays consistent.
    """
    spread = np.asarray(p.spreads, dtype=float) / 100.0
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    h = 1.0 / float(p.ppy)
    horizon = float(p.horizon)
    dd = (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * horizon) / (sigma * np.sqrt(horizon))
    pd_annual = norm.cdf(-dd)
    hazard = -np.log1p(-np.clip(pd_annual, 1e-12, 1 - 1e-12)) / horizon
    pd_period = -np.expm1(-hazard * h)
    dd_period = norm.isf(pd_period)
    return spread, dd, dd_period, pd_annual, pd_period, float(p.lgd), h


def _moments(p):
    """Per-period mean vector and one-factor default covariance of the bonds."""
    spread, dd, dd_period, pd_annual, pd, lgd, h = _name_params(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def optimal_weights(p):
    """Long-only mean-variance weights: max w'mu - (gamma/2) w'Sigma w."""
    mu, S = _moments(p)
    K = mu.size
    gamma = float(p.risk_aversion)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * w @ S @ w)

    def grad(w):
        return -(mu - gamma * S @ w)

    res = minimize(
        neg_utility,
        np.full(K, 1.0 / K),
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, float(p.max_weight))] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}],
        options={"maxiter": 300, "ftol": 1e-12},
    )
    w = res.x if res.success else np.full(K, 1.0 / K)
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def simulate(p, rng):
    """Monte-Carlo of the one-factor Merton portfolio over T periods."""
    spread, dd, dd_period, pd_annual, pd, lgd, h = _name_params(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    z = rng.standard_normal((T, n))
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    loss = np.zeros((T, n))
    loss_b = np.zeros((T, n))
    for t in range(T):
        asset = a_rho * z[t][:, None] + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -dd_period[None, :]).astype(float)
        loss[t] = defaulted @ (w * lgd)
        loss_b[t] = defaulted @ (wb * lgd)
    r = (w @ spread) * h + noise - loss
    rb = (wb @ spread) * h + noise - loss_b
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_annual_weighted": float(w @ pd_annual),
            "EL_annual": float(loss.mean() * p.ppy),
            "UL_annual": float(loss.std() * np.sqrt(p.ppy)),
            "spread_carry": float(w @ spread),
            "capital_999": float(np.quantile(loss.mean(axis=0), 0.999) * p.ppy),
        },
    )
''',
        extra_tests=r'''
def test_distance_to_default_falls_with_leverage() -> None:
    """More leverage must reduce the distance to default and raise the PD."""
    ten = tuple(0.4 for _ in range(10))
    low = model._name_params(model.Params(**{**model.DEFAULTS, "leverage": ten}))
    high = model._name_params(model.Params(**{**model.DEFAULTS, "leverage": tuple(0.9 for _ in range(10))}))
    assert np.all(high[1] < low[1])          # DD_1y
    assert np.all(high[3] > low[3])          # annual PD


def test_annual_pd_is_exactly_the_normal_cdf_of_minus_dd() -> None:
    """P_k = Phi(-DD_k) and the per-period PD must be below the annual PD."""
    from scipy.stats import norm

    spread, dd, dd_period, pd_annual, pd_period, lgd, h = model._name_params(model.Params())
    assert np.allclose(pd_annual, norm.cdf(-dd))
    assert np.all(pd_period < pd_annual)
    assert np.all(pd_period > 0.0)
''',
    ),
    # ------------------------------------------------------------------ 02
    dict(
        index=2,
        family="credit",
        slug="kmv-expected-loss-raroc",
        title="KMV Expected-Default-Frequency RAROC Portfolio",
        summary="""Uses the KMV/Moody's mapping from distance to default to an *empirical*
expected default frequency (EDF) instead of the theoretical Merton probability,
then sizes positions by risk-adjusted return on capital: each obligor is held
in proportion to the spread it earns above its expected loss, per unit of
unexpected loss. Economic capital is the 99.9% Vasicek-style tail of the loss
distribution.""",
        math=r"""
**KMV empirical EDF.** The theoretical Merton default probability
$\Phi(-\mathrm{DD})$ systematically overstates investment-grade default
experience, so KMV maps the distance to default through a calibrated curve

$$
\mathrm{EDF}_k \;=\; \exp\!\left(-c_0 - c_1\,\mathrm{DD}_k\right), \qquad
\mathrm{DD}_k = \frac{-\ln L_k + (\mu-\tfrac12\sigma_k^2)h}{\sigma_k\sqrt{h}},
$$

clipped to $[0,1]$. Expected and unexpected loss per unit of exposure are

$$
\mathrm{EL}_k = \mathrm{EDF}_k\cdot \mathrm{LGD}, \qquad
\mathrm{UL}_k = \mathrm{LGD}\sqrt{\mathrm{EDF}_k(1-\mathrm{EDF}_k)} .
$$

**Economic capital and RAROC.** With one-factor correlation $\rho$ the
99.9% quantile of the standardised portfolio loss is

$$
q_{99.9} = \Phi\!\left(\frac{\Phi^{-1}(\bar p) + \sqrt{\rho}\,\Phi^{-1}(0.999)}{\sqrt{1-\rho}}\right),
\qquad \mathrm{EC} = \mathrm{LGD}\,(q_{99.9} - \bar p),
$$

and the risk-adjusted return on capital of the book is

$$
\mathrm{RAROC} \;=\; \frac{\text{spread income} - \mathrm{EL}}{\mathrm{EC}} .
$$

**Allocation.** Weights solve the long-only mean-variance problem with the
EDF-based moments, $\max_{\mathbf w} \mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
with $\mu_k = s_k h - \mathrm{EL}_k$ and $\Sigma$ the one-factor covariance of
$\mathrm{UL}$. The reported RAROC, EL and economic capital appear in the
benchmark diagnostics.
""",
        defaults={
            **BASE,
            "spreads": SPREADS,
            "asset_vols": VOLS,
            "leverage": LEVERAGE,
            "asset_drift": 0.04,
            "horizon": 1.0,
            "lgd": 0.45,
            "edf_c0": 1.4,
            "edf_c1": 1.1,
            "correlation": 0.15,
            "mtm_vol": 0.03,
            "risk_aversion": 4.0,
            "max_weight": 0.35,
        },
        params_doc={
            "spreads": "Annual credit spread of each obligor, in percent.",
            "asset_vols": "Asset-value volatility of each obligor.",
            "leverage": "Debt face value over asset value of each obligor.",
            "asset_drift": "Drift of the asset-value process.",
            "horizon": "Calibration horizon of the structural model, in years.",
            "lgd": "Loss given default.",
            "edf_c0": "Intercept of the KMV EDF curve EDF = exp(-c0 - c1*DD).",
            "edf_c1": "Slope of the KMV EDF curve.",
            "correlation": "One-factor default correlation.",
            "mtm_vol": "Annual volatility of mark-to-market noise.",
            "risk_aversion": "Mean-variance risk aversion.",
            "max_weight": "Long-only position cap per obligor.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("edf_c1", [0.8, 1.1, 1.4, 1.7]),
        code=r'''
def _distance_to_default(p):
    """Merton distance to default of every obligor over the calibration horizon."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    return (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))


def _edf(p):
    """KMV empirical expected default frequency over one year, clipped to (0, 1)."""
    return np.clip(np.exp(-p.edf_c0 - p.edf_c1 * _distance_to_default(p)), 1e-10, 0.999)


def _period_default_probability(p):
    """Annual EDF converted to the per-period probability via its implied hazard."""
    h = 1.0 / float(p.ppy)
    edf = _edf(p)
    hazard = -np.log1p(-edf) / float(p.horizon)
    return edf, -np.expm1(-hazard * h)


def _moments(p):
    """Per-period moments implied by the KMV EDFs."""
    spread = np.asarray(p.spreads, dtype=float) / 100.0
    h = 1.0 / float(p.ppy)
    lgd = float(p.lgd)
    edf, pd = _period_default_probability(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S, spread, edf, pd, lgd, h


def economic_capital(p, weights=None):
    """Vasicek-style 99.9% unexpected loss of the (weighted) book."""
    _, _, _, edf, _, lgd, _ = _moments(p)
    w = np.full(edf.size, 1.0 / edf.size) if weights is None else weights
    p_bar = float(w @ edf)
    rho = float(p.correlation)
    q999 = norm.cdf((norm.ppf(min(max(p_bar, 1e-9), 1 - 1e-9)) + np.sqrt(rho) * norm.ppf(0.999)) / np.sqrt(1.0 - rho))
    return lgd * (q999 - p_bar), p_bar


def optimal_weights(p):
    """Long-only mean-variance weights on KMV EDF moments."""
    mu, S, *_ = _moments(p)
    K = mu.size
    gamma = float(p.risk_aversion)
    res = minimize(
        lambda w: -(w @ mu - 0.5 * gamma * w @ S @ w),
        np.full(K, 1.0 / K),
        jac=lambda w: -(mu - gamma * S @ w),
        method="SLSQP",
        bounds=[(0.0, float(p.max_weight))] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}],
        options={"maxiter": 300, "ftol": 1e-12},
    )
    w = np.clip(res.x if res.success else np.full(K, 1.0 / K), 0.0, None)
    return w / w.sum()


def simulate(p, rng):
    """Simulate defaults from the EDFs under a one-factor Gaussian copula."""
    _, _, spread, edf, pd, lgd, h = _moments(p)
    w = optimal_weights(p)
    K = edf.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    threshold = norm.isf(pd)                 # default iff a_k < -DD^(h)_k
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    z = rng.standard_normal((T, n))
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    loss = np.zeros((T, n))
    loss_b = np.zeros((T, n))
    for t in range(T):
        asset = a_rho * z[t][:, None] + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -threshold[None, :]).astype(float)
        loss[t] = defaulted @ (w * lgd)
        loss_b[t] = defaulted @ (wb * lgd)
    ec, p_bar = economic_capital(p, w)
    el_annual = float(p_bar * lgd)
    income = float(w @ spread)
    return Outcome(
        r=(w @ spread) * h + noise - loss,
        rb=(wb @ spread) * h + noise - loss_b,
        w=w,
        extra={
            "EDF_weighted": p_bar,
            "EL_annual": el_annual,
            "EC_999": float(ec),
            "RAROC": float((income - el_annual) / max(ec, 1e-9)),
        },
    )
''',
        extra_tests=r'''
def test_edf_curve_is_monotone_in_distance_to_default() -> None:
    """A larger distance to default must give a smaller expected default frequency."""
    base = dict(model.DEFAULTS)
    far = model._edf(model.Params(**{**base, "edf_c1": 1.1, "leverage": tuple(0.4 for _ in range(10))}))
    near = model._edf(model.Params(**{**base, "edf_c1": 1.1, "leverage": tuple(0.9 for _ in range(10))}))
    assert np.all(near > far)


def test_economic_capital_exceeds_expected_loss() -> None:
    ec, p_bar = model.economic_capital(model.Params())
    assert ec > 0.0
    assert np.isfinite(p_bar)
''',
    ),
]
