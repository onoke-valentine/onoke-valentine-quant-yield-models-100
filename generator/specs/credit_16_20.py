"""Credit Derivative Optimization — models 16 to 25."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, MERTON_PD,
    COPULA_SIM, CREDIT_SIM,
)

CVA_BASE = {
    **BASE,
    "horizon": 1.0,
    "counterparty_spreads": (3.20, 1.45, 6.80, 2.10, 9.40, 0.95, 4.60, 1.80),
    "exposure_vols": (0.18, 0.11, 0.25, 0.15, 0.32, 0.07, 0.21, 0.13),
    "contract_yields": (1.85, 1.05, 3.40, 1.40, 4.10, 0.70, 2.30, 1.20),
    "cva_lgd": 0.60,
    "correlation": 0.20,
    "mtm_vol": 0.01,
    "risk_aversion": 10.0,
    "max_weight": 0.30,
}
CVA_DOC = {
    **BASE_DOC,
    "counterparty_spreads": "CDS spread of each counterparty, in percent.",
    "exposure_vols": "Annual volatility of the derivative exposure of each counterparty.",
    "contract_yields": "Annual fee/carry earned on each counterparty's contract, in percent.",
    "cva_lgd": "Loss given default of the bank on counterparty exposure.",
    "correlation": "One-factor correlation of counterparty defaults.",
    "mtm_vol": "Annual volatility of residual mark-to-market noise.",
    "horizon": "Maturity of the counterparty contracts, in years; the expected exposure is integrated over this horizon.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per counterparty.",
}

#: Shared plumbing for the CVA family: hazard from the counterparty CDS spread,
#: expected exposure of a growing (forward-like) exposure profile.
CVA_CORE = r'''
def _spread_lgd_h(p):
    """Counterparty spreads (decimal), loss given default and the period length."""
    return np.asarray(p.counterparty_spreads, dtype=float) / 100.0, float(p.cva_lgd), 1.0 / float(p.ppy)


def _hazard(p):
    """Risk-neutral default intensity implied by each counterparty's CDS spread."""
    spread, lgd, _ = _spread_lgd_h(p)
    tau = float(p.horizon)
    inner = np.clip((np.exp(-spread * tau) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    return -np.log(inner) / tau


def _period_pd(p):
    """Probability that a counterparty defaults within one period."""
    hazard = _hazard(p)
    return -np.expm1(-hazard / float(p.ppy))


def expected_exposure(p, t):
    """Expected exposure of every contract at time t, EE_k(t) = min(sigma_k sqrt(t), 1)."""
    sigma = np.asarray(p.exposure_vols, dtype=float)
    t = np.asarray(t, dtype=float)
    # (K,) or (T, K); a netting set's exposure is bounded by its notional
    return np.minimum(np.sqrt(t)[..., None] * sigma, 1.0)


def cva(p, exposure_fn=None):
    """Unilateral CVA per unit of notional of every counterparty, shape (K,)."""
    spread, lgd, h = _spread_lgd_h(p)
    K = spread.size
    grid = np.arange(1, int(p.T) + 1) * h
    hazard = _hazard(p)
    survival = np.exp(-hazard[None, :] * grid[:, None])
    prev = np.concatenate([np.ones((1, K)), survival[:-1]], axis=0)
    increment = prev - survival                     # default probability of each period
    exposure = expected_exposure(p, grid) if exposure_fn is None else exposure_fn(p, grid)
    return lgd * np.sum(increment * exposure, axis=0)


def survival_fraction(p):
    """Expected fraction of the horizon over which a counterparty is alive,

    E[min(tau_k, T)] / T = (1 - exp(-lambda_k T)) / (lambda_k T).
    """
    hazard = _hazard(p)
    horizon = float(p.T) / float(p.ppy)
    return -np.expm1(-hazard * horizon) / (hazard * horizon)


def net_yield(p):
    """CVA-adjusted annual yield of every contract, y_k E[min(tau_k, T)]/T - CVA_k / T."""
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0
    return fee * survival_fraction(p) - cva(p) / (float(p.T) / float(p.ppy))


def _loss_scale(p, exposure_fn=None):
    """Per-period standard deviation of the default loss of every contract."""
    spread, lgd, h = _spread_lgd_h(p)
    hazard = _hazard(p)
    horizon = float(p.T) * h
    p_bar = -np.expm1(-hazard * horizon) / int(p.T)          # average default probability per period
    exposure = expected_exposure(p, horizon) if exposure_fn is None else exposure_fn(p, horizon)
    return lgd * exposure * np.sqrt(p_bar)


def _moments(p):
    """Moments of the per-period return of the defaultable book.

    A contract pays its fee while the counterparty is alive and loses
    delta * EE(tau) at default, so its expected annual yield is
    y_k E[min(tau_k, T)]/T - CVA_k / T.  The loss standard deviation uses the
    end-of-horizon exposure and the average default probability per period,
    combined through the one-factor Gaussian copula with correlation rho.
    """
    s = _loss_scale(p)
    h = 1.0 / float(p.ppy)
    mu = net_yield(p) * h
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def default_times(p, rng, n):
    """Default times (in periods) of every counterparty, shape (n, K).

    The one-factor Gaussian copula x_k = sqrt(rho) y + sqrt(1 - rho) e_k gives
    the uniform u_k = Phi(x_k) and the default time tau_k = -log(1 - u_k) / lambda_k,
    so that P(tau_k <= t) = 1 - exp(-lambda_k t) for every counterparty.
    """
    hazard = _hazard(p)
    K = hazard.size
    rho = float(p.correlation)
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    uniform = np.clip(norm.cdf(shock), 1e-12, 1.0 - 1e-12)
    return -np.log1p(-uniform) / (hazard[None, :] / float(p.ppy))


def simulate(p, rng):
    """Simulate the default times, the fees earned while alive and the losses at default.

    The CVA charge of :func:`_moments` is the expectation of the losses that
    are realised here, so each loss is deducted exactly once, when it occurs.
    """
    spread, lgd, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0 * h
    tau = default_times(p, rng, n)                                   # (n, K), in periods
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(1, T + 1):
        exposure = expected_exposure(p, t * h)
        alive = tau > (t - 1)                                        # alive at the start of the period
        defaulted = alive & (tau <= t)                                # defaults within the period
        income = alive @ (w * fee)
        income_b = alive @ (wb * fee)
        loss = defaulted @ (w * lgd * exposure)
        loss_b = defaulted @ (wb * lgd * exposure)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t - 1] = income - loss + noise
        rb[t - 1] = income_b - loss_b + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "CVA_weighted": float(w @ cva(p)),
            "fee_weighted": float(w @ (np.asarray(p.contract_yields, dtype=float) / 100.0)),
            "net_yield_weighted": float(w @ net_yield(p)),
        },
    )
'''


SPECS = [
    # ------------------------------------------------------------------ 16
    dict(
        index=16,
        family="credit",
        slug="unilateral-cva-counterparty-portfolio",
        title="Unilateral CVA Counterparty Portfolio",
        summary="""Sizes a portfolio of derivative contracts across counterparties after
charging each one its unilateral credit valuation adjustment. The expected
exposure profile of every contract is integrated against the counterparty's
default probability to give a CVA per unit of notional, and notional is then
allocated where the fee income net of CVA is best per unit of counterparty
risk.""",
        math=r"""
**Counterparty credit valuation adjustment.** With expected exposure
$EE_k(t)$, loss given default $\delta$ and survival probability $Q_k(t)$ the
unilateral CVA of counterparty $k$ is the discounted expected loss,

$$
\mathrm{CVA}_k = \delta \int_0^T EE_k(t)\,dQ_k(t)
\;\approx\; \delta \sum_{j=1}^{T} EE_k(t_j)\big[Q_k(t_{j-1}) - Q_k(t_j)\big],
$$

where $Q_k(t) = e^{-\lambda_k t}$ and the intensity is implied by the
counterparty's CDS spread $s_k$ through the recovery-of-par relation
$\lambda_k = -\tfrac{1}{\tau}\ln\big[(e^{-s_k\tau} - \delta)/\delta\big]$ ... for
$\delta$ the loss given default, i.e. $e^{-s_k\tau} = (1-\delta) + \delta e^{-\lambda_k\tau}$.

**Exposure profile.** For a forward-like contract the expected exposure grows
with the square root of time, $EE_k(t) = \sigma_k\sqrt t$, with $\sigma_k$ the
annual volatility of the underlying.

**Defaultable yield.** A contract earning a fee $y_k$ per year pays it only until
the counterparty defaults, so its expected fee income is $y_k D_k$ with the
expected survival fraction

$$
D_k = \frac{\mathbb E[\min(\tau_k, T)]}{T} = \frac{1 - e^{-\lambda_k T}}{\lambda_k T},
$$

and its CVA-adjusted net yield is $y_k D_k - \mathrm{CVA}_k/T$. The book is
allocated by long-only mean-variance on $\mu_k = (y_k D_k - \mathrm{CVA}_k/T)h$
with the one-factor counterparty default covariance
$\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2)$,
$s_k = \delta\,EE_k(T)\sqrt{\bar p_k}$ and $\bar p_k = (1-e^{-\lambda_k T})/T$ the
average default probability per period.

**Simulation.** Default times are drawn once per scenario from the one-factor
Gaussian copula, $u_k = \Phi(\sqrt\rho\, y + \sqrt{1-\rho}\,\epsilon_k)$,
$\tau_k = -\ln(1-u_k)/\lambda_k$; a contract earns its fee while alive and loses
$\delta\,EE_k(\tau_k)$ when it defaults, so the expected simulated loss equals
the CVA charge.
""",
        defaults=CVA_BASE,
        params_doc=CVA_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("cva_lgd", [0.30, 0.60, 0.90]),
        code=MV_LONG_ONLY + CVA_CORE,
        extra_tests=r'''
def test_cva_increases_with_the_counterparty_spread() -> None:
    low = model.cva(model.Params(**{**model.DEFAULTS, "counterparty_spreads": tuple(1.0 for _ in range(8))}))
    high = model.cva(model.Params(**{**model.DEFAULTS, "counterparty_spreads": tuple(5.0 for _ in range(8))}))
    assert np.all(high > low)


def test_cva_increases_with_the_loss_given_default() -> None:
    low = model.cva(model.Params(**{**model.DEFAULTS, "cva_lgd": 0.30}))
    high = model.cva(model.Params(**{**model.DEFAULTS, "cva_lgd": 0.90}))
    assert np.all(high > low)


def test_expected_exposure_grows_with_the_square_root_of_time() -> None:
    p = model.Params()
    early = model.expected_exposure(p, 0.25)
    late = model.expected_exposure(p, 1.0)
    assert np.allclose(late, 2.0 * early)


def test_a_riskier_counterparty_pays_a_larger_cva_charge() -> None:
    charge = model.cva(model.Params())
    spreads = np.asarray(model.DEFAULTS["counterparty_spreads"], dtype=float)
    order = np.argsort(spreads)
    assert np.all(np.diff(charge[order]) >= 0.0)
''',
    ),
    # ------------------------------------------------------------------ 17
    dict(
        index=17,
        family="credit",
        slug="bilateral-cva-dva",
        title="Bilateral CVA / DVA Counterparty Portfolio",
        summary="""Extends the unilateral CVA model to a bilateral valuation: the bank
charges its counterparties for *their* default risk (CVA) and credits its own
default risk (DVA), so the net funding benefit of each contract is
CVA − DVA. Allocation then maximises fee income net of the bilateral adjustment.""",
        math=r"""
**Bilateral adjustment.** The bilateral credit valuation adjustment of a contract
with counterparty $k$ is

$$
\mathrm{BCVA}_k = \underbrace{\delta_c \int_0^T EE_k(t)\,dQ_k(t)}_{\mathrm{CVA}_k}
- \underbrace{\delta_b \int_0^T NEE_k(t)\,dQ_b(t)}_{\mathrm{DVA}_k},
$$

where $Q_b$ is the *bank's own* survival probability, $\delta_b$ the bank's loss
given default and $NEE_k(t)$ the negative expected exposure — the amount the
counterparty would lose if the bank defaulted. With a symmetric exposure profile
$NEE_k(t) = \kappa\, EE_k(t)$ for an exposure skew $\kappa$.

**Own default intensity.** $Q_b(t) = e^{-\lambda_b t}$ with $\lambda_b$ implied
by the bank's own CDS spread through the same recovery-of-par relation.

**First-to-default netting.** Each leg is only due if the other party is still
alive when the default happens, so with $Q_k$ the counterparty's and $Q_b$ the
bank's survival probability,

$$
\mathrm{CVA}_k = \delta_c \sum_j EE_k(t_j)\,Q_b(t_{j-1})\,[Q_k(t_{j-1}) - Q_k(t_j)],
\qquad
\mathrm{DVA}_k = \kappa\,\delta_b \sum_j EE_k(t_j)\,Q_k(t_{j-1})\,[Q_b(t_{j-1}) - Q_b(t_j)] .
$$

**Net yield and allocation.** The contract earns its fee only while both
parties are alive, $y_k D^{\text{joint}}_k$ with
$D^{\text{joint}}_k = (1 - e^{-(\lambda_k+\lambda_b)T})/((\lambda_k+\lambda_b)T)$,
so its net yield is $y_k D^{\text{joint}}_k - (\mathrm{CVA}_k - \mathrm{DVA}_k)/T$
and the book is allocated by long-only mean-variance on that quantity. The
simulation draws the counterparty default times from the one-factor copula and
the bank's own default time independently, and realises the fee, the loss and
the DVA gain exactly as defined above.
""",
        defaults={**CVA_BASE, "own_spread": 1.10, "own_lgd": 0.55, "exposure_skew": 0.85},
        params_doc={
            **CVA_DOC,
            "own_spread": "CDS spread of the bank itself, in percent (drives the DVA).",
            "own_lgd": "Loss given default of the bank, as seen by its counterparties.",
            "exposure_skew": "Negative expected exposure as a fraction of the positive exposure.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("own_spread", [0.40, 1.10, 2.50, 5.00]),
        code=MV_LONG_ONLY + CVA_CORE + r'''
def own_hazard(p):
    """Default intensity implied by the bank's own CDS spread."""
    lgd = float(p.own_lgd)
    tau = float(p.horizon)
    spread = float(p.own_spread) / 100.0
    inner = np.clip((np.exp(-spread * tau) - (1.0 - lgd)) / lgd, 1e-8, 1.0)
    return -np.log(inner) / tau


def cva(p):
    """CVA of every contract under first-to-default netting, shape (K,).

    delta_c * sum_j EE_k(t_j) Q_b(t_{j-1}) [Q_k(t_{j-1}) - Q_k(t_j)]: the loss is
    only suffered if the bank is still alive when the counterparty defaults.
    """
    spread, lgd, h = _spread_lgd_h(p)
    K = spread.size
    grid = np.arange(1, int(p.T) + 1) * h
    hazard = _hazard(p)
    survival = np.exp(-hazard[None, :] * grid[:, None])
    increment = np.concatenate([np.ones((1, K)), survival[:-1]], axis=0) - survival
    bank_alive = np.concatenate([[1.0], np.exp(-own_hazard(p) * grid[:-1])])[:, None]
    return lgd * np.sum(increment * expected_exposure(p, grid) * bank_alive, axis=0)


def dva(p):
    """Debit valuation adjustment of every contract, shape (K,).

    delta_b * kappa * sum_j EE_k(t_j) Q_k(t_{j-1}) [Q_b(t_{j-1}) - Q_b(t_j)]: the
    gain is only realised if the counterparty is still alive when the bank defaults.
    """
    spread, lgd, h = _spread_lgd_h(p)
    K = spread.size
    grid = np.arange(1, int(p.T) + 1) * h
    survival = np.exp(-_hazard(p)[None, :] * grid[:, None])
    cp_alive = np.concatenate([np.ones((1, K)), survival[:-1]])
    own = np.exp(-own_hazard(p) * grid)
    increment = (np.concatenate([[1.0], own[:-1]]) - own)[:, None]
    exposure = expected_exposure(p, grid) * float(p.exposure_skew)
    return float(p.own_lgd) * np.sum(increment * exposure * cp_alive, axis=0)


def joint_survival_fraction(p):
    """Expected fraction of the horizon over which both parties are alive,

    E[min(tau_k, tau_b, T)] / T = (1 - exp(-(lambda_k + lambda_b) T)) / ((lambda_k + lambda_b) T).
    """
    hazard = _hazard(p) + own_hazard(p)
    horizon = float(p.T) / float(p.ppy)
    return -np.expm1(-hazard * horizon) / (hazard * horizon)


def _moments(p):
    """Moments of the per-period return of the bilateral book."""
    spread, lgd, h = _spread_lgd_h(p)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0
    horizon = float(p.T) * h
    mu = (fee * joint_survival_fraction(p) - (cva(p) - dva(p)) / horizon) * h
    rho = float(p.correlation)
    s = _loss_scale(p)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Simulate the counterparty default times (CVA) and the bank's own default (DVA).

    A contract pays its fee while both parties are alive, loses delta * EE at
    the counterparty's default, and the bank realises the DVA gain at its own
    default. The bilateral charge of :func:`_moments` is the expectation of
    these realised quantities.
    """
    spread, lgd, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0 * h
    tau = default_times(p, rng, n)                                   # (n, K), in periods
    own = rng.random(n)
    tau_b = -np.log1p(-np.clip(own, 1e-12, 1.0 - 1e-12)) / (own_hazard(p) / float(p.ppy))
    gain_rate = float(p.own_lgd) * float(p.exposure_skew)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(1, T + 1):
        exposure = expected_exposure(p, t * h)
        alive = tau > (t - 1)                                        # counterparty alive at the start
        defaulted = alive & (tau <= t)                                # defaults within the period
        bank_alive = (tau_b > (t - 1))[:, None]
        bank_defaults = ((tau_b > (t - 1)) & (tau_b <= t))[:, None]
        open_ = alive & bank_alive                                    # both parties alive
        income = open_ @ (w * fee)
        income_b = open_ @ (wb * fee)
        hit = defaulted & bank_alive
        loss = hit @ (w * lgd * exposure)
        loss_b = hit @ (wb * lgd * exposure)
        gain = (alive & bank_defaults) @ (w * gain_rate * exposure)
        gain_b = (alive & bank_defaults) @ (wb * gain_rate * exposure)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t - 1] = income - loss + gain + noise
        rb[t - 1] = income_b - loss_b + gain_b + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "CVA_weighted": float(w @ cva(p)),
            "DVA_weighted": float(w @ dva(p)),
            "BCVA_weighted": float(w @ (cva(p) - dva(p))),
        },
    )
''',
        extra_tests=r'''
def test_dva_increases_with_the_bank_own_spread() -> None:
    low = model.dva(model.Params(**{**model.DEFAULTS, "own_spread": 0.40}))
    high = model.dva(model.Params(**{**model.DEFAULTS, "own_spread": 5.00}))
    assert np.all(high > low)


def test_bilateral_adjustment_is_below_the_unilateral_one() -> None:
    p = model.Params()
    assert np.all(model.cva(p) - model.dva(p) < model.cva(p))
    assert np.all(model.cva(p) - model.dva(p) > 0.0)


def test_own_hazard_matches_the_cds_inversion() -> None:
    p = model.Params()
    tau = float(p.horizon)
    spread = float(p.own_spread) / 100.0
    lgd = float(p.own_lgd)
    implied = -np.log((1.0 - lgd) + lgd * np.exp(-model.own_hazard(p) * tau)) / tau
    assert abs(implied - spread) < 1e-10
''',
    ),
    # ------------------------------------------------------------------ 18
    dict(
        index=18,
        family="credit",
        slug="wrong-way-risk-cva",
        title="Wrong-Way-Risk CVA Portfolio",
        summary="""Charges CVA under *wrong-way risk*: the exposure of each contract is driven
by the same factor that drives the counterparty's default probability, so
exposure is largest exactly when the counterparty is most likely to fail.
The model quantifies how much WWR adds to the CVA charge relative to the
independent-exposure case and re-optimises the book accordingly.""",
        math=r"""
**Wrong-way risk.** A single standard normal factor $Z$ drives both the exposure
and the default trigger of every counterparty,

$$
E_k(t \mid Z) = EE_k(t)\,e^{\beta Z - \frac12\beta^2},
\qquad
\tau_k \le t \;\Leftrightarrow\; \beta Z + \sqrt{1-\beta^2}\,\epsilon_k \;\ge\; \Phi^{-1}\big(1 - Q_k(t)\big),
$$

so that a large positive $Z$ raises the exposure and brings the default forward
with elasticity $\beta > 0$. Marginally $x_k = \beta Z + \sqrt{1-\beta^2}\,\epsilon_k$
is standard normal, so every counterparty keeps its own default distribution
$Q_k(t) = e^{-\lambda_k t}$; conditional on $Z$ the survival probability is

$$
Q_k(t \mid Z) = \Phi\!\left(\frac{\Phi^{-1}(1 - Q_k(t)) - \beta Z}{\sqrt{1-\beta^2}}\right),
$$

and the wrong-way CVA is

$$
\mathrm{CVA}^{\mathrm{WWR}}_k
= \delta\,\mathbb E_Z\Big[\sum_j \min\big(E_k(t_j \mid Z), 1\big)\,\big(Q_k(t_{j-1} \mid Z) - Q_k(t_j \mid Z)\big)\Big]
\;\ge\; \mathrm{CVA}^{\text{ind}}_k ,
$$

the inequality being the mathematical statement of wrong-way risk: exposure and
default probability are comonotone in $Z$, so the product of two positively
dependent quantities exceeds the product of their means (up to the notional cap).

**Quantification.** The model reports both charges and their ratio; the excess
$\mathrm{CVA}^{\mathrm{WWR}} - \mathrm{CVA}^{\text{ind}}$ is the wrong-way-risk
add-on that the allocation has to pay for.

**Allocation.** The contract pays its fee while the counterparty is alive,
$y_k D_k$ with $D_k = (1-e^{-\lambda_k T})/(\lambda_k T)$, so the WWR-adjusted
net yield is $y_k D_k - \mathrm{CVA}^{\mathrm{WWR}}_k/T$ and the book is
allocated by long-only mean-variance on $\mu_k$ built from it, with the
counterparty default covariance inflated by the wrong-way multiplier
$m_k = \mathrm{CVA}^{\mathrm{WWR}}_k / \mathrm{CVA}^{\text{ind}}_k$. The
simulation draws $Z$, the default times and the exposure at default exactly as
defined above, so the expected simulated loss equals the WWR CVA.
""",
        defaults={**CVA_BASE, "wwr_beta": 0.65},
        params_doc={
            **CVA_DOC,
            "wwr_beta": "Elasticity of both exposure and default intensity to the common factor.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("wwr_beta", [0.0, 0.35, 0.65, 1.00]),
        code=MV_LONG_ONLY + CVA_CORE + r'''
def wwr_cva(p, n=200000, seed=4242):
    """CVA under wrong-way risk, integrated over the common factor by simulation.

    One standard normal Z per scenario drives both the exposure,
    EE(t) * exp(beta Z - beta^2 / 2) capped at the notional, and the default
    trigger through a one-factor Gaussian copula,

        tau_k <= t   <=>   beta Z + sqrt(1 - beta^2) eps_k >= Phi^{-1}(1 - PD_k(t)).

    The marginal default distribution is preserved, so the whole difference to
    the independent CVA comes from exposure and default time being comonotone
    in Z: defaults concentrate on the scenarios in which the exposure is high.
    """
    rng = np.random.default_rng(seed)
    spread, lgd, h = _spread_lgd_h(p)
    K = spread.size
    T = int(p.T)
    hazard = _hazard(p)
    beta = float(p.wwr_beta)
    grid = np.arange(1, T + 1) * h
    exposure = expected_exposure(p, grid)                                 # (T, K)
    trigger = norm.isf(-np.expm1(-hazard[None, :] * grid[:, None]))       # (T, K)
    z = rng.standard_normal((n, 1))
    scaling = np.exp(beta * z - 0.5 * beta ** 2)
    survival_prev = np.ones((n, K))
    total = np.zeros(K)
    for j in range(T):
        survival = norm.cdf((trigger[j][None, :] - beta * z) / np.sqrt(1.0 - beta ** 2))
        ee = np.minimum(exposure[j][None, :] * scaling, 1.0)
        total += lgd * np.sum((survival_prev - survival) * ee, axis=0)
        survival_prev = survival
    return total / n


def independent_cva(p):
    """CVA with exposure independent of the default time (the wrong-way-free case)."""
    return cva(p)


def wwr_multiplier(p):
    """Wrong-way CVA divided by the independent CVA of every counterparty."""
    return wwr_cva(p) / np.maximum(cva(p), 1e-12)


def _moments(p):
    """Moments of the per-period return of the book under wrong-way risk."""
    spread, lgd, h = _spread_lgd_h(p)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0
    horizon = float(p.T) * h
    mu = (fee * survival_fraction(p) - wwr_cva(p) / horizon) * h
    rho = float(p.correlation)
    s = _loss_scale(p) * wwr_multiplier(p)                # exposure at default is inflated
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def wwr_default_times(p, rng, n):
    """Default times (in periods) and exposure scaling under the wrong-way copula.

    x_k = beta Z + sqrt(1 - beta^2) (sqrt(rho) y + sqrt(1 - rho) e_k) shares the
    factor Z with the exposure scaling exp(beta Z - beta^2 / 2); marginally
    x_k is standard normal, so every counterparty keeps its own default distribution.
    """
    hazard = _hazard(p)
    K = hazard.size
    beta = float(p.wwr_beta)
    rho = float(p.correlation)
    rest = np.sqrt(1.0 - beta ** 2)
    z = rng.standard_normal((n, 1))
    idio = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K))
    uniform = np.clip(norm.cdf(beta * z + rest * idio), 1e-12, 1.0 - 1e-12)
    tau = -np.log1p(-uniform) / (hazard[None, :] / float(p.ppy))     # periods
    scaling = np.exp(beta * z - 0.5 * beta ** 2)
    return tau, scaling


def simulate(p, rng):
    """Simulate the common factor, the default times it triggers and the exposure at default.

    The exposure at default is E_k(tau_k) = min(EE_k(tau_k) e^{beta Z - beta^2/2}, 1) and
    the fee accrues while the counterparty is alive, so the expected simulated loss
    equals the wrong-way CVA charge of :func:`_moments`.
    """
    spread, lgd, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0 * h
    tau, scaling = wwr_default_times(p, rng, n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(1, T + 1):
        exposure = np.minimum(expected_exposure(p, t * h)[None, :] * scaling, 1.0)
        alive = tau > (t - 1)
        defaulted = alive & (tau <= t)
        income = alive @ (w * fee)
        income_b = alive @ (wb * fee)
        loss = np.sum(defaulted * exposure * (w * lgd)[None, :], axis=1)
        loss_b = np.sum(defaulted * exposure * (wb * lgd)[None, :], axis=1)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t - 1] = income - loss + noise
        rb[t - 1] = income_b - loss_b + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "CVA_wwr_weighted": float(w @ wwr_cva(p)),
            "CVA_independent_weighted": float(w @ independent_cva(p)),
            "wwr_addon_weighted": float(w @ (wwr_cva(p) - independent_cva(p))),
        },
    )
''',
        extra_tests=r'''
def test_wrong_way_risk_raises_the_cva_charge() -> None:
    p = model.Params()
    assert np.all(model.wwr_cva(p) >= model.independent_cva(p) - 1e-6)
    assert model.wwr_multiplier(p).mean() > 1.05


def test_zero_elasticity_removes_the_wrong_way_effect() -> None:
    p = model.Params(**{**model.DEFAULTS, "wwr_beta": 0.0})
    assert np.allclose(model.wwr_cva(p), model.independent_cva(p), rtol=1e-8, atol=1e-10)


def test_the_wwr_addon_is_monotone_in_the_elasticity() -> None:
    low = model.wwr_cva(model.Params(**{**model.DEFAULTS, "wwr_beta": 0.20}))
    mid = model.wwr_cva(model.Params(**{**model.DEFAULTS, "wwr_beta": 0.65}))
    high = model.wwr_cva(model.Params(**{**model.DEFAULTS, "wwr_beta": 0.90}))
    assert low.sum() < mid.sum() < high.sum()''',
    ),
    # ------------------------------------------------------------------ 19
    dict(
        index=19,
        family="credit",
        slug="collateralised-cva-margin",
        title="Collateralised CVA with Margin Thresholds",
        summary="""Prices counterparty credit risk *after* collateral: exposure above a
threshold is collateralised, leaving only the threshold plus the volatility
driven by the margin period of risk exposed. The model shows how the collateral
terms (threshold, minimum transfer amount, margin period of risk) cut the CVA
charge and how the freed-up risk budget is re-allocated across counterparties.""",
        math=r"""
**Collateralised exposure.** Under the credit support annex the counterparty
posts collateral whenever the exposure exceeds the threshold $H_k$, so the
unsecured part of the exposure is $\min(EE_k(t), H_k)$. Margin is not posted
continuously: over the margin period of risk $\mathit{MPR}$ the exposure can move
by $\sigma_k\sqrt{\mathit{MPR}}$, the gap risk that collateral cannot cover. The
exposure that survives collateralisation is therefore

$$
E_k^{\text{coll}}(t) = \min\Big(\min\big(EE_k(t), H_k\big) + \underbrace{\sigma_k\sqrt{\mathit{MPR}}}_{\text{gap risk}},\ EE_k(t)\Big),
$$

where the outer cap makes sure that collateralising a contract can never
increase the exposure. A tighter threshold or a shorter margin period both
reduce the charge.

**Collateralised CVA.**

$$
\mathrm{CVA}^{\text{coll}}_k = \delta \int_0^T E_k^{\text{coll}}(t)\,dQ_k(t),
\qquad
\text{benefit} = \mathrm{CVA}_k - \mathrm{CVA}^{\text{coll}}_k \ge 0 .
$$

**Allocation.** The contract pays its fee while the counterparty is alive,
$y_k D_k$ with $D_k = (1-e^{-\lambda_k T})/(\lambda_k T)$, so the collateral-adjusted
net yield is $y_k D_k - \mathrm{CVA}^{\text{coll}}_k/T$ and the book is allocated
by long-only mean-variance on it. The model reports the collateral benefit per
counterparty — the reduction in the credit charge obtained by tightening the
credit support annex — and the simulation realises the losses on the
collateralised exposure, so the expected simulated loss equals the charge.
""",
        defaults={**CVA_BASE, "threshold": (0.10, 0.05, 0.25, 0.08, 0.35, 0.02, 0.18, 0.06), "margin_period_risk": 0.0833},
        params_doc={
            **CVA_DOC,
            "threshold": "Collateral threshold of each counterparty (uncollateralised exposure allowed).",
            "margin_period_risk": "Margin period of risk, in years (2 weeks = 0.0833).",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("margin_period_risk", [0.0417, 0.0833, 0.1667, 0.3333]),
        code=MV_LONG_ONLY + CVA_CORE + r'''
def collateralised_exposure(p, t):
    """Exposure of every contract after collateral, including the gap risk.

    Under the credit support annex the counterparty posts collateral whenever
    the exposure exceeds the threshold, so the unsecured part is min(EE, H).
    On top of it the bank is exposed to the move of the exposure over the
    margin period of risk, sigma * sqrt(MPR):

        E_coll(t) = min( min(EE(t), H) + sigma * sqrt(MPR),  EE(t) ).

    The outer cap makes sure that collateralising a contract can never
    increase the exposure.
    """
    sigma = np.asarray(p.exposure_vols, dtype=float)
    threshold = np.asarray(p.threshold, dtype=float)
    ee = expected_exposure(p, t)
    gap = sigma * np.sqrt(float(p.margin_period_risk))
    return np.minimum(np.minimum(ee, threshold) + gap, ee)


def collateralised_cva(p):
    """CVA computed on the collateralised exposure profile, shape (K,)."""
    return cva(p, exposure_fn=collateralised_exposure)


def _period_loss_scale(p):
    t_max = float(p.T) / float(p.ppy)
    return collateralised_exposure(p, np.array([t_max]))[0]


def _moments(p):
    """Moments of the per-period return of the collateralised book."""
    spread, lgd, h = _spread_lgd_h(p)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0
    horizon = float(p.T) * h
    mu = (fee * survival_fraction(p) - collateralised_cva(p) / horizon) * h
    rho = float(p.correlation)
    s = _loss_scale(p, exposure_fn=collateralised_exposure)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def simulate(p, rng):
    """Simulate the default times against the collateralised exposure profile.

    The collateralised CVA charge of :func:`_moments` is the expectation of the
    losses realised here, so each loss is deducted exactly once, when it occurs.
    """
    spread, lgd, h = _spread_lgd_h(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    fee = np.asarray(p.contract_yields, dtype=float) / 100.0 * h
    tau = default_times(p, rng, n)                                   # (n, K), in periods
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(1, T + 1):
        exposure = collateralised_exposure(p, t * h)
        alive = tau > (t - 1)
        defaulted = alive & (tau <= t)
        income = alive @ (w * fee)
        income_b = alive @ (wb * fee)
        loss = defaulted @ (w * lgd * exposure)
        loss_b = defaulted @ (wb * lgd * exposure)
        noise = p.mtm_vol * np.sqrt(h) * rng.standard_normal(n)
        r[t - 1] = income - loss + noise
        rb[t - 1] = income_b - loss_b + noise
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "CVA_uncollateralised": float(w @ cva(p)),
            "CVA_collateralised": float(w @ collateralised_cva(p)),
            "collateral_benefit": float(w @ (cva(p) - collateralised_cva(p))),
        },
    )
''',
        extra_tests=r'''
def test_collateralisation_reduces_the_cva_charge() -> None:
    p = model.Params()
    assert np.all(model.collateralised_cva(p) <= model.cva(p))
    assert np.sum(model.collateralised_cva(p)) < np.sum(model.cva(p))


def test_a_longer_margin_period_of_risk_raises_the_charge() -> None:
    low = model.collateralised_cva(model.Params(**{**model.DEFAULTS, "margin_period_risk": 0.02}))
    high = model.collateralised_cva(model.Params(**{**model.DEFAULTS, "margin_period_risk": 0.50}))
    assert np.all(high >= low)
    assert high.sum() > low.sum()                 # gap risk grows with the margin period


def test_the_collateral_benefit_grows_with_the_threshold() -> None:
    tight = tuple(0.01 for _ in range(8))
    loose = tuple(0.60 for _ in range(8))
    benefit_tight = model.cva(model.Params(**{**model.DEFAULTS, "threshold": tight})) - \
        model.collateralised_cva(model.Params(**{**model.DEFAULTS, "threshold": tight}))
    benefit_loose = model.cva(model.Params(**{**model.DEFAULTS, "threshold": loose})) - \
        model.collateralised_cva(model.Params(**{**model.DEFAULTS, "threshold": loose}))
    assert np.all(benefit_tight > benefit_loose)
''',
    ),
    # ------------------------------------------------------------------ 20
    dict(
        index=20,
        family="credit",
        slug="historical-simulation-credit-var",
        title="Age-Weighted Historical-Simulation Credit VaR",
        summary="""Replaces the Monte-Carlo copula with a historical simulation: a fixed panel
of realised credit scenarios (spread moves, migrations and defaults) is
re-weighted with exponentially decaying age weights so that recent stress
matters more, and the portfolio is chosen to maximise the weighted expected
return subject to a limit on the historical 95% expected shortfall.""",
        math=r"""
**Age-weighted historical scenarios.** With scenario dates $t_1 < \dots < t_N$
and decay factor $\lambda \in (0,1)$ the weight of scenario $i$ is

$$
\omega_i = \frac{\lambda^{\,N-i}}{\sum_{j}\lambda^{\,N-j}},
\qquad
\hat\mu_k = \sum_i \omega_i\, r_{k,i},
$$

so the estimator is the exponentially weighted mean of the historical period
returns — the same recursion as an EWMA volatility forecast, applied to the
whole panel.

**Weighted expected shortfall.** The weighted $\alpha$-quantile $q_\alpha$ solves
$\sum_i \omega_i \mathbf 1\{r_{p,i} \le q_\alpha\} \ge \alpha$ and the expected
shortfall of the portfolio $r_{p,i} = \mathbf w^\top\mathbf r_i$ is

$$
\mathrm{ES}_\alpha(\mathbf w) = \frac{\sum_i \omega_i\, r_{p,i}\,\mathbf 1\{r_{p,i} \le q_\alpha\}}
{\sum_i \omega_i\,\mathbf 1\{r_{p,i} \le q_\alpha\}} .
$$

**Allocation.** Weights solve

$$
\max_{\mathbf w}\ \hat{\boldsymbol\mu}^{\top}\mathbf w
\quad\text{s.t.}\quad
\mathrm{ES}_{95}(\mathbf w) \ge -L,\;\; \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

i.e. yield is maximised subject to a hard limit $L$ on the weighted historical
expected shortfall. The reported benchmark statistics are computed by
re-sampling the historical panel with the age weights.
""",
        defaults={
            **BASE, **CREDIT,
            "decay": 0.97,
            "scenario_spread_vol": 0.55,
            "scenario_drift": 0.10,
            "es_limit": 0.06,
            "es_alpha": 0.95,
            "shock_scale": 0.05,
        },
        params_doc={
            **CREDIT_DOC,
            "decay": "Exponential age-decay factor of the historical scenarios.",
            "scenario_spread_vol": "Annual volatility of the historical spread moves.",
            "scenario_drift": "Annual drift of the historical spread moves.",
            "es_limit": "Maximum weighted 95% expected shortfall of a one-year loss, as a fraction.",
            "es_alpha": "Confidence level of the expected-shortfall constraint.",
            "shock_scale": "Duration used to translate a spread move into a bond return.",
        },
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=False,
        sweep=("decay", [0.90, 0.97, 0.99, 1.00]),
        code=MV_LONG_ONLY + MERTON_PD + r'''
def historical_panel(p, n_scenarios=600, seed=5150):
    """A fixed panel of historical one-year credit scenarios (spread move + default)."""
    rng = np.random.default_rng(seed)
    spread, lgd, _ = _spread_lgd_h(p)
    K = spread.size
    hazard = _hazard(p)
    z = rng.standard_normal((n_scenarios, 1))
    idio = rng.standard_normal((n_scenarios, K))
    shock = p.scenario_drift + p.scenario_spread_vol * (0.6 * z + 0.8 * idio)
    defaulted = (rng.random((n_scenarios, K)) < (1.0 - np.exp(-hazard[None, :])))
    carry = spread[None, :] * 1.0
    returns = carry + shock * float(p.shock_scale) - defaulted * lgd
    dates = np.arange(n_scenarios)
    return returns, dates


def age_weights(p, n):
    """Exponentially decaying age weights, normalised to sum to one."""
    ages = np.arange(n)
    raw = float(p.decay) ** (n - 1 - ages)
    return raw / raw.sum()


def _moments(p):
    """Age-weighted mean and covariance of the historical panel."""
    returns, dates = historical_panel(p)
    omega = age_weights(p, returns.shape[0])
    mean = omega @ returns
    centred = returns - mean[None, :]
    cov = (centred * omega[:, None]).T @ centred
    return mean, cov


def weighted_expected_shortfall(returns, weights, omega, alpha=0.95):
    """Age-weighted expected shortfall of a portfolio of the historical scenarios."""
    portfolio = returns @ np.asarray(weights, dtype=float)
    order = np.argsort(portfolio)
    cumulative = np.cumsum(omega[order])
    cut = int(np.searchsorted(cumulative, 1.0 - alpha))
    tail = order[: max(cut, 1)]
    return float(np.sum(omega[tail] * portfolio[tail]) / np.sum(omega[tail]))


def _mean_variance_weights(p, mu, S, gamma):
    """Long-only mean-variance solution for a given risk aversion."""
    K = mu.size
    res = minimize(
        lambda w: -(w @ mu - 0.5 * gamma * (w @ S @ w)),
        np.full(K, 1.0 / K),
        jac=lambda w: -(mu - gamma * (S @ w)),
        method="SLSQP",
        bounds=[(0.0, float(p.max_weight))] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(K)}],
        options={"maxiter": 400, "ftol": 1e-12},
    )
    w = np.clip(np.nan_to_num(res.x if res.success else np.full(K, 1.0 / K), nan=0.0), 0.0, None)
    return w / w.sum()


def optimal_weights(p):
    """Maximise the age-weighted yield subject to the historical ES limit.

    Risk aversion is the single knob that trades yield against tail risk, and
    the weighted expected shortfall is monotone in it, so the tightest feasible
    risk aversion is found by bisection: smaller gamma is more aggressive and
    breaches the limit, larger gamma is always feasible.
    """
    mu, S = _moments(p)
    returns, _ = historical_panel(p)
    omega = age_weights(p, returns.shape[0])
    limit = float(p.es_limit)
    feasible = lambda w: weighted_expected_shortfall(returns, w, omega, float(p.es_alpha)) >= -limit
    low, high = 1.0, 4.0
    while not feasible(_mean_variance_weights(p, mu, S, high)):
        high *= 4.0
        if high > 1e7:
            break
    for _ in range(30):
        mid = 0.5 * (low + high)
        if feasible(_mean_variance_weights(p, mu, S, mid)):
            high = mid
        else:
            low = mid
    return _mean_variance_weights(p, mu, S, high)


def simulate(p, rng):
    """Bootstrap the historical panel with its age weights."""
    returns, _ = historical_panel(p)
    omega = age_weights(p, returns.shape[0])
    w = optimal_weights(p)
    K = returns.shape[1]
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    h = 1.0 / float(p.ppy)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        draw = rng.choice(returns.shape[0], size=n, p=omega)
        r[t] = returns[draw] @ w * h
        rb[t] = returns[draw] @ wb * h
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "weighted_yield": float(omega @ returns @ w),
            "historical_ES95": weighted_expected_shortfall(returns, w, omega, float(p.es_alpha)),
            "effective_scenarios": float(1.0 / np.sum(omega ** 2)),
        },
    )
''',
        extra_tests=r'''
def test_age_weights_sum_to_one_and_favour_recent_scenarios() -> None:
    omega = model.age_weights(model.Params(), 100)
    assert abs(omega.sum() - 1.0) < 1e-12
    assert omega[-1] > omega[0]


def test_uniform_decay_gives_equal_weights() -> None:
    omega = model.age_weights(model.Params(**{**model.DEFAULTS, "decay": 1.0}), 50)
    assert np.allclose(omega, 1.0 / 50)


def test_the_historical_panel_is_deterministic() -> None:
    first, _ = model.historical_panel(model.Params())
    second, _ = model.historical_panel(model.Params())
    assert np.allclose(first, second)


def test_the_optimised_book_respects_the_expected_shortfall_limit() -> None:
    p = model.Params()
    returns, _ = model.historical_panel(p)
    omega = model.age_weights(p, returns.shape[0])
    w = model.optimal_weights(p)
    assert model.weighted_expected_shortfall(returns, w, omega, p.es_alpha) >= -p.es_limit - 1e-6
''',
    ),
]
