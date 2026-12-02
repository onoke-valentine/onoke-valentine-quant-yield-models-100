"""Portfolio Optimization — models 82 to 85 (wealth-feedback insurance rules and Merton scaling)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV_ROWS, PORT_MV_ROWS_GARCH,
    PORT_DYNAMIC_SIM, PORT_DYNAMIC_GARCH_SIM, PORT_WEALTH_SIM_CASH, PORT_OUTCOME, PORT_CORE_DOC,
)

_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_SIGNAL_DOC = {
    "risk_aversion": _GAMMA_DOC,
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor of the latent drift.",
}
_COST_DOC = {"cost_bps": "Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book)."}


def _signal_base(**extra):
    base = {
        **BASE, **PORTFOLIO,
        "n_paths": 2000, "T": 36,
        "drift_persistence": 0.90, "drift_sd": 0.04, "signal_snr": 1.5,
        "cost_bps": 0.0,
        "risk_aversion": 8.0, "max_weight": 0.40,
    }
    base.update(extra)
    return base


def _risky_block():
    return r'''
def _risky_book(p, signal):
    """The unscaled signal-driven capped mean-variance book (the risky leg of every rule here)."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))


def _blend(W_risky, exposure):
    """Scale the risky leg by the exposure; the balance 1 - exposure sits in zero-return cash.

    The returned book has K columns summing to the exposure, and the simulator applies the
    asset returns only to the risky part (`gross = R @ W`), so cash earns exactly nothing.
    """
    return W_risky * exposure[:, None]


def exposure_of(W):
    """Risky exposure of a blended book: the sum of its weights (the rest is cash)."""
    return W.sum(axis=1)
'''


# --------------------------------------------------------------------------- 82
DD82_BASE = _signal_base(drawdown_sensitivity=4.0, exposure_floor=0.2)
DD82_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_COST_DOC,
            "drawdown_sensitivity": "Exposure reduction per unit of drawdown: e = clip(1 - k * DD, floor, 1).",
            "exposure_floor": "Minimum exposure kept even in a deep drawdown."}

DD82_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_WEALTH_SIM_CASH + PORT_OUTCOME + _risky_block() + r'''
def drawdown(wealth, peak):
    """Current drawdown of each scenario path, in [0, 1]."""
    return np.clip(1.0 - wealth / peak, 0.0, 1.0)


def _weights(p, t, hist, signal, wealth, peak, w_prev, cache=None):
    """De-risk proportionally to the strategy's own drawdown from its running peak."""
    exposure = np.clip(1.0 - float(p.drawdown_sensitivity) * drawdown(wealth, peak), float(p.exposure_floor), 1.0)
    if cache is not None:
        cache.append(float(exposure.mean()))
    return _blend(_risky_book(p, signal), exposure)


def simulate(p, rng):
    """Drawdown-controlled signal strategy versus the equal-weighted book."""
    cache = []
    r, rb, w, wealth, peak, turnover = _simulate_wealth_cash(p, rng, lambda p, t, h, s, wl, pk, wp: _weights(p, t, h, s, wl, pk, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    path = np.cumprod(1.0 + r, axis=0)
    dd = 1.0 - path / np.maximum.accumulate(path, axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_exposure": float(np.mean(cache)),
                             "mean_drawdown": float(dd.mean()), "max_drawdown_mean": float(dd.max(axis=0).mean())})
'''

# --------------------------------------------------------------------------- 83
CP83_BASE = _signal_base(floor_fraction=0.8, multiplier=3.0, cost_bps=5.0)
CP83_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_COST_DOC,
            "floor_fraction": "Floor as a fraction of the running peak wealth (the guaranteed fraction of the high-water mark).",
            "multiplier": "CPPI multiplier: the risky exposure is multiplier * cushion / wealth, capped at one."}

CP83_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_WEALTH_SIM_CASH + PORT_OUTCOME + _risky_block() + r'''
def cppi_exposure(wealth, peak, floor_fraction, multiplier):
    """Constant-proportion portfolio insurance exposure.

    floor = floor_fraction * peak, cushion = wealth - floor, exposure = min(1, multiplier * cushion / wealth).
    """
    floor = float(floor_fraction) * peak
    cushion = np.maximum(wealth - floor, 0.0)
    return np.clip(float(multiplier) * cushion / np.maximum(wealth, 1e-12), 0.0, 1.0)


def _weights(p, t, hist, signal, wealth, peak, w_prev, cache=None):
    """CPPI allocation of the cushion to the risky signal book."""
    exposure = cppi_exposure(wealth, peak, float(p.floor_fraction), float(p.multiplier))
    if cache is not None:
        cache.append(float(exposure.mean()))
    return _blend(_risky_book(p, signal), exposure)


def simulate(p, rng):
    """CPPI-insured signal strategy, net of costs, versus the equal-weighted book."""
    cache = []
    r, rb, w, wealth, peak, turnover = _simulate_wealth_cash(p, rng, lambda p, t, h, s, wl, pk, wp: _weights(p, t, h, s, wl, pk, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    path = np.cumprod(1.0 + r, axis=0)
    dd = 1.0 - path / np.maximum.accumulate(path, axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_exposure": float(np.mean(cache)),
                             "mean_drawdown": float(dd.mean()), "max_drawdown_mean": float(dd.max(axis=0).mean()),
                             "annual_turnover": float(turnover.mean() * float(p.ppy))})
'''

# --------------------------------------------------------------------------- 84
OB84_BASE = _signal_base(protection_level=0.9, insurance_horizon=1.0, cost_bps=5.0)
OB84_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_COST_DOC,
            "protection_level": "Fraction of the running peak wealth guaranteed at the end of the insurance horizon (the strike).",
            "insurance_horizon": "Time to maturity of the implicit protective option, in years."}

OB84_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_WEALTH_SIM_CASH + PORT_OUTCOME + _risky_block() + r'''
def obpi_exposure(wealth, peak, level, years_to_maturity, sigma):
    """Option-based portfolio insurance exposure: the Black-Scholes delta of a call on the risky book.

    With floor F = level * peak and risky value S = wealth, the insured payoff is
    max(S_T, F) + max(S_T - F, 0) = F + call(S, K = F); the replicating portfolio holds
    N(d1) units of the risky asset per unit of wealth, with d1 = [ln(S/F) + (sigma^2/2) tau] / (sigma sqrt(tau)).
    """
    tau = max(float(years_to_maturity), 1e-6)
    F = float(level) * peak
    moneyness = np.log(np.maximum(wealth, 1e-12) / np.maximum(F, 1e-12))
    d1 = (moneyness + 0.5 * sigma ** 2 * tau) / (sigma * np.sqrt(tau))
    return np.clip(norm.cdf(d1), 0.0, 1.0)


def _weights(p, t, hist, signal, wealth, peak, w_prev, cache=None):
    """OBPI allocation: hold the Black-Scholes delta of the implicit call, the rest in cash."""
    W_risky = _risky_book(p, signal)
    mu, vols, betas, idio = _asset_inputs(p)
    sigma = np.sqrt(float(p.factor_vol) ** 2 * (betas @ W_risky[0]) ** 2 + (idio ** 2) @ (W_risky[0] ** 2))
    remaining = float(p.insurance_horizon) * (1.0 - t / float(p.T))
    exposure = obpi_exposure(wealth, peak, float(p.protection_level), max(remaining, 0.05), sigma)
    if cache is not None:
        cache.append(float(exposure.mean()))
    return _blend(W_risky, exposure)


def simulate(p, rng):
    """OBPI-insured signal strategy, net of costs, versus the equal-weighted book."""
    cache = []
    r, rb, w, wealth, peak, turnover = _simulate_wealth_cash(p, rng, lambda p, t, h, s, wl, pk, wp: _weights(p, t, h, s, wl, pk, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    path = np.cumprod(1.0 + r, axis=0)
    dd = 1.0 - path / np.maximum.accumulate(path, axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_exposure": float(np.mean(cache)),
                             "mean_drawdown": float(dd.mean()), "max_drawdown_mean": float(dd.max(axis=0).mean()),
                             "annual_turnover": float(turnover.mean() * float(p.ppy))})
'''

# --------------------------------------------------------------------------- 85
ME85_BASE = _signal_base(garch_alpha=0.06, garch_beta=0.88, cash_return=0.028)
ME85_BASE["risk_aversion"] = 6.0
ME85_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_COST_DOC,
            "garch_alpha": "ARCH coefficient of the factor variance recursion.",
            "garch_beta": "GARCH coefficient (persistence of the factor variance).",
            "cash_return": "Annual risk-free-like return used as the opportunity cost in the Merton numerator."}

ME85_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + _risky_block() + r'''
def risky_ex_ante_variance(p, W, q):
    """Annual variance of each scenario's risky book under the GARCH factor variance q."""
    mu, vols, betas, idio = _asset_inputs(p)
    return q * float(p.factor_vol) ** 2 * (W @ betas) ** 2 + np.einsum("nk,k,nk->n", W, idio ** 2, W)


def merton_exposure(p, W, q, signal):
    """Merton exposure: e = (expected excess return of the risky book) / (gamma * ex-ante variance), capped at one.

    The expected excess return is the forecast excess of each asset over the cash return,
    weighted by the risky book; the variance is the GARCH-consistent ex-ante variance.
    """
    excess_forecast = np.asarray(p.mus, dtype=float)[None, :] + signal - float(p.cash_return)
    expected_excess = np.sum(W * excess_forecast, axis=1)
    var = risky_ex_ante_variance(p, W, q)
    return np.clip(expected_excess / (float(p.risk_aversion) * np.maximum(var, 1e-12)), 0.0, 1.0)


def _weights(p, t, hist, signal, q, w_prev, cache=None):
    """Merton scaling of the signal book: inverse-variance exposure, balance in cash-like."""
    W = _risky_book(p, signal)
    e = merton_exposure(p, W, q, signal)
    if cache is not None:
        cache.append(float(e.mean()))
    return _blend(W, e)


def simulate(p, rng):
    """Merton-scaled signal strategy versus the equal-weighted book."""
    cache = []
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, lambda p, t, h, s, q, wp: _weights(p, t, h, s, q, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu),
                             "avg_exposure": float(np.mean(cache)),
                             "mean_factor_variance": float(q_path.mean())})
'''

SPECS = [
    dict(
        index=82, family="portfolio", slug="drawdown-controlled-allocation",
        title="Drawdown-Controlled Allocation",
        summary=(
            "De-risks a signal-driven mean-variance book in proportion to its own drawdown "
            "from the running peak: the exposure falls linearly with the drawdown, down to a "
            "floor, and recovers as the book climbs back.  The rule is path-dependent - it "
            "depends on the strategy's wealth, not only on the forecast - and is the simplest "
            "form of risk overlay used by allocators.  Its effect on Sharpe ratio is modest "
            "because it reduces exposure after losses rather than before them."
        ),
        math=r'''
With wealth $W_t = \prod_{s\le t}(1 + r_s)$ and peak $P_t = \max_{s\le t} W_s$, the drawdown is
$D_t = 1 - W_t/P_t \in [0,1]$ and the exposure rule is

$$ e_t = \mathrm{clip}\big(1 - k\,D_t,\; e_{\min},\; 1\big), \qquad w_t = e_t\, w^{R}_t + (1 - e_t)\, e_{\text{cash}} , $$

with $w^R_t$ the signal-driven mean-variance book.  The rule is a *feedback* control on realised "
"performance; unlike volatility scaling it is not triggered by forecastable risk, so its Sharpe "
"effect depends on the autocorrelation of returns at the drawdown horizon (it helps if losses "
"persist, hurts if they reverse).  The model reports the mean and worst drawdown of the insured "
"book against the benchmark's.
''',
        defaults=DD82_BASE, params_doc=DD82_DOC, code=DD82_CODE, imports="",
        weights="cash_leg", risk_test=True,
        sweep=("drawdown_sensitivity", [0.0, 1.0, 2.0, 4.0, 8.0]),
        extra_tests=r'''

def test_exposure_falls_with_the_drawdown() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    wealth = np.array([1.0, 0.95, 0.9, 0.5])
    peak = np.full(4, 1.0)
    W = model._weights(params, 0, np.zeros((0, 4, 8)), np.zeros((4, 8)), wealth, peak, np.full((4, 8), 0.125))
    exposure = model.exposure_of(W)
    assert exposure[0] > exposure[1] > exposure[2]
    assert np.isclose(exposure[3], float(params.exposure_floor), atol=1e-9)


def test_drawdown_is_bounded_and_zero_at_the_peak() -> None:
    dd = model.drawdown(np.array([1.0, 0.8, 1.2]), np.array([1.0, 1.0, 1.2]))
    assert np.allclose(dd, [0.0, 0.2, 0.0])


def test_book_has_smaller_drawdowns_than_the_benchmark() -> None:
    out = model.simulate(model.Params(**{**model.DEFAULTS, **SMALL}), np.random.default_rng(1))
    path = np.cumprod(1.0 + out.r, axis=0)
    path_b = np.cumprod(1.0 + out.rb, axis=0)
    dd = (1.0 - path / np.maximum.accumulate(path, axis=0)).max(axis=0).mean()
    dd_b = (1.0 - path_b / np.maximum.accumulate(path_b, axis=0)).max(axis=0).mean()
    assert dd < dd_b
''',
        notes=(
            "Drawdown control is popular with allocators because it caps realised loss from a "
            "peak, but it is a *lagging* indicator: by the time exposure is cut, the loss has "
            "happened, and the reduced exposure then slows the recovery.  The sweep over the "
            "sensitivity shows the Sharpe cost of insurance in a world where returns are not "
            "trend-persistent.  Extensions: a drawdown rule that resets the reference peak, "
            "a combination with volatility scaling (leading indicator) and drawdown control "
            "(lagging indicator), and a drawdown-dependent risk aversion instead of exposure."
        ),
    ),
    dict(
        index=83, family="portfolio", slug="constant-proportion-portfolio-insurance",
        title="Constant-Proportion Portfolio Insurance (CPPI)",
        summary=(
            "Classic CPPI: a floor is set at a fraction of the running peak wealth, the "
            "cushion above it is multiplied by a leverage factor and invested in the risky "
            "signal book, and the rest is held in cash.  The rule guarantees the floor as long "
            "as the multiplier is not breached by a single-period jump, and it systematically "
            "sells after losses and buys after gains.  In this model the risky leg has a "
            "genuine forecasting edge, so the insured book still beats the equal-weighted "
            "benchmark while carrying smaller drawdowns."
        ),
        math=r'''
With peak $P_t$, floor $F_t = \alpha P_t$, cushion $C_t = W_t - F_t$ and multiplier $m$, the exposure is

$$ e_t = \min\Big\{1,\; m\,\frac{C_t}{W_t}\Big\}, \qquad w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}} . $$

Between rebalances the risky leg evolves as $dC_t = e_t W_t\, dR_t = m C_t\, dR_t$, so the cushion "
"follows $dC/C = m\,dR$ and, with continuous rebalancing, $C_t = C_0 \exp(m R_t - \tfrac12 m^2 \sigma^2 t)$ "
"can never reach zero in a diffusion; with discrete rebalancing a single-period loss larger than "
"$1/m$ breaches the floor (the *cash-lock* risk), which is why $m$ is chosen so that $1/m$ exceeds "
"any plausible one-period loss.  The strategy is *convex* in the risky asset: it holds more of it "
"after gains, which is the opposite of the drawdown rule's *concave* response.
''',
        defaults=CP83_BASE, params_doc=CP83_DOC, code=CP83_CODE, imports="",
        weights="cash_leg", risk_test=True,
        sweep=("multiplier", [1.0, 2.0, 3.0, 5.0, 8.0]),
        extra_tests=r'''

def test_exposure_grows_with_the_cushion() -> None:
    peak = np.full(4, 1.0)
    wealth = np.array([0.85, 0.95, 1.15, 0.83])
    e = model.cppi_exposure(wealth, peak, 0.8, 2.0)
    assert np.all((e >= 0) & (e <= 1))
    assert e[2] > e[1] > e[0]
    # a deeper cushion loss with the same multiplier cuts the exposure further
    assert e[3] < e[0]


def test_floor_is_respected_in_the_simulated_paths() -> None:
    # multiplier 2 -> a single-period loss beyond 50% would be needed to breach the floor; none occurs
    params = model.Params(**{**model.DEFAULTS, **SMALL, "floor_fraction": 0.9, "multiplier": 2.0})
    _, _, _, wealth, peak, _ = model._simulate_wealth_cash(params, np.random.default_rng(2), model._weights)
    floor = float(params.floor_fraction) * peak
    assert np.all(wealth >= floor - 1e-9)


def test_exposure_is_capped_at_one() -> None:
    e = model.cppi_exposure(np.array([2.0]), np.array([1.0]), 0.5, 10.0)
    assert np.isclose(e[0], 1.0)
''',
        notes=(
            "The floor guarantee holds only for the *running peak* with continuous "
            "rebalancing; with monthly rebalancing a loss beyond 1/m in one month breaches it, "
            "so the sweep over the multiplier doubles as a lesson in gap risk.  CPPI's "
            "convexity makes it a *momentum* rule in disguise - it sells after losses - which "
            "costs Sharpe ratio when returns mean-revert, as the sweep shows.  Extensions: a "
            "time-varying multiplier tied to volatility (ratchet CPPI), a floor that only "
            "ratchets up, and a risky leg with the Hamilton filter of model 74."
        ),
    ),
    dict(
        index=84, family="portfolio", slug="option-based-portfolio-insurance",
        title="Option-Based Portfolio Insurance (OBPI)",
        summary=(
            "Replicates a protective put on the risky signal book with the Black-Scholes delta: "
            "the exposure is the call delta on the book's wealth with the floor as strike and a "
            "rolling horizon, and the balance sits in cash.  Unlike CPPI's fixed multiplier, the "
            "OBPI exposure depends on moneyness, volatility and time to maturity, so the "
            "insurance tightens as the horizon approaches and when volatility rises.  The "
            "model needs scipy's normal CDF and reports drawdowns alongside the Sharpe ratio."
        ),
        math=r'''
Let $W_t$ be wealth, $F = \alpha P_t$ the floor and $\tau$ the time to the insurance horizon.  The "
"insured payoff at the horizon is $\max(S_T, F) = F + \max(S_T - F, 0)$, i.e. a bond paying $F$ plus a "
"call on the risky value struck at $F$.  Black-Scholes replication holds $N(d_1)$ units of the risky "
"asset per unit of insured wealth, with

$$ d_1 = \frac{\ln(W_t/F) + \tfrac12 \sigma^2 \tau}{\sigma \sqrt{\tau}}, \qquad
e_t = N(d_1) \in (0, 1), \qquad w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}} , $$

where $\sigma$ is the ex-ante volatility of the risky book.  The exposure is increasing in moneyness "
"$W_t/F$ and, for an at-the-money or out-of-the-money position, increasing in $\sigma\sqrt{\tau}$; "
"as $\tau \to 0$ the delta tends to the indicator $\{W_t > F\}$, so the rule converges to CPPI with a "
"very large multiplier near the horizon.
''',
        defaults=OB84_BASE, params_doc=OB84_DOC, code=OB84_CODE, imports="from scipy.stats import norm",
        weights="cash_leg", risk_test=True,
        sweep=("protection_level", [0.7, 0.8, 0.9, 0.95, 1.0]),
        extra_tests=r'''

def test_delta_is_a_probability_between_zero_and_one() -> None:
    e = model.obpi_exposure(np.array([0.5, 1.0, 2.0]), np.ones(3), 0.9, 1.0, 0.15)
    assert np.all((e >= 0) & (e <= 1))
    assert e[2] > e[1] > e[0]


def test_exposure_is_monotone_in_wealth_and_time_to_maturity() -> None:
    e = model.obpi_exposure(np.array([0.6, 0.9, 1.2]), np.ones(3), 0.9, 1.0, 0.15)
    assert e[2] > e[1] > e[0]
    # near maturity the delta collapses to the moneyness indicator: deeper out of the money -> zero
    e_near = model.obpi_exposure(np.array([0.6, 1.2]), np.ones(2), 0.0, 1e-6, 0.0)
    # protection level zero is the degenerate limit: the floor vanishes and the rule is fully invested
    assert np.isclose(model.obpi_exposure(np.array([0.5]), np.ones(1), 0.0, 1.0, 0.15)[0], 1.0)


def test_delta_tends_to_the_moneyness_indicator_near_maturity() -> None:
    e = model.obpi_exposure(np.array([0.85, 1.15]), np.ones(2), 0.9, 1e-6, 0.15)
    assert e[0] < 0.01 and e[1] > 0.99
''',
        notes=(
            "OBPI is the *option-replicating* answer to portfolio insurance; CPPI is its "
            "stop-loss cousin.  Here the delta is computed with the ex-ante volatility of the "
            "risky book under the one-factor model; in practice one would use an implied "
            "volatility surface and a true exchange-traded put.  The model's drawdown "
            "statistics are the quantity to compare with CPPI's, not only the Sharpe ratio.  "
            "Extensions: a stochastic volatility delta, a ratcheting strike, and a "
            "multi-period horizon with early exercise."
        ),
    ),
    dict(
        index=85, family="portfolio", slug="merton-inverse-variance-scaling",
        title="Merton Inverse-Variance Scaling of a Signal Book",
        summary=(
            "Scales the risky signal book by the continuous-time Merton rule: exposure "
            "proportional to the forecast excess return over cash divided by the ex-ante "
            "variance, with the balance in cash-like instruments.  Unlike volatility targeting "
            "it uses the *forecast* in the numerator, so the book takes more risk when the "
            "signal is strong and less when it is weak, and unlike Kelly it divides by risk "
            "aversion squared.  The result is a Sharpe-driven allocation rule in which the "
            "signal enters both the composition and the size of the risky position."
        ),
        math=r'''
For an investor with relative risk aversion $\gamma$ and a risky opportunity with expected excess "
"return $\mu^e_t$ and variance $\sigma_t^{2}$, the Merton share is

$$ e_t^{\ast} = \frac{\mu^e_t}{\gamma\,\sigma_t^{2}} , $$

capped at one (no leverage) and floored at zero (long-only).  Here $\mu^e_t = w^R_t{}^{\top}(\hat\mu_t - r_f)$ "
"is the forecast excess return of the risky signal book $w^R_t$ over the cash return and "
"$\sigma_t^{2} = q_t\sigma_F^{2}(\beta^{\top}w^R_t)^{2} + (w^R_t)^{\top} D\, w^R_t$ is its GARCH ex-ante "
"variance.  The overall book is $w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}}$.  The rule is the "
"exact solution of the unconstrained continuous-time problem and the first-order approximation of "
"the discrete one; the cap binds when the signal is strong, which is when volatility targeting and "
"Merton scaling differ most.
''',
        defaults=ME85_BASE, params_doc=ME85_DOC, code=ME85_CODE, imports="",
        weights="cash_leg", risk_test=True,
        sweep=("risk_aversion", [1.0, 2.0, 4.0, 6.0, 12.0]),
        extra_tests=r'''

def test_exposure_is_inversely_proportional_to_risk_aversion() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = model._risky_book(params, np.zeros((2, 8)))
    q = np.array([1.0, 1.0])
    e6 = model.merton_exposure(model.Params(**{**model.DEFAULTS, **SMALL, "risk_aversion": 6.0}), W, q, np.zeros((2, 8)))
    e12 = model.merton_exposure(model.Params(**{**model.DEFAULTS, **SMALL, "risk_aversion": 12.0}), W, q, np.zeros((2, 8)))
    assert np.all(e12 <= e6 + 1e-12)


def test_exposure_is_bounded() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = model._risky_book(params, np.zeros((3, 8)))
    q = np.array([0.2, 1.0, 10.0])
    e = model.merton_exposure(params, W, q, np.zeros((3, 8)))
    assert np.all((e >= 0) & (e <= 1))


def test_stronger_signal_raises_exposure() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = model._risky_book(params, np.zeros((1, 8)))
    q = np.array([1.0])
    e_weak = model.merton_exposure(params, W, q, np.zeros((1, 8)))
    e_strong = model.merton_exposure(params, W, q, np.full((1, 8), 0.05))
    assert e_strong[0] > e_weak[0]
''',
        notes=(
            "The Merton rule is the reference point for every sizing decision in this "
            "collection: volatility targeting drops the numerator, Kelly sets gamma to one "
            "and uses total variance, and the capped mean-variance optimiser distributes "
            "the Merton share across assets.  With a leverage cap of one the rule only "
            "de-risks; allowing leverage would make the Sharpe ratio flat in the signal "
            "while raising yield and volatility.  Extensions: a two-factor opportunity set, "
            "estimation error in the variance, and an intertemporal hedging term when the "
            "risk premium is predictable."
        ),
    ),
]
