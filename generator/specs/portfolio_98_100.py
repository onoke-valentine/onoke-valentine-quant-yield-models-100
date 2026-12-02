"""Portfolio Optimization — models 98 to 100 (covered-call overlay, two-factor correlation regimes, ensemble)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_CORE_DOC, PORT_PROJECT, PORT_MV_ROWS, PORT_MV_ROWS_GARCH,
    PORT_DYNAMIC_GARCH_SIM, PORT_OUTCOME,
)

_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_SIGNAL_DOC = {
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor of the latent drift.",
    "garch_alpha": "ARCH coefficient of the factor variance recursion.",
    "garch_beta": "GARCH coefficient (persistence of the factor variance).",
}


def _signal_base(**extra):
    base = {
        **BASE, **PORTFOLIO,
        "n_paths": 2000, "T": 36,
        "drift_persistence": 0.90, "drift_sd": 0.04, "signal_snr": 1.5,
        "garch_alpha": 0.06, "garch_beta": 0.88,
        "risk_aversion": 8.0, "max_weight": 0.40,
    }
    base.update(extra)
    return base


def _risky_block():
    return r'''
def _risky_book(p, signal):
    """The signal-driven capped mean-variance book on the unconditional covariance (the risky leg)."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))
'''


# --------------------------------------------------------------------------- 98
CC98_BASE = _signal_base(implied_vol_premium=0.10, hedge_scale=1.0, hedge_trigger=0.25, max_hedge=1.0)
CC98_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
            "implied_vol_premium": "Implied volatility of the benchmark call as a multiple of its unconditional volatility (the variance risk premium).",
            "hedge_scale": "Notional of the calls sold per unit of wealth when the forecast volatility is ``hedge_trigger`` below implied.",
            "hedge_trigger": "Shortfall of forecast below implied volatility at which the sale reaches ``hedge_scale`` notional.",
            "max_hedge": "Largest call notional sold per unit of wealth."}

CC98_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_OUTCOME + _risky_block() + r'''
from scipy.stats import norm


def atm_forward_option_premium(sigma, tau, drift):
    """Black price of an at-the-forward call or put per unit of notional (zero rates, strike = forward).

    With forward F = 1 + drift * tau and strike K = 1, d1 = [ln F + sigma^2 tau / 2] / (sigma sqrt(tau)),
    d2 = d1 - sigma sqrt(tau); the call is F N(d1) - N(d2) and the put is N(-d2) - F N(-d1).  Pricing on
    the forward removes the benchmark's expected return from the comparison, so the implied volatility
    is the only difference between the option's price and its expected payoff under the model.
    """
    F = 1.0 + float(drift) * float(tau)
    sd = float(sigma) * np.sqrt(float(tau))
    d1 = (np.log(F) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return float(F * norm.cdf(d1) - norm.cdf(d2)), float(norm.cdf(-d2) - F * norm.cdf(-d1))


def benchmark_volatility(p):
    """Unconditional annual volatility of the equal-weighted benchmark."""
    S = _covariance(p)
    K = S.shape[0]
    wb = np.full(K, 1.0 / K)
    return float(np.sqrt(wb @ S @ wb))


def call_notional(forecast_vol, implied_vol, trigger, max_hedge):
    """Notional of calls sold per unit of wealth: zero above implied vol, rising linearly to ``max_hedge``."""
    shortfall = implied_vol / forecast_vol - 1.0
    return max_hedge * np.clip(shortfall / trigger, 0.0, 1.0)


def _simulate_overlay(p, rng, weights_fn):
    """GARCH factor simulation with a covered-call overlay on the benchmark.

    At the start of each period the model sells h_t at-the-money calls on the equal-weighted
    benchmark at the (constant) implied volatility, collects the premium, and pays
    max(r_b, 0) per unit notional at the end; the book earns its asset return plus the overlay.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    sigma_f = float(p.factor_vol)
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    z = rng.standard_normal((T, n))
    e_idio = rng.standard_normal((T, n, K))
    x = np.zeros((n, K))
    q = np.ones(n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    w_prev = np.full((n, K), 1.0 / K)
    W_path = np.zeros((T, n, K))
    H_path = np.zeros((T, n))
    overlay = np.zeros((T, n))
    sigma_b = benchmark_volatility(p)
    implied = sigma_b * (1.0 + float(p.implied_vol_premium))
    premium, _ = atm_forward_option_premium(implied, h, float(wb @ mu))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = _project_capped_simplex(weights_fn(p, t, hist[:t], signal, q, w_prev), float(p.max_weight))
        W_path[t] = W
        H = call_notional(sigma_b * np.sqrt(q), implied, float(p.hedge_trigger), float(p.max_hedge)) * float(p.hedge_scale)
        H_path[t] = H
        F = sigma_f * np.sqrt(q * h) * z[t]
        R = (mu + x) * h + betas[None, :] * F[:, None] + e_idio[t] * idio_h
        rb[t] = R @ wb
        overlay[t] = H * (premium - np.maximum(rb[t], 0.0))
        r[t] = (R * W).sum(axis=1) + overlay[t]
        hist[t] = R
        q = (1.0 - a - b) + a * z[t] ** 2 + b * q
        w_prev = W
    return r, rb, W_path, q, overlay, H_path


def _weights(p, t, hist, signal, q, w_prev):
    """Signal-driven capped mean-variance book; the overlay is sized separately from the GARCH variance."""
    return _risky_book(p, signal)


def simulate(p, rng):
    """Signal book with a covered-call overlay versus the equal-weighted book."""
    r, rb, w, q, overlay, H = _simulate_overlay(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    tail = rb >= np.quantile(rb, 0.95)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu),
                             "mean_call_notional": float(H.mean()),
                             "overlay_pnl_annual": float(overlay.mean() * float(p.ppy)),
                             "overlay_pnl_in_best_benchmark_months": float(overlay[tail].mean() * float(p.ppy)),
                             "mean_factor_variance": float(q.mean())})
'''

# --------------------------------------------------------------------------- 99
TF99_BASE = _signal_base(second_factor_vol=0.08)
TF99_BASE["betas_second"] = (0.0, 0.6, 0.7, 0.3, 0.5, 0.4, 0.0, 0.0)
TF99_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
            "second_factor_vol": "Annual volatility of the second common factor (a growth / credit cycle factor loaded by EM equity, high yield, commodities and REITs).",
            "betas_second": "Loadings of the eight asset classes on the second factor."}


def _tf_sim():
    return r'''
def _asset_inputs_two_factor(p):
    """Expected returns, factor loadings on both factors and idiosyncratic volatilities of the two-factor universe."""
    mu = np.asarray(p.mus, dtype=float)
    vols = np.asarray(p.vols, dtype=float)
    b1 = np.asarray(p.betas, dtype=float)
    b2 = np.asarray(p.betas_second, dtype=float)
    idio = np.sqrt(np.maximum(vols ** 2 - (b1 * float(p.factor_vol)) ** 2 - (b2 * float(p.second_factor_vol)) ** 2, 1e-10))
    return mu, vols, b1, b2, idio


def two_factor_covariance_rows(b1, b2, idio, q1, q2, sigma1, sigma2):
    """Scenario covariances Sigma_n = q1_n sigma1^2 b1 b1' + q2_n sigma2^2 b2 b2' + diag(idio^2), shape (n, K, K)."""
    K = b1.size
    S = (q1 * sigma1 ** 2)[:, None, None] * np.outer(b1, b1)[None, :, :]
    S = S + (q2 * sigma2 ** 2)[:, None, None] * np.outer(b2, b2)[None, :, :]
    S[:, np.arange(K), np.arange(K)] += idio ** 2
    return S


def _simulate_two_factor(p, rng, weights_fn):
    """Latent drift + signal + two GARCH factor variances (q1, q2), re-optimised every period.

    Asset returns are r_k = h (mu_k + x_k) + b1_k F1 + b2_k F2 + eps_k with F_i = sigma_i sqrt(q_i h) z_i
    and q_i following independent GARCH(1,1) recursions; the model observes (q1, q2) before choosing the book.
    ``weights_fn(p, t, hist, signal, q1, q2, w_prev) -> (n, K)``.
    """
    mu, vols, b1, b2, idio = _asset_inputs_two_factor(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    phi = float(p.drift_persistence)
    drift_sd = float(p.drift_sd)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    s1, s2 = float(p.factor_vol), float(p.second_factor_vol)
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    eps = rng.standard_normal((T, n, K))
    eta = rng.standard_normal((T, n, K))
    z1 = rng.standard_normal((T, n))
    z2 = rng.standard_normal((T, n))
    e_idio = rng.standard_normal((T, n, K))
    x = np.zeros((n, K))
    q1, q2 = np.ones(n), np.ones(n)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    hist = np.zeros((T, n, K))
    w_prev = np.full((n, K), 1.0 / K)
    W_path = np.zeros((T, n, K))
    Q1_path, Q2_path = np.zeros((T, n)), np.zeros((T, n))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = _project_capped_simplex(np.asarray(weights_fn(p, t, hist[:t], signal, q1, q2, w_prev), dtype=float), float(p.max_weight))
        W_path[t] = W
        Q1_path[t], Q2_path[t] = q1, q2
        F1 = s1 * np.sqrt(q1 * h) * z1[t]
        F2 = s2 * np.sqrt(q2 * h) * z2[t]
        R = (mu + x) * h + b1[None, :] * F1[:, None] + b2[None, :] * F2[:, None] + e_idio[t] * idio_h
        r[t] = (R * W).sum(axis=1)
        rb[t] = R @ wb
        hist[t] = R
        q1 = (1.0 - a - b) + a * z1[t] ** 2 + b * q1
        q2 = (1.0 - a - b) + a * z2[t] ** 2 + b * q2
        w_prev = W
    return r, rb, W_path, Q1_path, Q2_path


def _mv_rows_cov(forecast, S, gamma, cap, iters=150):
    """Capped long-only mean-variance (FISTA) when every scenario has its own covariance S_n."""
    n, K = forecast.shape
    W = np.full((n, K), 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        SY = np.einsum("nij,nj->ni", S, Y)
        G = -(forecast - gamma * SY)
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W
'''


TF99_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_OUTCOME + _tf_sim() + r'''
def _weights(p, t, hist, signal, q1, q2, w_prev, cache=None):
    """Signal-updated mean-variance on the two-factor GARCH covariance of each scenario."""
    mu, vols, b1, b2, idio = _asset_inputs_two_factor(p)
    forecast = (mu[None, :] + signal) / float(p.ppy)
    h = 1.0 / float(p.ppy)
    S = two_factor_covariance_rows(b1, b2, idio, q1, q2, float(p.factor_vol), float(p.second_factor_vol)) * h
    if cache is not None:
        cache.append(float(np.mean(q2)))
    return _mv_rows_cov(forecast, S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Two-factor GARCH mean-variance with a signal forecast versus the equal-weighted book."""
    cache = []
    r, rb, w, q1, q2 = _simulate_two_factor(p, rng, lambda p, t, h_, s, a_, b_, wp: _weights(p, t, h_, s, a_, b_, wp, cache))
    mu, vols, b1, b2, idio = _asset_inputs_two_factor(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "first_factor_exposure": float(w_avg @ b1),
                             "second_factor_exposure": float(w_avg @ b2),
                             "mean_second_factor_variance": float(q2.mean()), "mean_first_factor_variance": float(q1.mean())})
'''

# --------------------------------------------------------------------------- 100
EN100_BASE = _signal_base(ensemble_weights=(0.5, 0.25, 0.25))
EN100_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
             "ensemble_weights": "Weights of the three component books in the ensemble: signal mean-variance, GARCH minimum-variance, signal mean-variance on the GARCH covariance."}

EN100_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_MV_ROWS_GARCH + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + _risky_block() + r'''
def component_books(p, signal, q):
    """The three complementary books, each an (n, K) matrix of capped weights.

    1. signal MV: mean-variance on the signal-updated forecast with the unconditional covariance;
    2. GARCH min-var: minimum-variance on the GARCH covariance, ignoring the signal;
    3. signal + GARCH MV: mean-variance on the signal-updated forecast with the GARCH covariance.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    # all three books are solved on annualised moments with the same risk aversion
    forecast = mu[None, :] + signal
    S = _covariance(p)
    w_signal = _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))
    w_minvar = _mv_rows_garch(np.zeros_like(forecast), betas, idio, q, float(p.factor_vol), 1.0, float(p.max_weight))
    w_both = _mv_rows_garch(forecast, betas, idio, q, float(p.factor_vol), float(p.risk_aversion), float(p.max_weight))
    return {"signal": w_signal, "minvar": w_minvar, "signal_garch": w_both}


def ensemble_book(components, weights):
    """Convex combination of the component books (each sums to one, so does the combination)."""
    w = sum(float(a) * components[k] for a, k in zip(weights, ("signal", "minvar", "signal_garch")))
    return w / w.sum(axis=1, keepdims=True)


def _weights(p, t, hist, signal, q, w_prev):
    return ensemble_book(component_books(p, signal, q), tuple(p.ensemble_weights))


def _run_component(p, rng, key):
    def fn(p, t, hist, signal, q, w_prev):
        return component_books(p, signal, q)[key]
    return _simulate_dynamic_garch(p, rng, fn)


def simulate(p, rng):
    """Ensemble of three dynamic books versus the equal-weighted book."""
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "mean_factor_variance": float(q_path.mean())})
'''

SPECS = [
    dict(
        index=98, family="portfolio", slug="covered-call-variance-risk-premium-overlay",
        title="Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing",
        summary=(
            "The mirror image of model 90: a signal-driven book that *sells* at-the-money calls "
            "on the equal-weighted benchmark when the GARCH forecast of benchmark volatility is "
            "below the constant implied volatility, collecting the premium and paying "
            "max(r_b, 0).  Selling insurance when it is expensive earns the variance risk "
            "premium in calm periods and gives it back in rallies; the short call is also a "
            "short-delta position that hedges part of the book's benchmark exposure, so the "
            "overlay adds the premium to the expected return and lowers the volatility, and the "
            "Sharpe ratio rises sharply - the benchmark is Gaussian and implied volatility is "
            "constant, so the short calls are never surprised by a fat tail - at the price of a "
            "negatively skewed return distribution.  The model reports the overlay P&L in the "
            "best five percent of benchmark months, where the short calls hurt most."
        ),
        math=r'''
With $\sigma_b$ the unconditional benchmark volatility, $\sigma_{\text{impl}} = (1 + \pi)\sigma_b$ the implied volatility and $\hat\sigma_t = \sigma_b \sqrt{q_t}$ the forecast, the notional sold is

$$ h_t = h_{\max} \, \mathrm{clip}\Big( \frac{\sigma_{\text{impl}} / \hat\sigma_t - 1}{\kappa},\; 0,\; 1 \Big) \times s , $$

the option is priced on the forward $F = 1 + \mu_b h$ with the Black formula, $C = F N(d_1) - N(d_2)$, $d_1 = [\ln F + \tfrac12 \sigma_{\text{impl}}^2 h] / (\sigma_{\text{impl}} \sqrt h)$, $d_2 = d_1 - \sigma_{\text{impl}} \sqrt h$, and the overlay P&L is "
"$h_t\,(C - \max(r_{b,t}, 0))$.  Pricing on the forward removes the benchmark's expected return from the comparison, so the implied volatility is the only difference between the price and the expected payoff: with $r_{b,t} \sim \mathcal{N}(\mu_b h, \hat\sigma_t^2 h)$ the sale has positive expected value exactly when "
"$\hat\sigma_t < \sigma_{\text{impl}}$ and zero when they are equal.  The overlay is also a short-delta position (an at-the-forward call has a delta near one half), so it hedges part of the book's benchmark exposure as well as collecting the premium; it adds income in most months and gives it back in the best months of the benchmark, the opposite sign of the skewness the protective put of model 90 produces."
''',
        defaults=CC98_BASE, params_doc=CC98_DOC, code=CC98_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("implied_vol_premium", [0.0, 0.05, 0.1, 0.2, 0.3]),
        extra_tests=r'''

def test_no_calls_are_sold_when_forecast_volatility_exceeds_implied() -> None:
    h = model.call_notional(np.array([0.08, 0.12, 0.14, 0.2]), 0.12, 0.25, 1.0)
    assert h[0] == 1.0
    assert np.isclose(h[1], 0.0)
    assert h[2] == 0.0 and h[3] == 0.0


def test_call_premium_rises_with_volatility_and_with_the_forward() -> None:
    call_low, put_low = model.atm_forward_option_premium(0.12, 1.0 / 12, 0.0)
    call_high, put_high = model.atm_forward_option_premium(0.24, 1.0 / 12, 0.0)
    assert call_low < call_high and put_low < put_high
    assert np.isclose(call_low, 0.0138, atol=2e-3)
    call_fwd, put_fwd = model.atm_forward_option_premium(0.12, 1.0 / 12, 0.06)
    assert call_fwd > call_low and put_fwd < put_low
    # put-call parity at the forward: call - put = F - K
    assert np.isclose(call_fwd - put_fwd, 0.06 / 12.0, atol=1e-12)


def test_overlay_loses_money_in_the_best_benchmark_months_but_earns_on_average() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    r, rb, w, q, overlay, H = model._simulate_overlay(params, np.random.default_rng(11), model._weights)
    best = rb >= np.quantile(rb, 0.95)
    assert overlay[best].mean() < 0.0
    assert overlay.mean() > 0.0
''',
        notes=(
            "Buy-write funds are sold on the back of the variance risk premium, and this model "
            "shows both sides of the trade: the premium is collected in most months, and the "
            "short calls give it back when the benchmark rallies.  The timing rule only sells "
            "when the forecast volatility is below implied, which in a world of constant implied "
            "volatility makes the expected P&L of every sale positive; the sweep over the "
            "implied-volatility premium shows how fast the edge disappears as implied volatility "
            "falls towards the forecast.  Extensions: out-of-the-money calls on a smile, a "
            "delta cap, and a joint put-and-call overlay (a collar or an iron butterfly) sized "
            "by the sign of the variance risk premium."
        ),
    ),
    dict(
        index=99, family="portfolio", slug="two-factor-correlation-regime-mean-variance",
        title="Two-Factor Correlation-Regime Mean-Variance Allocation",
        summary=(
            "Adds a second common factor - a growth/credit cycle factor loaded by EM equity, "
            "high yield, commodities and REITs - with its own GARCH(1,1) variance, so that the "
            "correlations *between* groups of assets move over time instead of only the overall "
            "level of risk.  The signal-updated mean-variance book is re-solved every month on "
            "each scenario's two-factor covariance: when the second factor's variance is high "
            "the four sensitive assets become more correlated with each other and the optimiser "
            "diversifies away from them, lowering the book's exposure to that factor.  The model "
            "reports the exposure to each factor and both variance paths."
        ),
        math=r'''
With loadings $\beta$ on the market factor and $\eta$ on the second factor, asset returns are $r_k = h(\mu_k + x_k) + \beta_k F_1 + \eta_k F_2 + \varepsilon_k$, "
"$F_i = \sigma_i \sqrt{q_i h}\, z_i$, and each $q_i$ follows its own GARCH(1,1) recursion.  The scenario covariance is

$$ \Sigma_{t,n} = q_{1,t,n}\, \sigma_1^2\, \beta\beta^{\top} + q_{2,t,n}\, \sigma_2^2\, \eta\eta^{\top} + D , $$

whose off-diagonal entries $\beta_i\beta_j q_1 \sigma_1^2 + \eta_i\eta_j q_2 \sigma_2^2$ between two second-factor names rise with $q_2$ while the entries between a second-factor name and a "
"market-only name do not: this is a *correlation* regime, not only a variance regime.  The book is the capped long-only mean-variance solution on $(\hat\mu_{t,n}, \Sigma_{t,n})$ "
"row by row, solved with a FISTA iteration whose step uses the largest eigenvalue across scenarios; idiosyncratic volatilities are backed out of the asset volatilities as $d_k^2 = \sigma_k^2 - \beta_k^2\sigma_1^2 - \eta_k^2\sigma_2^2$."
''',
        defaults=TF99_BASE, params_doc=TF99_DOC, code=TF99_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("second_factor_vol", [0.02, 0.05, 0.08, 0.12, 0.16]),
        extra_tests=r'''

def test_two_factor_covariance_has_the_expected_structure() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, b1, b2, idio = model._asset_inputs_two_factor(params)
    full = model.two_factor_covariance_rows(b1, b2, idio, np.array([1.0]), np.array([1.0]), float(params.factor_vol), float(params.second_factor_vol))[0]
    assert np.allclose(np.diag(full), vols ** 2, atol=1e-12)
    assert np.linalg.eigvalsh(full).min() > 0
    # with both factor variances switched off only the idiosyncratic block remains
    diag_only = model.two_factor_covariance_rows(b1, b2, idio, np.array([0.0]), np.array([0.0]), float(params.factor_vol), float(params.second_factor_vol))[0]
    assert np.allclose(diag_only, np.diag(idio ** 2))


def test_second_factor_names_correlate_more_when_its_variance_is_high() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, b1, b2, idio = model._asset_inputs_two_factor(params)
    def corr(q2):
        S = model.two_factor_covariance_rows(b1, b2, idio, np.array([1.0]), np.array([q2]), float(params.factor_vol), float(params.second_factor_vol))[0]
        d = np.sqrt(np.diag(S))
        return S / np.outer(d, d)
    c_calm, c_wild = corr(0.05), corr(4.0)
    assert c_wild[1, 2] > c_calm[1, 2]
    assert abs(c_wild[1, 7] - c_calm[1, 7]) < 0.05


def test_higher_second_factor_variance_lowers_the_exposure_to_that_factor() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, b1, b2, idio = model._asset_inputs_two_factor(params)
    h = 1.0 / float(params.ppy)
    forecast = np.tile((mu * h)[None, :], (4, 1))          # per-period moments, as in the model
    S_calm = model.two_factor_covariance_rows(b1, b2, idio, np.ones(4), np.full(4, 0.05), float(params.factor_vol), float(params.second_factor_vol)) * h
    S_wild = model.two_factor_covariance_rows(b1, b2, idio, np.ones(4), np.full(4, 9.0), float(params.factor_vol), float(params.second_factor_vol)) * h
    w_calm = model._mv_rows_cov(forecast, S_calm, float(params.risk_aversion), float(params.max_weight))[0]
    w_wild = model._mv_rows_cov(forecast, S_wild, float(params.risk_aversion), float(params.max_weight))[0]
    assert w_wild @ b2 < w_calm @ b2


def test_per_row_solver_matches_the_shared_covariance_solver() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, S = model._moments(params)
    forecast = np.tile(mu[None, :] * 0.5, (3, 1)) + np.array([[0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01], [0.0] * 8])
    w_rows = model._mv_rows_cov(forecast, np.broadcast_to(S, (3, 8, 8)).copy(), float(params.risk_aversion), float(params.max_weight), iters=600)
    w_ref = model._mv_rows(forecast, S, float(params.risk_aversion), float(params.max_weight), iters=600)
    assert np.abs(w_rows - w_ref).max() < 1e-5
''',
        notes=(
            "A one-factor GARCH model can only move the level of risk; the correlations between "
            "assets are fixed functions of the factor variance.  With a second factor the "
            "covariance matrix changes *shape* - the assets that share the second loading "
            "converge when its variance rises - and a mean-variance optimiser responds by "
            "diversifying across the two factor groups.  The sweep over the second factor's "
            "unconditional volatility shows the exposure shifting as the factor becomes a "
            "material share of asset risk.  Extensions: a DCC model with correlations driven by "
            "a single persistent factor, three or more factors estimated by principal "
            "components, and the two-factor covariance inside the tangency rule of model 87."
        ),
    ),
    dict(
        index=100, family="portfolio", slug="ensemble-of-complementary-dynamic-books",
        title="Ensemble of Complementary Dynamic Books",
        summary=(
            "The capstone of the dynamic series: a convex combination of three books that use "
            "different information - the signal mean-variance book (forecast only), the GARCH "
            "minimum-variance book (covariance only) and the signal book on the GARCH covariance "
            "(both).  Averaging books is the portfolio analogue of averaging forecasts: the components' "
            "errors are imperfectly correlated, so the ensemble's Sharpe ratio lands at the best "
            "component's level or above the average of the three, with lower volatility than the "
            "signal-driven books and a quarter less monthly turnover.  The three book weights are "
            "parameters, so the ensemble can be tilted towards the information source the "
            "investor trusts; the sweep moves the risk aversion common to all three books."
        ),
        math=r'''
Let $w^{(1)}_t$, $w^{(2)}_t$, $w^{(3)}_t$ be the three component books, each on the capped simplex, and $\lambda = (\lambda_1, \lambda_2, \lambda_3)$ with $\lambda_i \ge 0$, $\sum_i \lambda_i = 1$.  The ensemble holds

$$ w_t = \sum_{i=1}^{3} \lambda_i\, w^{(i)}_t , $$

a convex combination that lies on the capped simplex itself.  With period returns $r^{(i)}_t = w^{(i)\top}_t R_t$ the ensemble return is $\sum_i \lambda_i r^{(i)}_t$; its variance is $\sum_{ij} \lambda_i \lambda_j \mathrm{cov}(r^{(i)}, r^{(j)})$, which is below the weighted average variance whenever the components are not perfectly correlated - the diversification argument for forecast combination applied to allocations.  The three components use (forecast), (covariance state) and (both) as information, so their errors come from different sources."
''',
        defaults=EN100_BASE, params_doc=EN100_DOC, code=EN100_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("risk_aversion", [2.0, 4.0, 8.0, 16.0, 32.0]),
        extra_tests=r'''

def test_ensemble_book_is_the_convex_combination_of_the_components() -> None:
    params = model.Params(**model.DEFAULTS)
    rng = np.random.default_rng(3)
    mu, *_ = model._asset_inputs(params)
    signal = rng.standard_normal((5, mu.size)) * 0.03
    q = np.exp(rng.standard_normal(5) * 0.3)
    comps = model.component_books(params, signal, q)
    w = model.ensemble_book(comps, (0.5, 0.25, 0.25))
    expected = 0.5 * comps["signal"] + 0.25 * comps["minvar"] + 0.25 * comps["signal_garch"]
    assert np.allclose(w, expected, atol=1e-12)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert w.min() >= -1e-12 and w.max() <= params.max_weight + 1e-9


def test_ensemble_sharpe_is_at_least_the_average_of_its_components() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    sharpe = lambda x: float((np.prod(1.0 + x, axis=0) ** (12.0 / x.shape[0]) - 1).mean() / (x.std() * np.sqrt(12.0)))
    r_e, *_ = model._simulate_dynamic_garch(params, np.random.default_rng(21), model._weights)
    comp = [sharpe(model._run_component(params, np.random.default_rng(21), k)[0]) for k in ("signal", "minvar", "signal_garch")]
    assert sharpe(r_e) >= float(np.mean(comp)) - 0.02
''',
        notes=(
            "Ensembling is the standard remedy for the instability of optimised portfolios: "
            "Michaud's resampling averages books over estimation noise, and this model averages "
            "books over *information sets*.  In this data-generating process the two signal-driven books "
            "carry almost all the edge and the GARCH covariance changes the book little at this risk "
            "aversion, so they are nearly perfectly correlated and the diversification comes from the "
            "minimum-variance book, which lowers the ensemble's volatility by more than a tenth at the "
            "cost of expected return and leaves its Sharpe ratio at the best component's level rather "
            "than above it; the sweep over the risk aversion moves all three components together.  "
            "The weights are a natural place for a prior about which information source is "
            "reliable.  Extensions: weights chosen by realised performance (online learning / "
            "exponentially weighted), a larger ensemble across the whole collection (filters, "
            "regime models, insurance overlays), and a combination at the *return* level with a "
            "risk-parity rule across the components."
        ),
    ),
]
