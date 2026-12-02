"""Portfolio Optimization — models 89 to 92 (GARCH risk parity, put overlay, stop-loss, EWMA minimum variance)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_CORE_DOC, PORT_PROJECT, PORT_MV_ROWS,
    PORT_DYNAMIC_SIM, PORT_DYNAMIC_GARCH_SIM, PORT_WEALTH_SIM_CASH, PORT_OUTCOME,
)

_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_COST_DOC = {"cost_bps": "Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book)."}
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
        "cost_bps": 0.0,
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


def _blend(W_risky, exposure):
    """Scale the risky leg by the exposure; the balance 1 - exposure sits in zero-return cash."""
    return W_risky * exposure[:, None]
'''


# --------------------------------------------------------------------------- 89
RP89_BASE = _signal_base()
RP89_BASE.pop("risk_aversion", None)
RP89_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_COST_DOC}

RP89_CODE = PORT_CORE + PORT_PROJECT + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + r'''
def garch_covariance_rows(betas, idio, q, sigma_f):
    """Scenario covariances Sigma_n = q_n sigma_F^2 beta beta' + diag(idio^2), shape (n, K, K)."""
    K = betas.size
    S = (q * sigma_f ** 2)[:, None, None] * np.outer(betas, betas)[None, :, :]
    S[:, np.arange(K), np.arange(K)] += idio ** 2
    return S


def risk_parity_rows(S, max_sweeps=500, tol=1e-10):
    """Cyclical-coordinate risk parity for every row of a stack of covariance matrices.

    Asset k's risk contribution is RC_k = w_k (Sigma w)_k / (w'Sigma w); risk parity asks for
    RC_k = 1/K.  Holding the other weights fixed, the first-order condition for w_i is the
    quadratic Sigma_ii w_i^2 + w_i sum_{j != i} Sigma_ij w_j - (w'Sigma w)/K = 0 whose
    positive root is the update (Griveau-Billion, Richard and Roncalli, 2013).  Sweeps over the
    assets stop when no weight moves by more than ``tol``; the rows are normalised to sum to one.
    """
    n, K, _ = S.shape
    w = np.full((n, K), 1.0 / K)
    Sw = np.einsum("nij,nj->ni", S, w)
    for _ in range(max_sweeps):
        max_diff = 0.0
        target = np.einsum("ni,ni->n", w, Sw) / K
        for i in range(K):
            a = S[:, i, i]
            b = Sw[:, i] - a * w[:, i]
            w_new = (-b + np.sqrt(b * b + 4.0 * a * target)) / (2.0 * a)
            delta = w_new - w[:, i]
            max_diff = max(max_diff, float(np.abs(delta).max()))
            Sw += S[:, :, i] * delta[:, None]
            w[:, i] = w_new
        if max_diff < tol:
            break
    return w / w.sum(axis=1, keepdims=True)


def risk_contributions(w, S):
    """Risk contribution of each asset to the variance of the book w under covariance S."""
    Sw = S @ w
    return w * Sw / float(w @ Sw)


def _weights(p, t, hist, signal, q, w_prev):
    """Risk parity on the GARCH-updated covariance; the return signal is deliberately ignored."""
    mu, vols, betas, idio = _asset_inputs(p)
    S = garch_covariance_rows(betas, idio, q, float(p.factor_vol))
    return risk_parity_rows(S)


def simulate(p, rng):
    """Risk parity with a GARCH covariance versus the equal-weighted book on identical shocks."""
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, _weights)
    mu, vols, betas, idio = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    S0 = garch_covariance_rows(betas, idio, np.ones(1), float(p.factor_vol))[0]
    rc = risk_contributions(risk_parity_rows(S0[None])[0], S0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "factor_exposure": float(w_avg @ betas),
                             "mean_factor_variance": float(q_path.mean()),
                             "risk_contribution_spread": float(rc.max() - rc.min())})
'''

# --------------------------------------------------------------------------- 90
PU90_BASE = _signal_base(implied_vol_premium=0.05, hedge_scale=1.0, hedge_trigger=0.25, max_hedge=1.0)
PU90_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC, **_COST_DOC,
            "implied_vol_premium": "Implied volatility of the benchmark put as a multiple of its unconditional volatility (the variance risk premium).",
            "hedge_scale": "Notional of the put per unit of wealth when the forecast volatility is ``hedge_trigger`` above implied.",
            "hedge_trigger": "Excess of forecast over implied volatility at which the hedge reaches ``hedge_scale`` notional.",
            "max_hedge": "Largest put notional per unit of wealth."}

PU90_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_OUTCOME + _risky_block() + r'''
from scipy.stats import norm


def atm_forward_put_premium(sigma, tau, drift):
    """Black price of an at-the-forward put per unit of notional (zero rates, strike = forward = 1 + drift * tau).

    Pricing on the forward removes the benchmark's expected return from the comparison between the
    option's price and its expected payoff, so the implied volatility is the only difference.
    """
    F = 1.0 + float(drift) * float(tau)
    sd = float(sigma) * np.sqrt(float(tau))
    d1 = (np.log(F) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    return float(norm.cdf(-d2) - F * norm.cdf(-d1))


def benchmark_volatility(p):
    """Unconditional annual volatility of the equal-weighted benchmark."""
    S = _covariance(p)
    K = S.shape[0]
    wb = np.full(K, 1.0 / K)
    return float(np.sqrt(wb @ S @ wb))


def hedge_ratio(forecast_vol, implied_vol, trigger, max_hedge):
    """Put notional per unit of wealth: zero below implied vol, rising linearly to ``max_hedge``."""
    excess = forecast_vol / implied_vol - 1.0
    return max_hedge * np.clip(excess / trigger, 0.0, 1.0)


def _simulate_overlay(p, rng, weights_fn):
    """GARCH factor simulation with a derivative overlay on the benchmark.

    The book earns its asset return plus the overlay P&L: at the start of each period the model
    buys h_t at-the-money puts on the equal-weighted benchmark at the (constant) implied
    volatility, paying the premium, and receives max(-r_b, 0) per unit notional at the end.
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
    premium = atm_forward_put_premium(implied, h, float(wb @ mu))
    for t in range(T):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * drift_sd * eps[t]
        signal = x + (drift_sd / float(p.signal_snr)) * eta[t]
        W = weights_fn(p, t, hist[:t], signal, q, w_prev)
        W_path[t] = W
        H = hedge_ratio(sigma_b * np.sqrt(q), implied, float(p.hedge_trigger), float(p.max_hedge)) * float(p.hedge_scale)
        H_path[t] = H
        F = sigma_f * np.sqrt(q * h) * z[t]
        R = (mu + x) * h + betas[None, :] * F[:, None] + e_idio[t] * idio_h
        rb[t] = R @ wb
        overlay[t] = H * (np.maximum(-rb[t], 0.0) - premium)
        r[t] = (R * W).sum(axis=1) + overlay[t]
        hist[t] = R
        q = (1.0 - a - b) + a * z[t] ** 2 + b * q
        w_prev = W
    return r, rb, W_path, q, overlay, H_path


def _weights(p, t, hist, signal, q, w_prev):
    """Signal-driven capped mean-variance book; the overlay is sized separately from the GARCH variance."""
    return _project_capped_simplex(_risky_book(p, signal), float(p.max_weight))


def simulate(p, rng):
    """Signal book with a variance-risk-premium put overlay versus the equal-weighted book."""
    r, rb, w, q, overlay, H = _simulate_overlay(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    tail = rb <= np.quantile(rb, 0.05)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu),
                             "mean_hedge_notional": float(H.mean()),
                             "overlay_pnl_annual": float(overlay.mean() * float(p.ppy)),
                             "overlay_pnl_in_worst_benchmark_months": float(overlay[tail].mean() * float(p.ppy)),
                             "mean_factor_variance": float(q.mean())})
'''

# --------------------------------------------------------------------------- 91
SL91_BASE = _signal_base(stop_level=0.08, cost_bps=5.0)
SL91_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
            "stop_level": "Drawdown of the strategy from its running peak that triggers the stop-out (fraction of the peak).",
            "cost_bps": "Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book)."}

SL91_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_WEALTH_SIM_CASH + PORT_OUTCOME + _risky_block() + r'''
def stop_rule(drawdown, stopped, forecast_score, stop_level):
    """Stop-loss state transition.

    A running strategy is stopped out when its drawdown reaches ``stop_level``.  A stopped
    strategy stays in cash until its drawdown is back below the level *and* the forecast
    score of the risky book (the signal projected on the book) is positive, i.e. until the
    information that drives the allocation has turned favourable again.  Returns the new
    stopped flags and the invested flags.
    """
    was_stopped = stopped.copy()
    stopped = stopped | (drawdown >= stop_level)
    reenter = was_stopped & (drawdown < stop_level) & (forecast_score > 0.0)
    stopped = stopped & ~reenter
    return stopped, ~stopped


def _weights(p, t, hist, signal, wealth, peak, w_prev, state):
    """Stop-loss overlay on the signal book: fully invested or in cash, with a forecast-based re-entry."""
    W = _risky_book(p, signal)
    if "stopped" not in state:
        state["stopped"] = np.zeros(wealth.size, dtype=bool)
    drawdown = np.clip(1.0 - wealth / peak, 0.0, 1.0)
    score = np.sum(signal * W, axis=1)
    stopped, invested = stop_rule(drawdown, state["stopped"], score, float(p.stop_level))
    state["stopped"] = stopped
    state["invested"] = state.get("invested", 0.0) + float(np.mean(invested))
    return _blend(W, invested.astype(float))


def simulate(p, rng):
    """Stop-loss strategy versus the equal-weighted book."""
    state = {}
    r, rb, w, wealth, peak, turnover = _simulate_wealth_cash(p, rng, lambda p, t, h, s, wl, pk, wp: _weights(p, t, h, s, wl, pk, wp, state))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    path = np.cumprod(1.0 + r, axis=0)
    dd = 1.0 - path / np.maximum.accumulate(path, axis=0)
    path_b = np.cumprod(1.0 + rb, axis=0)
    dd_b = 1.0 - path_b / np.maximum.accumulate(path_b, axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu),
                             "fraction_invested": float(state["invested"] / int(p.T)),
                             "mean_drawdown": float(dd.mean()), "max_drawdown_mean": float(dd.max(axis=0).mean()),
                             "benchmark_max_drawdown_mean": float(dd_b.max(axis=0).mean())})
'''

# --------------------------------------------------------------------------- 92
EW92_BASE = _signal_base(ewma_decay=0.94, prior_weight=6.0)
EW92_BASE.pop("risk_aversion", None)
EW92_BASE.pop("garch_alpha", None)
EW92_BASE.pop("garch_beta", None)
EW92_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_COST_DOC,
            "drift_persistence": _SIGNAL_DOC["drift_persistence"], "drift_sd": _SIGNAL_DOC["drift_sd"],
            "signal_snr": _SIGNAL_DOC["signal_snr"],
            "ewma_decay": "Monthly decay factor of the exponentially weighted covariance (RiskMetrics uses 0.94 for daily data).",
            "prior_weight": "Weight (in months of data) of the structural one-factor prior blended into the EWMA estimate."}

EW92_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + PORT_OUTCOME + r'''
def ewma_covariance(hist, lam, prior, prior_weight):
    """Per-scenario exponentially weighted covariance of the realised history, blended with a prior.

    ``hist`` is the (t, n, K) history of realised returns; scenario n's covariance is the
    decay-weighted sum of outer products r_s r_s' with weights lam^(t-1-s), plus the structural
    prior ``prior`` with the weight of ``prior_weight`` months of data.
    """
    n, K = hist.shape[1], hist.shape[2]
    t = hist.shape[0]
    weights = lam ** np.arange(t - 1, -1, -1)
    S = np.einsum("s,snk,snj->nkj", weights, hist, hist)
    return (S + prior_weight * prior[None, :, :]) / (weights.sum() + prior_weight)


def _mv_rows_cov(forecast, S, gamma, cap, iters=120):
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


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Minimum-variance book on the EWMA covariance of each scenario's own realised history."""
    S_prior = _covariance(p) / float(p.ppy)
    S = ewma_covariance(hist, float(p.ewma_decay), S_prior, float(p.prior_weight))
    if cache is not None:
        cache.append(float(S[:, np.arange(S.shape[1]), np.arange(S.shape[1])].mean()))
    return _mv_rows_cov(np.zeros((S.shape[0], S.shape[1])), S, 1.0, float(p.max_weight))


def simulate(p, rng):
    """RiskMetrics-style minimum-variance rebalancing versus the equal-weighted book."""
    cache = []
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp, cache))
    mu, vols, betas, idio = _asset_inputs(p)
    w_avg = w.mean(axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "factor_exposure": float(w_avg @ betas),
                             "mean_estimated_variance": float(np.mean(cache)) * float(p.ppy)})
'''

SPECS = [
    dict(
        index=89, family="portfolio", slug="garch-risk-parity",
        title="Risk Parity with a GARCH-Updated Covariance",
        summary=(
            "Equal-risk-contribution allocation re-solved every month on a covariance whose "
            "common-factor variance follows a GARCH(1,1) process known at the start of each "
            "period.  When the factor variance is high, the risk contribution of every high-beta "
            "asset rises and the risk-parity solver shifts weight towards low-beta names - the "
            "rule therefore times factor volatility without any return forecast and without "
            "the corner solutions of a minimum-variance optimiser.  The cyclical-coordinate "
            "solver runs on all scenarios at once and converges to equal risk contributions "
            "to machine precision."
        ),
        math=r'''
With the factor variance $q_{t,n}$ of scenario $n$, the covariance is $\Sigma_{t,n} = q_{t,n} \sigma_F^2 \beta\beta^{\top} + D$ "
"and the risk-parity book $w_{t,n}$ solves

$$ w_k (\Sigma_{t,n} w)_k = \frac{1}{K} w^{\top} \Sigma_{t,n} w \quad \text{for every } k, \qquad \mathbf{1}^{\top} w = 1, $$

solved row by row with the cyclical-coordinate method: holding the other weights fixed, the condition for $w_i$ is the quadratic "
"$\Sigma_{ii} w_i^2 + w_i \sum_{j \ne i} \Sigma_{ij} w_j - (w^{\top}\Sigma w)/K = 0$, whose positive root is the update; sweeps stop at a "
"tolerance of $10^{-10}$ and the capped-simplex projection of the simulator enforces $w \le c$.  Since $\Sigma_{ii}$ of a high-beta asset "
"grows with $q_{t,n}$ while that of a low-beta asset does not, the equal-risk solution rotates towards low beta as $q$ rises."
''',
        defaults=RP89_BASE, params_doc=RP89_DOC, code=RP89_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("garch_beta", [0.0, 0.5, 0.8, 0.88, 0.95]),
        extra_tests=r'''

def test_risk_contributions_are_equal_at_constant_factor_variance() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    S = model.garch_covariance_rows(betas, idio, np.ones(3), float(params.factor_vol))
    w = model.risk_parity_rows(S)
    for n in range(3):
        rc = model.risk_contributions(w[n], S[n])
        assert rc.min() > 0
        assert np.ptp(rc) < 1e-8
    assert np.allclose(w.sum(axis=1), 1.0)


def test_higher_factor_variance_lowers_the_beta_of_the_risk_parity_book() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    calm = model.risk_parity_rows(model.garch_covariance_rows(betas, idio, np.array([0.05]), float(params.factor_vol)))[0]
    wild = model.risk_parity_rows(model.garch_covariance_rows(betas, idio, np.array([4.0]), float(params.factor_vol)))[0]
    assert wild @ betas < calm @ betas
    assert wild[-1] > calm[-1]


def test_inverse_volatility_is_the_solution_for_a_diagonal_covariance() -> None:
    # with no correlations, equal risk contributions mean w_k * sigma_k equal for all k
    S = np.diag([0.04, 0.09, 0.01])[None]
    w = model.risk_parity_rows(S)[0]
    inv_vol = 1.0 / np.sqrt(np.diag(S[0]))
    assert np.allclose(w, inv_vol / inv_vol.sum(), atol=1e-8)
''',
        notes=(
            "Risk parity is usually sold as forecast-free, but it still needs a covariance, and "
            "a GARCH-updated one turns it into a volatility-timing rule with a smooth, "
            "non-corner response: the book's beta falls as the factor variance rises.  The "
            "sweep over the GARCH persistence shows how much of the realised Sharpe ratio "
            "comes from that timing compared with the static risk-parity book of model 53.  "
            "Extensions: risk budgets other than equal (the same solver with a budget vector), "
            "a correlation dynamics (DCC) in addition to the factor variance, and the EWMA "
            "covariance of model 92 as the estimator."
        ),
    ),
    dict(
        index=90, family="portfolio", slug="variance-risk-premium-put-overlay",
        title="Tail-Risk Put Overlay with Variance-Risk-Premium Timing",
        summary=(
            "A signal-driven equity book plus an at-the-money put on the equal-weighted "
            "benchmark, bought only when the GARCH forecast of benchmark volatility exceeds "
            "the constant implied volatility at which the put is priced.  The overlay is the "
            "discrete version of a variance-risk-premium trade: when realised variance is "
            "predictably above implied, insurance has positive expected value *and* pays off "
            "in exactly the states in which the book loses; when implied is above forecast, "
            "the premium is a certain loss and no put is bought.  The model reports the "
            "overlay's P&L in the worst five percent of benchmark months."
        ),
        math=r'''
Let $\sigma_b = \sqrt{w_b^{\top} \Sigma w_b}$ be the unconditional benchmark volatility and $\sigma_{\text{impl}} = (1 + \pi) \sigma_b$ the "
"constant implied volatility ($\pi$ the variance risk premium).  The forecast volatility for the coming month is "
"$\hat\sigma_t = \sigma_b \sqrt{q_t}$, and the put notional per unit of wealth is

$$ h_t = h_{\max} \, \mathrm{clip}\Big( \frac{\hat\sigma_t / \sigma_{\text{impl}} - 1}{\kappa},\; 0,\; 1 \Big) \times s , $$

with $\kappa$ the trigger excess and $s$ the scale.  The put is priced on the forward $F = 1 + \mu_b h$ with the Black formula, "
"$P = N(-d_2) - F N(-d_1)$, $d_1 = [\ln F + \tfrac12 \sigma_{\text{impl}}^2 h] / (\sigma_{\text{impl}} \sqrt h)$, $d_2 = d_1 - \sigma_{\text{impl}} \sqrt h$, and the overlay P&L is "
"$h_t \, (\max(-r_{b,t}, 0) - P)$.  Pricing on the forward removes the benchmark's expected return from the comparison, so with "
"$r_{b,t} \sim \mathcal{N}(\mu_b h, \hat\sigma_t^2 h)$ the overlay's expected P&L is positive exactly when $\hat\sigma_t > \sigma_{\text{impl}}$ and zero when they are equal; "
"the put also pays off precisely in the left tail, so the hedging and timing motives point the same way."
''',
        defaults=PU90_BASE, params_doc=PU90_DOC, code=PU90_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("implied_vol_premium", [0.0, 0.05, 0.1, 0.15, 0.25]),
        extra_tests=r'''

def test_hedge_is_zero_below_implied_volatility_and_saturates_above() -> None:
    h = model.hedge_ratio(np.array([0.08, 0.12, 0.15, 0.20]), 0.12, 0.25, 1.0)
    assert h[0] == 0.0
    assert np.isclose(h[2], (0.25 / 0.25))
    assert h[3] == 1.0


def test_put_premium_is_increasing_in_volatility_and_decreasing_in_the_forward() -> None:
    assert model.atm_forward_put_premium(0.12, 1.0 / 12, 0.0) < model.atm_forward_put_premium(0.24, 1.0 / 12, 0.0)
    assert 0.01 < model.atm_forward_put_premium(0.12, 1.0 / 12, 0.0) < 0.02
    assert model.atm_forward_put_premium(0.12, 1.0 / 12, 0.06) < model.atm_forward_put_premium(0.12, 1.0 / 12, 0.0)


def test_overlay_pays_off_in_the_worst_benchmark_months() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    r, rb, w, q, overlay, H = model._simulate_overlay(params, np.random.default_rng(11), model._weights)
    tail = rb <= np.quantile(rb, 0.05)
    assert overlay[tail].mean() > 0.0
    assert H.mean() > 0.0


def test_overlay_reduces_the_left_tail_of_the_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    rng = np.random.default_rng(4)
    r, *_ = model._simulate_overlay(params, rng, model._weights)
    rng = np.random.default_rng(4)
    r0, *_ = model._simulate_overlay(model.Params(**{**model.DEFAULTS, **SMALL, "max_hedge": 0.0}), rng, model._weights)
    assert np.quantile(r, 0.01) > np.quantile(r0, 0.01)
''',
        notes=(
            "Protective puts normally cost Sharpe ratio because implied volatility is above "
            "realised; this model makes the purchase conditional on a GARCH forecast that is "
            "above implied, which in a world of constant implied volatility is a genuine "
            "timing signal.  The overlay's P&L in the worst benchmark months is the number to "
            "watch: it is the insurance benefit, while the annualised overlay P&L shows "
            "whether the timing beat the premium.  The sweep over the implied-volatility "
            "premium shows the edge shrinking as puts get more expensive.  Extensions: puts "
            "priced on a smile (OTM puts richer), a VIX-like hedge asset instead of a "
            "synthetic put, and a notional cap relative to the book's beta."
        ),
    ),
    dict(
        index=91, family="portfolio", slug="stop-loss-forecast-reentry",
        title="Stop-Loss Rule with Forecast-Based Re-Entry",
        summary=(
            "A signal-driven book protected by a stop-loss: when the strategy's drawdown from "
            "its running peak reaches the stop level it moves entirely to cash, and it re-enters "
            "only once the drawdown is back below the level and the forecast score of the risky "
            "book (the signal projected on the book it would hold) has turned positive.  In a "
            "world where expected-return deviations are persistent, a loss on the book is "
            "itself evidence that the assets held are in a bad state, so stopping out has "
            "forecast value - unlike the drawdown rule of model 82, which only scales exposure.  "
            "The price is transaction costs at both ends and the possibility of missing the "
            "rebound."
        ),
        math=r'''
With $W_t$ the strategy wealth, $P_t = \max_{s \le t} W_s$ and $D_t = 1 - W_t / P_t$, the stop state $\sigma_t \in \{0, 1\}$ follows

$$ \sigma_t = \begin{cases} 1 & \text{if } D_t \ge s \quad \text{(stop out)}, \\
0 & \text{if } \sigma_{t-1} = 1,\; D_t < s \text{ and } g_t > 0 \quad \text{(re-enter)}, \\
\sigma_{t-1} & \text{otherwise}, \end{cases} $$

where $g_t = \sum_k s_{t,k} \hat w_{t,k}$ is the signal projected on the risky book $\hat w_t$ the model would hold.  The exposure is "
"$e_t = 1 - \sigma_t$ and the book $w_t = e_t \hat w_t$ with the balance in cash; turnover costs $c \, \|w_t - w_{t-1}\|_1 / 2$ are paid "
"on the stop-out and on the re-entry.  A stop-loss is *not* a free option: it realises the loss $s$ and then holds cash, so it only "
"adds value if returns are negatively persistent at the stop horizon - here through the AR(1) drift, which makes a drawdown informative about the drift of the held assets."
''',
        defaults=SL91_BASE, params_doc=SL91_DOC, code=SL91_CODE, imports="",
        weights="cash_leg", risk_test=True,
        sweep=("stop_level", [0.04, 0.06, 0.08, 0.12, 0.2]),
        extra_tests=r'''

def test_stop_triggers_at_the_level_and_reentry_needs_a_positive_forecast() -> None:
    stopped = np.zeros(3, dtype=bool)
    dd = np.array([0.03, 0.09, 0.05])
    score = np.array([0.0, 0.0, 0.0])
    stopped, invested = model.stop_rule(dd, stopped, score, 0.08)
    assert stopped.tolist() == [False, True, False]
    assert invested.tolist() == [True, False, True]
    # still below the level but with a negative forecast: stays in cash
    stopped, invested = model.stop_rule(np.array([0.0, 0.05, 0.0]), stopped, np.array([0.0, -0.01, 0.0]), 0.08)
    assert stopped[1] and not invested[1]
    # forecast turns positive and the drawdown is below the level: re-enters
    stopped, invested = model.stop_rule(np.array([0.0, 0.05, 0.0]), stopped, np.array([0.0, 0.01, 0.0]), 0.08)
    assert not stopped[1] and invested[1]


def test_strategy_drawdown_is_smaller_than_the_benchmark() -> None:
    out = model.simulate(model.Params(**{**model.DEFAULTS, **SMALL}), np.random.default_rng(6))
    dd = (1.0 - np.cumprod(1.0 + out.r, axis=0) / np.maximum.accumulate(np.cumprod(1.0 + out.r, axis=0), axis=0)).max(axis=0).mean()
    ddb = (1.0 - np.cumprod(1.0 + out.rb, axis=0) / np.maximum.accumulate(np.cumprod(1.0 + out.rb, axis=0), axis=0)).max(axis=0).mean()
    assert dd < ddb
''',
        notes=(
            "Stop-losses are the most popular and most misunderstood risk rule: with "
            "independent returns they only add cost, because the stop realises a loss that "
            "the subsequent recovery would otherwise have repaired.  They earn their keep when "
            "losses are informative about the near future - momentum crashes, regime "
            "persistence, or, as here, a persistent deviation in expected returns.  The "
            "forecast-based re-entry is what separates this rule from a trailing stop that "
            "re-enters on a calendar schedule.  The sweep over the stop level shows the "
            "trade-off between the protection and the cost of being stopped out too often.  "
            "Extensions: a trailing stop on the benchmark rather than the strategy, a "
            "partial stop (half to cash), and a re-entry smoothed over several periods."
        ),
    ),
    dict(
        index=92, family="portfolio", slug="ewma-covariance-minimum-variance",
        title="Dynamic Minimum-Variance with an EWMA (RiskMetrics) Covariance",
        summary=(
            "Re-estimates the covariance every month from each scenario's own realised return "
            "history with an exponentially weighted average (RiskMetrics-style), blended with "
            "the structural one-factor prior so that early periods are not dominated by a "
            "handful of observations, and holds the capped minimum-variance book on that "
            "estimate.  The model uses no return forecast: its only information is the "
            "volatility and correlation of recent returns, which the GARCH factor process "
            "makes persistent.  It is the practitioner's version of model 81 - the same "
            "target, but with the covariance *estimated* from data rather than read off the "
            "true state of the world."
        ),
        math=r'''
For scenario $n$ with realised history $r_{1,t}, \dots, r_{t,n} \in \mathbb{R}^K$ the estimate is

$$ \hat\Sigma_{t,n} = \frac{\sum_{s \le t} \lambda^{t-s} r_{s,n} r_{s,n}^{\top} + \kappa \, \Sigma_0}{\sum_{s \le t} \lambda^{t-s} + \kappa}, $$

with $\lambda$ the monthly decay, $\kappa$ the prior weight in months of data and $\Sigma_0$ the structural covariance; the book is the "
"capped long-only minimum-variance solution on each scenario's own estimate,

$$ w_{t,n} = \arg\min_{\mathbf{1}^{\top} w = 1,\; 0 \le w \le c} w^{\top} \hat\Sigma_{t,n} w , $$

solved with a FISTA iteration whose step uses the largest eigenvalue across scenarios.  Returns are not demeaned, so the estimate "
"is a second-moment matrix; with persistent factor variance the EWMA tracks the current regime with a lag of about $1/(1-\lambda)$ months."
''',
        defaults=EW92_BASE, params_doc=EW92_DOC, code=EW92_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("ewma_decay", [0.6, 0.8, 0.94, 0.98, 1.0]),
        extra_tests=r'''

def test_no_history_gives_the_structural_minimum_variance_book() -> None:
    params = model.Params(**model.DEFAULTS)
    S0 = model._covariance(params) / float(params.ppy)
    S = model.ewma_covariance(np.zeros((0, 4, 8)), float(params.ewma_decay), S0, float(params.prior_weight))
    assert np.allclose(S, np.broadcast_to(S0, (4, 8, 8)))
    w = model._mv_rows_cov(np.zeros((4, 8)), S, 1.0, float(params.max_weight))[0]
    w_ref = model._mv_rows(np.zeros((1, 8)), S0, 1.0, float(params.max_weight), iters=300)[0]
    assert np.abs(w - w_ref).max() < 1e-3


def test_ewma_covariance_of_a_constant_history_equals_the_outer_product() -> None:
    r = np.array([[0.01, -0.02], [0.01, -0.02], [0.01, -0.02]])
    hist = np.broadcast_to(r[:, None, :], (3, 2, 2))
    S = model.ewma_covariance(hist, 0.9, np.eye(2), 0.0)
    assert np.allclose(S, np.outer(r[0], r[0])[None].repeat(2, axis=0))


def test_higher_realised_factor_variance_lowers_the_book_beta() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    rng = np.random.default_rng(2)
    def hist_for(scale):
        n, T, K = 64, 24, mu.size
        common = rng.standard_normal((T, n)) * (float(params.factor_vol) / np.sqrt(12.0)) * scale
        return betas[None, None, :] * common[:, :, None] + idio[None, None, :] * rng.standard_normal((T, n, K)) / np.sqrt(12.0)
    S0 = model._covariance(params) / float(params.ppy)
    calm = model._mv_rows_cov(np.zeros((64, 8)), model.ewma_covariance(hist_for(0.5), 0.94, S0, 6.0), 1.0, 0.4)
    wild = model._mv_rows_cov(np.zeros((64, 8)), model.ewma_covariance(hist_for(3.0), 0.94, S0, 6.0), 1.0, 0.4)
    assert (wild @ betas).mean() < (calm @ betas).mean()
''',
        notes=(
            "RiskMetrics made the exponentially weighted covariance the industry standard "
            "because it tracks regime changes with a single parameter; here the history is "
            "the scenario's own realised path and the prior keeps the estimate sane when "
            "the history is short.  The result is a minimum-variance book that reacts to "
            "realised volatility with a lag, which is exactly the gap between this model and "
            "the GARCH version (81) that observes the true variance state.  The sweep over "
            "the decay shows the usual bias-variance trade-off: a fast decay tracks regimes "
            "but estimates a noisy covariance from a few observations; a decay of one is the "
            "equal-weighted sample second moment.  Extensions: a two-factor EWMA, demeaned "
            "returns with an EWMA mean, and a shrinkage of the estimate towards the prior "
            "that grows with the estimation error."
        ),
    ),
]
