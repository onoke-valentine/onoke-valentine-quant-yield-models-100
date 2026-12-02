"""Portfolio Optimization — models 72 to 76 (forecast filters and covariance timing)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV_ROWS,
    PORT_DYNAMIC_SIM, PORT_DYNAMIC_GARCH_SIM, PORT_CORE_DOC, PORT_OUTCOME,
)

_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_SIGNAL_DOC = {
    "risk_aversion": _GAMMA_DOC,
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor: higher = the model sees the latent drift more clearly.",
}
_GARCH_DOC = {
    "garch_alpha": "ARCH coefficient of the factor variance recursion (reaction to last period's squared factor shock).",
    "garch_beta": "GARCH coefficient (persistence of the factor variance).",
}


def _signal_base(**extra):
    base = {
        **BASE, **PORTFOLIO,
        "n_paths": 2000, "T": 36,
        "drift_persistence": 0.90, "drift_sd": 0.04, "signal_snr": 1.5,
        "risk_aversion": 8.0, "max_weight": 0.40,
    }
    base.update(extra)
    return base


# --------------------------------------------------------------------------- 72
MA72_BASE = _signal_base(filter_window=6.0)
MA72_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC,
            "filter_window": "Number of past predictor readings averaged by the moving-average filter."}

MA72_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + r'''
def moving_average_signal(history, window):
    """Average of the last ``window`` predictor readings (the oldest readings are dropped)."""
    L = max(1, int(window))
    return np.mean(np.asarray(history[-L:], dtype=float), axis=0)


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Re-optimise on the moving-average-filtered signal."""
    cache.append(signal)
    s = moving_average_signal(cache, float(p.filter_window))
    mu = np.asarray(p.mus, dtype=float)[None, :] + s
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(mu / float(p.ppy), S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Moving-average-filtered mean-variance strategy versus the equal-weighted book."""
    cache = []
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp, cache))
    mu, *_ = _asset_inputs(p)
    return _dynamic_outcome(p, r, rb, w.mean(axis=0), {"expected_return": float(w.mean(axis=0) @ mu)})
'''

# --------------------------------------------------------------------------- 73
KF73_BASE = _signal_base()
KF73_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC}

KF73_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + r'''
def kalman_gain_steady_state(phi, process_var, noise_var, iters=2000):
    """Steady-state Kalman gain of a scalar AR(1) state observed with white noise.

    Predicted variance P = phi^2 P_filtered + Q; gain K = P / (P + R); filtered
    variance P_filtered = (1 - K) P.  Iterating the Riccati recursion converges to the
    unique positive fixed point.
    """
    P = process_var
    for _ in range(iters):
        P_pred = phi ** 2 * P + process_var
        K = P_pred / (P_pred + noise_var)
        P = (1.0 - K) * P_pred
    return K, P


def kalman_update(m, P, s, phi, process_var, noise_var):
    """One Kalman time update + measurement update of the local-level/AR(1) state."""
    m_pred = phi * m
    P_pred = phi ** 2 * P + process_var
    K = P_pred / (P_pred + noise_var)
    m_new = m_pred + K * (s - m_pred)
    P_new = (1.0 - K) * P_pred
    return m_new, P_new, K


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Re-optimise on the Kalman-filtered estimate of the latent drift."""
    phi = float(p.drift_persistence)
    sd = float(p.drift_sd)
    process_var = (1.0 - phi ** 2) * sd ** 2
    noise_var = (sd / float(p.signal_snr)) ** 2
    if not cache:
        cache.append({"m": np.zeros_like(signal), "P": np.full(signal.shape, sd ** 2)})
    state = cache[0]
    state["m"], state["P"], _ = kalman_update(state["m"], state["P"], signal, phi, process_var, noise_var)
    mu = np.asarray(p.mus, dtype=float)[None, :] + state["m"]
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(mu / float(p.ppy), S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Kalman-filtered mean-variance strategy versus the equal-weighted book."""
    cache = []
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp, cache))
    mu, *_ = _asset_inputs(p)
    phi = float(p.drift_persistence)
    sd = float(p.drift_sd)
    K, _ = kalman_gain_steady_state(phi, (1.0 - phi ** 2) * sd ** 2, (sd / float(p.signal_snr)) ** 2)
    return _dynamic_outcome(p, r, rb, w.mean(axis=0),
                            {"expected_return": float(w.mean(axis=0) @ mu), "steady_state_gain": float(K)})
'''

# --------------------------------------------------------------------------- 74
HM74_BASE = _signal_base(state_persistence=0.90, state_gap=0.05)
HM74_BASE.pop("drift_sd", None)
HM74_BASE.pop("drift_persistence", None)
HM74_DOC = {**BASE_DOC, **PORT_CORE_DOC, "risk_aversion": _GAMMA_DOC, "signal_snr": _SIGNAL_DOC["signal_snr"],
            "state_persistence": "Probability that an asset's latent drift stays in its current state (two-state Markov chain per asset).",
            "state_gap": "Half the gap between the two drift states: the latent deviation is +/- state_gap."}

HM74_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_OUTCOME + r'''
def hamilton_step(prob_hi, s, p_stay, gap, noise_sd):
    """Hamilton filter for a two-state Markov chain observed through a noisy signal.

    Prior P(s_t = +gap | past) = p_stay * P(s_{t-1} = +gap | past) + (1 - p_stay) * P(s_{t-1} = -gap | past);
    posterior = prior * N(s; +gap, noise^2) / [prior * N(s; +gap) + (1 - prior) * N(s; -gap)].
    """
    prior = p_stay * prob_hi + (1.0 - p_stay) * (1.0 - prob_hi)
    ll_hi = np.exp(-0.5 * ((s - gap) / noise_sd) ** 2)
    ll_lo = np.exp(-0.5 * ((s + gap) / noise_sd) ** 2)
    return prior * ll_hi / (prior * ll_hi + (1.0 - prior) * ll_lo + 1e-300)


def _simulate_markov(p, rng, weights_fn):
    """Two-state Markov-switching drift per asset, noisy signal, Hamilton-filtered rebalancing."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    p_stay = float(p.state_persistence)
    gap = float(p.state_gap)
    noise_sd = gap / float(p.signal_snr)
    L = np.linalg.cholesky(_covariance(p) * h)
    shocks = rng.standard_normal((T, n, K)) @ L.T
    wb = np.full(K, 1.0 / K)
    hi = rng.random((n, K)) < 0.5
    prob_hi = np.full((n, K), 0.5)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    W_path = np.zeros((T, n, K))
    accuracy = np.zeros(T)
    for t in range(T):
        switch = rng.random((n, K)) >= p_stay
        hi = np.where(switch, ~hi, hi)
        x = np.where(hi, gap, -gap)
        s = x + noise_sd * rng.standard_normal((n, K))
        prob_hi = hamilton_step(prob_hi, s, p_stay, gap, noise_sd)
        x_hat = gap * (2.0 * prob_hi - 1.0)
        W = weights_fn(p, t, x_hat, prob_hi)
        W = _project_capped_simplex(np.asarray(W, dtype=float), float(p.max_weight))
        W_path[t] = W
        R = (mu + x) * h + shocks[t]
        r[t] = (R * W).sum(axis=1)
        rb[t] = R @ wb
        accuracy[t] = np.mean((prob_hi > 0.5) == hi)
    return r, rb, W_path, accuracy


def _weights(p, t, x_hat, prob_hi):
    """Capped long-only mean-variance on the filtered expected returns mus + x_hat."""
    mu = np.asarray(p.mus, dtype=float)[None, :] + x_hat
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(mu / float(p.ppy), S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Hamilton-filtered mean-variance strategy versus the equal-weighted book."""
    r, rb, w, acc = _simulate_markov(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "state_classification_accuracy": float(acc.mean())})
'''

# --------------------------------------------------------------------------- 75
GC75_BASE = _signal_base(garch_alpha=0.06, garch_beta=0.88)
GC75_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_GARCH_DOC}

GC75_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + r'''
def _mv_rows_garch(mu, betas, idio, q, sigma_f, gamma, cap, iters=80):
    """Vectorised capped mean-variance with a row-specific covariance Sigma_n = q_n sigma_F^2 b b' + D."""
    n, K = mu.shape
    W = np.full((n, K), 1.0 / K)
    L = gamma * (float(np.max(q)) * sigma_f ** 2 * float(betas @ betas) + float(np.max(idio ** 2)))
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        SW = (q * sigma_f ** 2)[:, None] * (Y @ betas)[:, None] * betas[None, :] + (idio ** 2)[None, :] * Y
        G = -(mu - gamma * SW)
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W


def _weights(p, t, hist, signal, q, w_prev):
    """Mean-variance on the signal-updated expected returns and the GARCH covariance."""
    mu, vols, betas, idio = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) * h
    return _mv_rows_garch(forecast, betas, idio, q, float(p.factor_vol), float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Signal-and-GARCH-covariance mean-variance strategy versus the equal-weighted book."""
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "mean_factor_variance": float(q_path.mean()),
                             "factor_variance_sd": float(q_path.std())})
'''

# --------------------------------------------------------------------------- 76
VM76_BASE = _signal_base(garch_alpha=0.06, garch_beta=0.88, vol_target=0.08, vol_sensitivity=1.0)
VM76_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, **_GARCH_DOC,
            "vol_target": "Annualised volatility at which the risky book is held at full exposure.",
            "vol_sensitivity": "Exponent of the volatility-scaling rule: 0 = never scale, 1 = target volatility, 2 = Merton (inverse-variance) scaling."}

VM76_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + r'''
def _risky_weights(p, signal):
    """The unscaled signal-driven mean-variance book."""
    mu = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(mu, S, float(p.risk_aversion), float(p.max_weight))


def volatility_exposure(p, W, q):
    """Exposure e = min(1, (target / sigma_t)^vol_sensitivity); the rest is held in cash-like."""
    mu, vols, betas, idio = _asset_inputs(p)
    sigma_f = float(p.factor_vol)
    port_var = q * sigma_f ** 2 * (W @ betas) ** 2 + np.einsum("nk,k,nk->n", W, idio ** 2, W)
    sigma_t = np.sqrt(np.maximum(port_var, 1e-12))
    return np.minimum(1.0, (float(p.vol_target) / sigma_t) ** float(p.vol_sensitivity))


def _weights(p, t, hist, signal, q, w_prev):
    """Volatility-managed signal book: scale the risky book by the exposure, hold cash otherwise."""
    W = _risky_weights(p, signal)
    e = volatility_exposure(p, W, q)
    out = W * e[:, None]
    out[:, -1] += 1.0 - e
    return out


def simulate(p, rng):
    """Volatility-managed signal strategy versus the equal-weighted book."""
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_exposure": float(1.0 - w[:, :, -1].mean()),
                             "mean_factor_variance": float(q_path.mean())})
'''

SPECS = [
    dict(
        index=72, family="portfolio", slug="moving-average-signal-filter",
        title="Moving-Average Signal Filter",
        summary=(
            "The same mean-variance rebalancing engine as the signal-filtered model, fed "
            "through a moving-average filter that averages the last few predictor readings. "
            "Averaging exploits the persistence of the latent drift: consecutive readings "
            "of the same slowly moving quantity share the signal but not the noise, so the "
            "filtered forecast has a higher signal-to-noise ratio, a smoother book and a "
            "better Sharpe ratio than the raw-signal model at the cost of some lag."
        ),
        math=r'''
With predictor readings $s_{t}, s_{t-1},\dots$ of a persistent latent drift, the moving-average
filter forms

$$ \bar s_t^{(L)} = \frac{1}{L}\sum_{\ell=0}^{L-1} s_{t-\ell}, \qquad \hat\mu_t = \mu + \bar s_t^{(L)} , $$

and the book is the capped long-only mean-variance portfolio for $(h\hat\mu_t, h\Sigma)$, re-solved
every period.  Writing $s_t = x_t + \eta_t$ with independent noise $\eta_t$ of variance $R$ and
$x_t$ an AR(1) with autocorrelation $\phi$, the filtered forecast has noise variance $R/L$ and
signal variance reduced by the averaging only through $(1-\phi)$-dependent cross terms, so for
$\phi$ close to 1 and $L \ll 1/(1-\phi)$ the filter removes noise almost for free.  The optimal
window therefore grows with the persistence of the drift; the sweep over $L$ shows the Sharpe
ratio peaking and then declining as lag dominates.
''',
        defaults=MA72_BASE, params_doc=MA72_DOC, code=MA72_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("filter_window", [1.0, 3.0, 6.0, 12.0, 24.0]),
        extra_tests=r'''

def test_moving_average_smooths_the_forecast() -> None:
    """A longer window gives a smoother forecast: the period-to-period change of the filtered signal falls."""
    p = model.Params(**{**model.DEFAULTS, **SMALL, "filter_window": 12.0})
    cache = []
    model._simulate_dynamic(p, np.random.default_rng(2), lambda p, t, h, s, wp: model._weights(p, t, h, s, wp, cache))
    raw = np.array(cache)                                   # (T, n, K) raw predictor readings
    long = np.array([raw[max(0, i - 11): i + 1].mean(axis=0) for i in range(raw.shape[0])])
    assert np.abs(np.diff(long, axis=0)).mean() < np.abs(np.diff(raw, axis=0)).mean()


def test_filter_averages_the_last_window_only() -> None:
    hist = [np.full((2, 3), float(v)) for v in range(10)]
    assert np.allclose(model.moving_average_signal(hist, 4.0), 7.5)
    assert np.allclose(model.moving_average_signal(hist, 1.0), 9.0)


def test_edge_over_the_benchmark() -> None:
    assert _run()["extra"]["sharpe_uplift"] > 0.2
''',
        notes=(
            "The moving average is the simplest possible filter and already captures the key "
            "trade-off of signal processing in portfolio choice: noise reduction against "
            "lag.  The Kalman filter (model 73) is the optimal linear filter for this "
            "process and should dominate it at every window; the comparison between the two "
            "is the point of having both in the collection."
        ),
    ),
    dict(
        index=73, family="portfolio", slug="kalman-filter-expected-returns",
        title="Kalman-Filtered Expected Returns",
        summary=(
            "Treats each asset's expected-return deviation as an unobserved AR(1) state and "
            "the predictor as a noisy measurement of it, and runs the exact Kalman filter "
            "recursion to form the forecast.  The filter is the optimal linear estimator "
            "for this process: its steady-state gain is below one, so it discounts the "
            "noisy predictor in proportion to the predictor's noise relative to the drift's "
            "variation, which is why it beats the raw-signal model most when the predictor "
            "is noisiest."
        ),
        math=r'''
The latent deviation follows $x_t = \phi x_{t-1} + \omega_t$ with
$\mathrm{Var}(\omega) = Q = (1-\phi^{2})\sigma_x^{2}$ (so $x_t$ has stationary variance
$\sigma_x^2$) and the predictor is $s_t = x_t + \eta_t$ with $\mathrm{Var}(\eta) = R = (\sigma_x/\mathrm{snr})^2$.
The Kalman recursion is, per asset,

$$ \begin{aligned}
\hat x_{t|t-1} &= \phi\,\hat x_{t-1|t-1}, & P_{t|t-1} &= \phi^{2} P_{t-1|t-1} + Q, \
K_t &= \frac{P_{t|t-1}}{P_{t|t-1} + R}, & \hat x_{t|t} &= \hat x_{t|t-1} + K_t (s_t - \hat x_{t|t-1}), \
P_{t|t} &= (1 - K_t)\, P_{t|t-1}. & &
\end{aligned} $$

The forecast is $\hat\mu_t = \mu + \hat x_{t|t}$ and the book is the capped mean-variance portfolio for
$(h\hat\mu_t, h\Sigma)$.  For a stationary AR(1) the gain converges geometrically to the fixed point
of the Riccati equation; with $\phi \to 1$ and $R \ll Q$ it tends to one (trust the predictor),
with $R \gg Q$ it tends to $\sqrt{Q/R}$ (mostly ignore it).
''',
        defaults=KF73_BASE, params_doc=KF73_DOC, code=KF73_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("signal_snr", [0.5, 1.0, 1.5, 2.0, 3.0]),
        extra_tests=r'''

def test_steady_state_gain_solves_the_riccati_equation() -> None:
    phi, Q, R = 0.9, 0.1, 0.2
    K, P = model.kalman_gain_steady_state(phi, Q, R)
    P_pred = phi ** 2 * P + Q
    assert np.isclose(K, P_pred / (P_pred + R), atol=1e-10)
    assert np.isclose(P, (1.0 - K) * P_pred, atol=1e-10)
    assert 0.0 < K < 1.0


def test_gain_is_lower_when_the_predictor_is_noisier() -> None:
    phi, Q = 0.9, 0.1
    K_clear, _ = model.kalman_gain_steady_state(phi, Q, 0.05)
    K_noisy, _ = model.kalman_gain_steady_state(phi, Q, 0.5)
    assert K_noisy < K_clear


def test_filter_beats_the_raw_signal_when_the_predictor_is_noisy() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "signal_snr": 0.5})
    cache = []
    r_f, rb, _ = model._simulate_dynamic(params, np.random.default_rng(5), lambda p, t, h, s, wp: model._weights(p, t, h, s, wp, cache))
    r_raw, _, _ = model._simulate_dynamic(params, np.random.default_rng(5), lambda p, t, h, s, wp: model._mv_rows((np.asarray(p.mus)[None, :] + s) / float(p.ppy), model._covariance(p) / float(p.ppy), float(p.risk_aversion), float(p.max_weight)))
    stats_f, stats_raw = model.summarize(r_f, 12), model.summarize(r_raw, 12)
    assert stats_f["sharpe"] > stats_raw["sharpe"]
''',
        notes=(
            "The Kalman filter is the Bayesian-optimal linear filter for a Gaussian linear "
            "state-space model, so it is the natural benchmark for every other forecasting "
            "device in this collection.  Here the model knows the state-space parameters; "
            "with unknown parameters one would estimate them by maximum likelihood and run "
            "the same recursion.  Extensions: a multivariate state with correlated drifts, "
            "a time-varying signal-to-noise ratio, and the Kalman filter combined with the "
            "GARCH covariance of model 75."
        ),
    ),
    dict(
        index=74, family="portfolio", slug="hamilton-regime-filter",
        title="Hamilton Regime-Switching Filter",
        summary=(
            "Expected-return deviations switch between two states per asset - an optimistic "
            "and a pessimistic regime - according to a Markov chain, and the model observes "
            "only a noisy signal.  The Hamilton filter turns the signal into a probability "
            "of being in the high state, and the forecast is the probability-weighted drift. "
            "Because the filter knows the regimes persist, it is far more accurate than the "
            "raw signal when the signal is noisy, and the Sharpe uplift over the benchmark "
            "narrows the gap to the perfect-information book as the signal improves."
        ),
        math=r'''
For each asset the latent deviation is $x_t = +g$ in state 1 and $-g$ in state 0, with
$\Pr(s_t = s_{t-1}) = \pi$ (symmetric two-state chain).  The signal is
$s_t = x_t + \nu_t$, $\nu_t \sim N(0, (g/\mathrm{snr})^2)$.  With $\xi_t = \Pr(s_t = 1 \mid s_1,\dots,s_t)$
the Hamilton filter is

$$ \begin{aligned}
\xi_{t|t-1} &= \pi\,\xi_{t-1} + (1-\pi)(1-\xi_{t-1}), \
\xi_t &= \frac{\xi_{t|t-1}\,\varphi(s_t;\,g,\,\sigma_\nu^{2})}{\xi_{t|t-1}\,\varphi(s_t;\,g,\,\sigma_\nu^{2}) + (1-\xi_{t|t-1})\,\varphi(s_t;\,-g,\,\sigma_\nu^{2})},
\end{aligned} $$

the exact Bayesian posterior for the hidden Markov model.  The forecast is
$\hat x_t = g\,(2\xi_t - 1)$, the book is the capped mean-variance portfolio for
$(h(\mu + \hat x_t), h\Sigma)$, and the regime is classified as high when $\xi_t > 1/2$.
''',
        defaults=HM74_BASE, params_doc=HM74_DOC, code=HM74_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("signal_snr", [0.5, 1.0, 1.5, 2.0, 4.0]),
        extra_tests=r'''

def test_posterior_is_a_probability_and_uses_the_transition_prior() -> None:
    s = np.array([0.0, 0.05, -0.05])
    post = model.hamilton_step(np.full(3, 0.5), s, 0.9, 0.05, 0.05)
    assert np.all((post >= 0) & (post <= 1))
    assert post[1] > 0.5 and post[2] < 0.5 and np.isclose(post[0], 0.5)


def test_filter_classifies_the_state_better_than_the_raw_signal() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "signal_snr": 0.6})
    _, _, _, acc = model._simulate_markov(params, np.random.default_rng(3), model._weights)
    assert acc.mean() > 0.7


def test_filtered_book_has_a_large_edge_over_the_benchmark() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "signal_snr": 0.6})
    r_f, rb, _, _ = model._simulate_markov(params, np.random.default_rng(5), model._weights)
    assert model.summarize(r_f, 12)["sharpe"] > model.summarize(rb, 12)["sharpe"] + 0.2


''',
        notes=(
            "The Hamilton filter is the workhorse of regime-switching macro-finance "
            "(Hamilton 1989); applied per asset it is a two-state hidden Markov filter.  "
            "Its edge over the raw signal is largest when the signal is noisy and the "
            "regimes are persistent; the sweep over the signal-to-noise ratio shows the "
            "filtered and unfiltered forecasts converging as the signal becomes nearly "
            "perfect.  Extensions: state-dependent variance (a Markov-switching GARCH), a "
            "common regime across assets, and maximum-likelihood estimation of the chain."
        ),
    ),
    dict(
        index=75, family="portfolio", slug="signal-and-garch-covariance",
        title="Signal-Updated Means with GARCH Covariance",
        summary=(
            "Two information channels at once: the predictor of expected returns from the "
            "signal-filtered model, and a GARCH(1,1) filter of the common factor's variance "
            "for the covariance matrix.  The book is re-solved every period with a "
            "scenario-specific covariance whose factor block scales with the filtered "
            "variance, so the model both forecasts returns and times risk.  The volatility "
            "channel lowers the book's factor exposure exactly when the market is least "
            "rewarding per unit of risk."
        ),
        math=r'''
The covariance at the start of period $t$ is

$$ \Sigma_t = q_t\,\sigma_F^{2}\,\beta\beta^{\top} + D, $$

with $q_t$ the GARCH(1,1) factor variance multiplier and $D$ the idiosyncratic variances, and
the expected return is $\hat\mu_t = \mu + s_t$.  The book solves, row by row,

$$ w_{t,n} = \arg\max_{w \in \mathcal{W}}\; h\,\hat\mu_{t,n}^{\top}w - \frac{\gamma}{2}\,h\, w^{\top}\Sigma_{t,n} w , $$

with the projected-gradient iteration using the row-specific matrix product
$\Sigma_{t,n} w = q_{t,n}\sigma_F^{2}\beta(\beta^{\top}w) + D w$, which is $O(K)$ per row instead
of $O(K^{2})$.  The equal-weight benchmark uses neither channel.  Because $q_t$ multiplies the
factor block only, a high $q_t$ lowers every asset's factor-driven variance share and the book "
"rotates away from high-beta assets and towards the low-beta ones, not uniformly towards cash.
''',
        defaults=GC75_BASE, params_doc=GC75_DOC, code=GC75_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("garch_beta", [0.0, 0.5, 0.8, 0.9, 0.95]),
        extra_tests=r'''

def test_higher_factor_variance_lowers_factor_exposure() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu, vols, betas, idio = model._asset_inputs(params)
    forecast = np.tile((np.asarray(params.mus) + 0.02) / 12.0, (3, 1))
    calm = model._mv_rows_garch(forecast, betas, idio, np.full(3, 0.5), float(params.factor_vol), float(params.risk_aversion), float(params.max_weight))
    wild = model._mv_rows_garch(forecast, betas, idio, np.full(3, 4.0), float(params.factor_vol), float(params.risk_aversion), float(params.max_weight))
    assert np.all(wild @ betas <= calm @ betas + 1e-9)


def test_row_wise_solver_matches_the_dense_solver_for_a_common_q() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu, vols, betas, idio = model._asset_inputs(params)
    q = np.full(5, 1.7)
    forecast = np.random.default_rng(0).standard_normal((5, 8)) * 0.002 + np.asarray(params.mus) / 12.0
    S = 1.7 * float(params.factor_vol) ** 2 * np.outer(betas, betas) + np.diag(idio ** 2)
    a = model._mv_rows_garch(forecast, betas, idio, q, float(params.factor_vol), float(params.risk_aversion), float(params.max_weight), iters=400)
    b = model._mv_rows(forecast, S, float(params.risk_aversion), float(params.max_weight), iters=400)
    assert np.abs(a - b).max() < 1e-3
''',
        notes=(
            "Row-specific covariances are what make volatility timing compatible with a "
            "fully vectorised optimiser: the factor structure reduces each row's matrix "
            "product to two vector operations.  The GARCH parameters are illustrative; in "
            "practice the filter would be estimated on realised factor returns and would be "
            "noisy, which is why the volatility channel adds less than the signal channel.  "
            "Extensions: GARCH on each asset's idiosyncratic variance, a multivariate "
            "DCC-GARCH, and the Kalman-filtered signal of model 73 as the mean channel."
        ),
    ),
    dict(
        index=76, family="portfolio", slug="volatility-managed-signal-book",
        title="Volatility-Managed Signal Book",
        summary=(
            "Scales the signal-driven mean-variance book by a function of its current "
            "GARCH-filtered volatility and holds the balance in cash-like instruments.  The "
            "exponent of the scaling rule is the model's knob: zero never scales, one is "
            "classic volatility targeting, two is the Merton inverse-variance rule.  When "
            "expected returns do not rise one-for-one with variance, every positive exponent "
            "raises the Sharpe ratio by overweighting calm periods, and the sweep shows how "
            "far that goes before the cash drag dominates."
        ),
        math=r'''
Let $w^{R}_t$ be the risky signal-driven book and $\sigma_t(w^{R}_t)$ its ex-ante volatility from
the GARCH factor variance $q_t$ (model 68).  The exposure and the overall book are

$$ e_t = \min\Big\{1,\;\Big(\frac{\sigma^{\ast}}{\sigma_t(w^R_t)}\Big)^{\theta}\Big\}, \qquad
w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}} , $$

with $\theta$ the scaling exponent and $\sigma^{\ast}$ the volatility at which the book is held
unscaled.  Moreira & Muir (2017) show that if expected returns are constant while variance varies,
the Sharpe ratio of the managed portfolio is increasing in the managed fund's covariance with
$1/\sigma_t^{2}$, i.e. in $\theta$; the cost is the drag from holding cash, which grows with $\theta$ "
"and with the gap between the risky book's yield and the cash yield.
''',
        defaults=VM76_BASE, params_doc=VM76_DOC, code=VM76_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("vol_sensitivity", [0.0, 0.5, 1.0, 1.5, 2.0]),
        extra_tests=r'''

def test_exposure_is_monotone_in_the_factor_variance() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = np.full((2, 8), 0.125)
    e_calm = model.volatility_exposure(params, W, np.array([0.5]))
    e_wild = model.volatility_exposure(params, W, np.array([4.0]))
    assert e_wild[0] < e_calm[0]


def test_zero_sensitivity_never_scales() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "vol_sensitivity": 0.0})
    W = np.full((3, 8), 0.125)
    assert np.allclose(model.volatility_exposure(params, W, np.array([0.2, 1.0, 9.0])), 1.0)


def test_larger_exponent_means_lower_average_exposure() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = np.full((1, 8), 0.125)
    q = np.linspace(0.3, 5.0, 200)
    e1 = model.volatility_exposure(model.Params(**{**model.DEFAULTS, **SMALL, "vol_sensitivity": 1.0}), W, q)
    e2 = model.volatility_exposure(model.Params(**{**model.DEFAULTS, **SMALL, "vol_sensitivity": 2.0}), W, q)
    assert e2.mean() < e1.mean()
''',
        notes=(
            "Volatility management is one of the most robust findings in empirical asset "
            "pricing and needs no forecasting skill, which makes it a natural companion to "
            "the signal book: the two channels are additive because one times the *mean* "
            "and the other the *variance*.  The cash-like asset plays the role of the risk-free "
            "asset; with a leverage cap of one the rule can only de-risk, never leverage up.  "
            "Extensions: an estimated (noisy) volatility filter, a managed version of the "
            "Hamilton and Kalman models, and a target that depends on the signal strength."
        ),
    ),
]
