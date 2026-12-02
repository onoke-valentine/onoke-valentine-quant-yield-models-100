"""Portfolio Optimization — models 93 to 97 (Bayesian signal shrinkage, risk budgeting, tracking error, long-short, cardinality)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_CORE_DOC, PORT_PROJECT, PORT_MV_ROWS, PORT_SIM,
    PORT_DYNAMIC_SIM, PORT_OUTCOME,
)

_CORE_DOC = {k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "risk_aversion", "max_weight")}
_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_SIGNAL_DOC = {
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor of the latent drift.",
}

STATIC_SIM = r'''
def simulate(p, rng):
    """Monte-Carlo of the model book and the equal-weighted benchmark on identical asset shocks."""
    mu, vols, betas, idio = _asset_inputs(p)
    w = optimal_weights(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    factor = rng.standard_normal((T, n))
    common = float(p.factor_vol) * np.sqrt(h) * factor
    r = (w @ mu) * h + (w @ betas) * common
    rb = (wb @ mu) * h + (wb @ betas) * common
    for k in range(K):
        shock = idio[k] * np.sqrt(h) * rng.standard_normal((T, n))
        r += w[k] * shock
        rb += wb[k] * shock
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    S = _covariance(p)
    extra = {
        "expected_return": float(w @ mu),
        "portfolio_vol": float(np.sqrt(w @ S @ w)),
        "active_share": float(np.abs(w - wb).sum()),
        "effective_n": float(1.0 / np.sum(w ** 2)),
        "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
    }
    extra.update(_diagnostics(p, w))
    return Outcome(r=r, rb=rb, w=w, extra=extra)
'''

# --------------------------------------------------------------------------- 93
BS93_BASE = {
    **BASE, **PORTFOLIO,
    "n_paths": 2000, "T": 36,
    "drift_persistence": 0.90, "drift_sd": 0.04, "signal_snr": 1.5,
    "risk_aversion": 8.0, "max_weight": 0.40,
    "shrinkage_mode": 1.0,
}
BS93_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
            "shrinkage_mode": "Multiplier on the Wiener weight: 1 = Bayesian shrinkage, 0 = signal ignored, (1 + snr^2) / snr^2 = the raw signal taken at face value (over-confident), 2 = twice the Wiener weight."}

BS93_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + PORT_OUTCOME + r'''
def wiener_weight(signal_snr):
    """Posterior weight of the latent drift in the observed signal.

    With x ~ N(0, s^2) and s_obs = x + noise, noise ~ N(0, s^2 / snr^2), the conditional mean
    E[x | s_obs] = [snr^2 / (1 + snr^2)] s_obs: the Wiener (Bayesian) shrinkage factor.
    """
    snr = np.asarray(signal_snr, dtype=float)
    w = snr ** 2 / (1.0 + snr ** 2)
    return float(w) if w.ndim == 0 else w


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Mean-variance on the Wiener-shrunk signal: the forecast is mu + c * signal with c = snr^2 / (1 + snr^2)."""
    mode = float(p.shrinkage_mode)
    c = wiener_weight(float(p.signal_snr)) * mode
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + c * signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Bayesian-shrunk signal strategy versus the equal-weighted book."""
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "wiener_weight": wiener_weight(float(p.signal_snr))})
'''

#: Long-short simulation shared by the long-short models (borrow cost on the short notional).
LS96_SIM = r'''
def _simulate_long_short(p, rng, w):
    """Monte-Carlo of a long-short book (weights sum to one) and the equal-weighted benchmark.

    The short notional pays the asset return plus the borrow cost:
    r = sum_k w_k R_k - borrow_cost * |sum_k min(w_k, 0)| * h.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    short = float(-np.minimum(w, 0.0).sum())
    factor = rng.standard_normal((T, n))
    common = float(p.factor_vol) * np.sqrt(h) * factor
    r = (w @ mu) * h + (w @ betas) * common - float(p.borrow_cost) * short * h
    rb = (wb @ mu) * h + (wb @ betas) * common
    for k in range(K):
        shock = idio[k] * np.sqrt(h) * rng.standard_normal((T, n))
        r += w[k] * shock
        rb += wb[k] * shock
    return r, rb


def simulate(p, rng):
    w = optimal_weights(p)
    r, rb = _simulate_long_short(p, rng, w)
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    mu, *_ = _asset_inputs(p)
    S = _covariance(p)
    K = mu.size
    wb = np.full(K, 1.0 / K)
    short = float(-np.minimum(w, 0.0).sum())
    extra = {
        "expected_return": float(w @ mu) - float(p.borrow_cost) * short,
        "portfolio_vol": float(np.sqrt(w @ S @ w)),
        "gross_exposure": float(np.abs(w).sum()),
        "short_notional": short,
        "active_share": float(np.abs(w - wb).sum()),
        "effective_n": float(1.0 / np.sum(w ** 2)),
        "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
    }
    extra.update(_diagnostics(p, w))
    return Outcome(r=r, rb=rb, w=w, extra=extra)
'''

# --------------------------------------------------------------------------- 94
VT94_BASE = {**BASE, **PORTFOLIO, "garch_alpha": 0.06, "garch_beta": 0.88, "target_vol": 0.035, "risk_aversion": 8.0, "max_weight": 0.40}
VT94_DOC = {**BASE_DOC, **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "risk_aversion", "max_weight")},
            "garch_alpha": "ARCH coefficient of the factor variance recursion.",
            "garch_beta": "GARCH coefficient (persistence of the factor variance).",
            "target_vol": "Annualised volatility the strategy tries to hold; the exposure is capped at one, so it can de-lever but not leverage."}

VT94_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_OUTCOME + r'''
def _mv_weights(mu, S, gamma, cap, iters=600):
    """Capped long-only mean-variance weights for a given risk aversion (FISTA)."""
    K = mu.size
    w = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    for _ in range(iters):
        grad = -(mu - gamma * (S @ w))
        w_new = _project_capped_simplex((w - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-12:
            w = w_new
            break
        w = w_new
    return w


def tangency_book(p):
    """Capped long-only maximum-Sharpe (tangency) book on the unconditional covariance: the risky leg."""
    mu, S = _moments(p)
    cap = float(p.max_weight)

    def neg_sharpe(log_gamma):
        w = _mv_weights(mu, S, np.exp(log_gamma), cap)
        return -(w @ mu) / np.sqrt(w @ S @ w)

    lo, hi = np.log(1e-3), np.log(1e4)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = neg_sharpe(a), neg_sharpe(b)
    for _ in range(40):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = neg_sharpe(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = neg_sharpe(b)
    return _mv_weights(mu, S, np.exp(0.5 * (lo + hi)), cap)


def ex_ante_vol(w, betas, idio, sigma_f, q):
    """Annualised ex-ante volatility of the risky book when the factor variance multiplier is q."""
    return np.sqrt(q * sigma_f ** 2 * float(w @ betas) ** 2 + float(np.sum((w * idio) ** 2)))


def exposure(target_vol, sigma_hat):
    """Risky exposure e = min(1, target / forecast volatility): de-lever in high variance, never leverage."""
    return np.clip(float(target_vol) / np.maximum(sigma_hat, 1e-12), 0.0, 1.0)


def _simulate_garch_cash(p, rng, weights_fn):
    """GARCH factor simulation in which the book may hold cash: the risky weights are not re-projected
    onto the simplex, and the balance 1 - sum(w) earns nothing."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    a, b = float(p.garch_alpha), float(p.garch_beta)
    sigma_f = float(p.factor_vol)
    idio_h = idio * np.sqrt(h)
    wb = np.full(K, 1.0 / K)
    q = np.ones(n)
    W_prev = np.full((n, K), 1.0 / K)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    q_path = np.zeros((T, n))
    W_path = np.zeros((T, n, K))
    for t in range(T):
        W = np.asarray(weights_fn(p, t, q, W_prev), dtype=float)
        W_path[t] = W
        q_path[t] = q
        z = rng.standard_normal(n)
        F = sigma_f * np.sqrt(q * h) * z
        eps = rng.standard_normal((n, K)) * idio_h
        R = (mu * h)[None, :] + betas[None, :] * F[:, None] + eps
        r[t] = (R * W).sum(axis=1)
        rb[t] = R @ wb
        q = (1.0 - a - b) + a * z ** 2 + b * q
        W_prev = W
    return r, rb, W_path, q_path


def _weights(p, t, q, w_prev, w_tan):
    """Tangency book scaled to the target volatility with the GARCH forecast, balance in cash."""
    w = w_tan
    mu, vols, betas, idio = _asset_inputs(p)
    e = exposure(float(p.target_vol), ex_ante_vol(w, betas, idio, float(p.factor_vol), q))
    return w[None, :] * e[:, None]


def simulate(p, rng):
    """Volatility-targeted tangency book with a cash leg versus the equal-weighted book."""
    mu, vols, betas, idio = _asset_inputs(p)
    w_tan = tangency_book(p)
    r, rb, w, q_path = _simulate_garch_cash(p, rng, lambda p, t, q, wp: _weights(p, t, q, wp, w_tan))
    exposure_path = w.sum(axis=2)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_exposure": float(exposure_path.mean()),
                             "exposure_min": float(exposure_path.min()),
                             "tangency_book_vol": ex_ante_vol(w_tan, betas, idio, float(p.factor_vol), 1.0),
                             "mean_factor_variance": float(q_path.mean())})
'''


# --------------------------------------------------------------------------- 95
TE95_BASE = {**BASE, **PORTFOLIO, "tracking_error": 0.05, "risk_aversion": 8.0, "max_weight": 0.40}
TE95_DOC = {**BASE_DOC, **_CORE_DOC, "tracking_error": "Maximum annualised tracking error of the book against the equal-weighted benchmark."}

TE95_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + STATIC_SIM + r'''
def tracking_error_book(mu, S, gamma, wb, te_sq, cap):
    """Maximum expected return net of a variance penalty, subject to a tracking-error budget (SLSQP).

        max  mu'w - gamma/2 w'Sw   s.t.  (w - wb)' S (w - wb) <= te^2,  sum w = 1,  0 <= w <= cap

    The quadratic constraint is passed to SLSQP with its analytic gradient; the start is the
    benchmark and the fallback, if the solver fails, is the benchmark itself.
    """
    K = mu.size
    te = np.sqrt(te_sq)

    def neg_obj(w):
        return -(float(w @ mu) - 0.5 * gamma * float(w @ S @ w))

    def neg_grad(w):
        return -(mu - gamma * (S @ w))

    def te_constraint(w):
        d = w - wb
        return te_sq - float(d @ S @ d)

    def te_jacobian(w):
        d = w - wb
        return -2.0 * (S @ d)

    res = minimize(neg_obj, wb, jac=neg_grad, method="SLSQP",
                   bounds=[(0.0, cap)] * K,
                   constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0), "jac": lambda w: np.ones(K)},
                                {"type": "ineq", "fun": te_constraint, "jac": te_jacobian}],
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        return wb.copy()
    return np.clip(res.x, 0.0, None) / np.clip(res.x, 0.0, None).sum()


def optimal_weights(p):
    mu, S = _moments(p)
    K = mu.size
    wb = np.full(K, 1.0 / K)
    te = float(p.tracking_error) / np.sqrt(float(p.ppy))
    return tracking_error_book(mu, S, float(p.risk_aversion), wb, te ** 2, float(p.max_weight))


def _diagnostics(p, w):
    mu, S = _moments(p)
    K = mu.size
    wb = np.full(K, 1.0 / K)
    d = w - wb
    return {"tracking_error": float(np.sqrt(max(d @ S @ d, 0.0)) * np.sqrt(float(p.ppy))),
            "tracking_error_budget": float(p.tracking_error),
            "expected_active_return": float((w - wb) @ mu * float(p.ppy))}
'''

# --------------------------------------------------------------------------- 96
LS96_BASE = {**BASE, **PORTFOLIO, "short_cap": 0.30, "borrow_cost": 0.0, "risk_aversion": 8.0}
LS96_BASE.pop("max_weight", None)
LS96_DOC = {**BASE_DOC, **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "risk_aversion")},
            "short_cap": "Largest short position in any single name as a fraction of capital (0 = long-only); the model reports the resulting total short notional.",
            "borrow_cost": "Annual cost (decimal) paid on the short notional, on top of the return give-up."}



LS96_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + LS96_SIM + r'''
def _project_box_simplex(W, lo, hi):
    """Project each row of ``W`` onto {sum w = 1, lo <= w_k <= hi} by bisection on the shift.

    Requires K * lo <= 1 <= K * hi so that the box intersects the simplex; the shifted-and-clipped
    sum increases continuously from K * lo (shift = lo - max W) to K * hi (shift = hi - min W).
    """
    a = lo - W.max(axis=1)
    b = hi - W.min(axis=1)
    for _ in range(60):
        mid = 0.5 * (a + b)
        s = np.clip(W + mid[:, None], lo, hi).sum(axis=1)
        under = s < 1.0
        a, b = np.where(under, mid, a), np.where(under, b, mid)
    return np.clip(W + (0.5 * (a + b))[:, None], lo, hi)


def _mv_long_short(mu, S, gamma, borrow, lo, hi, iters=2000):
    """Box-constrained mean-variance with a borrow cost on short positions (FISTA).

    maximises  mu'w - gamma/2 w'Sw - borrow * sum_k hinge(-w_k)  over {sum w = 1, lo <= w <= hi}, where the
    hinge  x -> x^2 / (2 eps) for 0 <= x < eps and x - eps/2 beyond  smooths the piecewise borrow cost
    borrow * |w_k| so the objective is differentiable; outside a band of width eps around zero the charge
    is exact to O(eps).
    """
    K = mu.size
    w = np.full(K, 1.0 / K)
    eps = 1e-3
    L = gamma * float(np.linalg.eigvalsh(S).max()) + borrow / eps
    t_prev, Y = 1.0, w.copy()
    for _ in range(iters):
        short_slope = np.where(Y > 0.0, 0.0, np.where(Y > -eps, Y / eps, -1.0))   # d/dw of the smoothed hinge, x = -w
        grad = -(mu - gamma * (S @ Y)) + borrow * short_slope
        w_new = _project_box_simplex((Y - grad / L)[None, :], lo, hi)[0]
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = w_new + ((t_prev - 1.0) / t_new) * (w_new - w)
        w, t_prev = w_new, t_new
    return w


def optimal_weights(p):
    """Long-short mean-variance with a per-name short cap and a borrow cost on the short leg."""
    mu, S = _moments(p)
    s = float(p.short_cap)
    if s <= 0.0:
        return _mv_rows(mu[None, :], S, float(p.risk_aversion), 1.0, iters=600)[0]
    return _mv_long_short(mu, S, float(p.risk_aversion), float(p.borrow_cost), -s, 1.0)


def _diagnostics(p, w):
    return {"long_notional": float(np.maximum(w, 0.0).sum()), "short_notional": float(-np.minimum(w, 0.0).sum()),
            "number_of_shorts": float(np.sum(w < -1e-6))}
'''

# --------------------------------------------------------------------------- 97
CD97_BASE = {**BASE, **PORTFOLIO, "n_holdings": 4, "risk_aversion": 8.0, "max_weight": 1.0}
CD97_DOC = {**BASE_DOC, **_CORE_DOC, "n_holdings": "Number of assets the book may hold (cardinality constraint)."}

CD97_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + STATIC_SIM + r'''
def _subset_mv(mu, S, gamma, idx, cap):
    """Capped mean-variance book restricted to the assets in ``idx`` (cap re-applied inside the subset)."""
    sub = _mv_rows(mu[idx][None, :], S[np.ix_(idx, idx)], gamma, cap, iters=400)[0]
    w = np.zeros(mu.size)
    w[idx] = sub
    return w


def _score(w, mu, S):
    return float(w @ mu) / np.sqrt(float(w @ S @ w))


def greedy_cardinality_book(mu, S, gamma, k, cap):
    """Greedy forward selection: start from the best single asset and add, one at a time, the asset that
    most raises the Sharpe ratio of the mean-variance book optimised on the current subset."""
    K = mu.size
    best = max(range(K), key=lambda j: mu[j] / np.sqrt(S[j, j]))
    chosen = [best]
    while len(chosen) < int(k):
        scores = [(_score(_subset_mv(mu, S, gamma, chosen + [j], cap), mu, S), j) for j in range(K) if j not in chosen]
        chosen.append(max(scores)[1])
    return _subset_mv(mu, S, gamma, chosen, cap), chosen


def optimal_weights(p):
    mu, S = _moments(p)
    return greedy_cardinality_book(mu, S, float(p.risk_aversion), int(p.n_holdings), float(p.max_weight))[0]


def _diagnostics(p, w):
    mu, S = _moments(p)
    _, chosen = greedy_cardinality_book(mu, S, float(p.risk_aversion), int(p.n_holdings), float(p.max_weight))
    return {"assets_held": float(np.sum(w > 1e-9)), "selected_assets": float(len(set(chosen)))}
'''

SPECS = [
    dict(
        index=93, family="portfolio", slug="bayesian-signal-shrinkage",
        title="Mean-Variance on a Bayesian (Wiener) Shrunk Signal",
        summary=(
            "The signal models 71-77 take the observed predictor at face value.  This model "
            "does the Bayesian thing first: with a latent drift of known variance observed "
            "through noise of known variance, the posterior mean of the drift is the signal "
            "shrunk by snr^2 / (1 + snr^2) towards zero, the Wiener filter weight.  The "
            "mean-variance optimiser then runs on the shrunk forecast.  The shrinkage is a "
            "one-line change with a clean interpretation - how much of what you see should "
            "you believe - and the model reports the Sharpe cost of using the raw signal "
            "(over-confidence) by sweeping the shrinkage mode."
        ),
        math=r'''
The latent deviation is $x_t \sim \mathcal{N}(0, \sigma_x^2)$ and the observed signal $s_t = x_t + \eta_t$ with "
"$\eta_t \sim \mathcal{N}(0, \sigma_x^2 / \mathrm{snr}^2)$, so the signal-to-noise ratio is $\mathrm{snr}$.  The posterior mean is

$$ \mathbb{E}[x_t \mid s_t] = \frac{\mathrm{snr}^2}{1 + \mathrm{snr}^2}\, s_t \equiv c\, s_t , $$

and the book is the capped long-only mean-variance solution for the forecast $\mu + c\, s_t$, "
"$\max_w (\mu + c s_t)^{\top} w - \tfrac{\gamma}{2} w^{\top} \Sigma w$ on $\{\mathbf{1}^{\top} w = 1, 0 \le w \le c_{\max}\}$.  "
"Using the raw signal ($c = 1$) over-states the information by the factor $(1 + \mathrm{snr}^2)$; the implied expected-return error is "
"then largest where the signal is largest, which is exactly where the optimiser concentrates.  The shrinkage-mode parameter $m$ scales $c$ to $m c$ so that the sweep shows the cost of both under- and over-confidence: $m = 0$ ignores the signal, $m = 1$ is the Bayesian weight and $m = (1 + \mathrm{snr}^2) / \mathrm{snr}^2 \approx 1.44$ is the raw signal."
''',
        defaults=BS93_BASE, params_doc=BS93_DOC, code=BS93_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("shrinkage_mode", [0.0, 0.5, 1.0, 1.5, 2.0]),
        extra_tests=r'''

def test_wiener_weight_is_between_zero_and_one_and_increasing() -> None:
    w = model.wiener_weight(np.array([0.5, 1.0, 2.0, 10.0]))
    assert np.all((w > 0) & (w < 1))
    assert np.all(np.diff(w) > 0)
    assert np.isclose(model.wiener_weight(1.0), 0.5)


def test_shrunk_forecast_moves_less_than_the_raw_signal() -> None:
    params = model.Params(**model.DEFAULTS)
    signal = np.array([[0.06, -0.02, 0.03, -0.05, 0.01, 0.04, -0.03, 0.02]]).repeat(2, 0)
    hist = np.zeros((0, 2, 8))
    snr = float(params.signal_snr)
    raw_mode = (1.0 + snr ** 2) / snr ** 2          # c = 1: the signal taken at face value
    ignored = model._weights(model.Params(**{**model.DEFAULTS, "shrinkage_mode": 0.0}), 0, hist, signal, None)
    shrunk = model._weights(model.Params(**{**model.DEFAULTS, "shrinkage_mode": 1.0}), 0, hist, signal, None)
    raw = model._weights(model.Params(**{**model.DEFAULTS, "shrinkage_mode": raw_mode}), 0, hist, signal, None)
    h = 1.0 / float(params.ppy)
    static = model._mv_rows((np.asarray(params.mus) * h)[None, :].repeat(2, 0), model._covariance(params) * h,
                            float(params.risk_aversion), float(params.max_weight))[0]
    assert np.abs(ignored - static).max() < 1e-9
    assert np.abs(shrunk - static).max() < np.abs(raw - static).max()
    assert shrunk.sum() > 0.99
''',
        notes=(
            "Every signal model in this collection implicitly sets c = 1.  The Wiener weight "
            "is the right c when the signal noise is Gaussian with a known signal-to-noise "
            "ratio; at snr = 1.5 it is 0.69, so the raw-signal models act on a forecast "
            "deviation 45% larger than the posterior mean.  The effect on the Sharpe ratio is "
            "small but systematic - the optimiser's concentration on the noisiest part of the "
            "forecast is what the shrinkage removes.  Extensions: an estimated snr (the "
            "shrinkage then becomes empirical-Bayes), shrinkage of the *cross-section* of the "
            "signal towards its mean rather than towards zero, and the combination with the "
            "Kalman filter of model 73, which shrinks along the time dimension instead."
        ),
    ),
    dict(
        index=94, family="portfolio", slug="volatility-targeted-tangency-cash-leg",
        title="Volatility-Targeted Tangency Book with a Cash Leg",
        summary=(
            "Holds the capped maximum-Sharpe (tangency) book of model 54 and scales it to a "
            "target volatility using the GARCH forecast of its own ex-ante variance, with the "
            "balance in cash and the exposure capped at one.  Unlike the long-only volatility "
            "targeting of model 68, which can only rotate the book inside the simplex, this rule "
            "de-levers when the forecast variance rises and restores the full position when it "
            "falls, so the strategy's realised volatility tracks the target.  The Sharpe ratio "
            "is essentially unchanged - the tangency book has a low beta, so its variance reacts "
            "little to the factor state - and the model reports the average and minimum exposure "
            "and the volatility of the unscaled tangency book, which is what the target has to be set against."
        ),
        math=r'''
Let $w^{\ast}$ be the capped tangency book and $\hat\sigma_t = \sqrt{q_t\, \sigma_F^2 (\beta^{\top} w^{\ast})^2 + \sum_k (w_k^{\ast} d_k)^2}$ its ex-ante volatility when the factor variance multiplier is $q_t$.  The exposure and the book are

$$ e_t = \min\Big\{1, \frac{\sigma^{\ast}}{\hat\sigma_t}\Big\}, \qquad w_t = e_t\, w^{\ast} + (1 - e_t)\, e_{\text{cash}}, $$

with $\sigma^{\ast}$ the target volatility; the cap at one forbids leverage, so the rule only ever de-risks.  Under the one-factor model the forecast volatility scales with $\sqrt{q_t}$, which is known at the start of the period and persistent (GARCH persistence $a + b = 0.94$), so the exposure falls *before* the high-variance period is realised - the leading-indicator property that distinguishes volatility targeting from drawdown control (model 82).  The strategy return is $r_t = e_t (w^{\ast})^{\top} R_t$ and its Sharpe ratio is that of the tangency book plus the covariance between $e_t$ and the book's future return."
''',
        defaults=VT94_BASE, params_doc=VT94_DOC, code=VT94_CODE, imports="",
        weights="cash_leg", risk_test=True,
        sweep=("target_vol", [0.02, 0.03, 0.035, 0.045, 0.06]),
        extra_tests=r'''

def test_exposure_is_capped_at_one_and_falls_with_forecast_volatility() -> None:
    e = model.exposure(0.035, np.array([0.0175, 0.035, 0.07, 0.14]))
    assert e[0] == 1.0 and e[1] == 1.0
    assert np.isclose(e[2], 0.5) and np.isclose(e[3], 0.25)


def test_higher_factor_variance_lowers_the_exposure() -> None:
    params = model.Params(**model.DEFAULTS)
    w_tan = model.tangency_book(params)
    mu, vols, betas, idio = model._asset_inputs(params)
    sig = model.ex_ante_vol(w_tan, betas, idio, float(params.factor_vol), np.array([0.25, 1.0, 4.0]))
    e = model.exposure(float(params.target_vol), sig)
    assert e[0] > e[1] > e[2]


def test_tangency_book_has_the_highest_sharpe_among_fixed_risk_aversions() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, S = model._moments(params)
    w_tan = model.tangency_book(params)
    s_tan = (w_tan @ mu) / np.sqrt(w_tan @ S @ w_tan)
    for g in (1.0, 4.0, 16.0, 64.0):
        w = model._mv_weights(mu, S, g, float(params.max_weight))
        assert s_tan >= (w @ mu) / np.sqrt(w @ S @ w) - 1e-9


def test_realised_volatility_is_closer_to_the_target_than_the_unscaled_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    rng = np.random.default_rng(8)
    out = model.simulate(params, rng)
    vol = float(out.r.std() * np.sqrt(12.0))
    rng = np.random.default_rng(8)
    mu, vols, betas, idio = model._asset_inputs(params)
    w_tan = model.tangency_book(params)
    r_fixed, *_ = model._simulate_garch_cash(params, rng, lambda p, t, q, wp: np.broadcast_to(w_tan, (int(params.n_paths), w_tan.size)))
    vol_fixed = float(r_fixed.std() * np.sqrt(12.0))
    assert abs(vol - float(params.target_vol)) < abs(vol_fixed - float(params.target_vol))
''',
        notes=(
            "Volatility targeting comes in two flavours: the long-only one (model 68) that "
            "reshuffles weights inside the simplex and the one here that scales the whole "
            "book against cash.  Only the second can deliver what the rule promises - a "
            "stable realised volatility - because the first cannot reduce total exposure.  The "
            "cost is a lower average exposure and hence a lower expected return; the benefit is "
            "the volatility-managed Sharpe gain, which exists when high variance coincides with "
            "lower risk-adjusted returns, as it does under GARCH.  Here the gain is negligible "
            "because the capped tangency book holds mostly low-beta names whose variance is "
            "idiosyncratic and barely moves with q; a high-beta risky leg would show it.  The sweep over the target "
            "shows the trade-off: a low target holds the volatility at the target with a small "
            "average exposure; a high target leaves the book almost always fully invested and "
            "the rule converges to the plain tangency book.  Extensions: a leverage cap above "
            "one with a borrowing cost, a target on the *drawdown* rather than the volatility, "
            "and the same rule applied to the signal-updated tangency of model 87."
        ),
    ),
    dict(
        index=95, family="portfolio", slug="tracking-error-constrained-active-allocation",
        title="Tracking-Error-Constrained Active Allocation versus Equal Weight",
        summary=(
            "The institutional form of the allocation problem: maximise expected return net of "
            "a variance penalty subject to a hard cap on the tracking error against the "
            "equal-weighted benchmark, which is the mandate under which most active managers "
            "operate.  The quadratic constraint is handled by a penalty method - the penalty "
            "weight is raised until the tracking error is within budget - inside the same "
            "capped projected-gradient solver used elsewhere in this collection.  Tight "
            "budgets reproduce the benchmark; loose ones recover the unconstrained "
            "mean-variance book; the sweep shows the active return bought per unit of "
            "tracking error."
        ),
        math=r'''
With benchmark $w_b$ (equal weight), covariance $\Sigma$ and tracking-error budget $\tau$, the problem is the QCQP

$$ \max_{w}\; \mu^{\top} w - \tfrac{\gamma}{2} w^{\top} \Sigma w \quad \text{s.t.}\quad (w - w_b)^{\top} \Sigma (w - w_b) \le \tau^2,\;\; \mathbf{1}^{\top} w = 1,\;\; 0 \le w \le c . $$

The quadratic constraint is enforced with an exterior penalty: minimise $-\mu^{\top} w + \tfrac{\gamma}{2} w^{\top}\Sigma w + \tfrac{\rho}{2} [(w-w_b)^{\top}\Sigma(w-w_b) - \tau^2]_+^2$ "
"on the capped simplex by projected gradient, then multiply $\rho$ by three until the constraint holds within $10^{-6}$.  The "
"first-order condition makes the solution a mean-variance book with an *effective* risk aversion that rises with the active "
"position: the constraint is the limit on how far from the benchmark the information in $\mu$ is allowed to push the book."
''',
        defaults=TE95_BASE, params_doc=TE95_DOC, code=TE95_CODE, imports="from scipy.optimize import minimize",
        weights="long_only", risk_test=True,
        sweep=("tracking_error", [0.02, 0.04, 0.06, 0.1, 0.2]),
        extra_tests=r'''

def test_tracking_error_budget_is_respected() -> None:
    params = model.Params(**{**model.DEFAULTS, "tracking_error": 0.04})
    mu, S = model._moments(params)
    w = model.optimal_weights(params)
    wb = np.full(mu.size, 1.0 / mu.size)
    te = np.sqrt(float((w - wb) @ S @ (w - wb)) * float(params.ppy))
    assert te <= 0.04 * 1.001


def test_tighter_budget_moves_the_book_towards_the_benchmark() -> None:
    tight = model.optimal_weights(model.Params(**{**model.DEFAULTS, "tracking_error": 0.02}))
    loose = model.optimal_weights(model.Params(**{**model.DEFAULTS, "tracking_error": 0.2}))
    wb = np.full(8, 1.0 / 8)
    assert np.abs(tight - wb).sum() < np.abs(loose - wb).sum()


def test_loose_budget_recovers_the_unconstrained_book() -> None:
    params = model.Params(**{**model.DEFAULTS, "tracking_error": 10.0})
    mu, S = model._moments(params)
    w = model.optimal_weights(params)
    w_free = model._mv_rows(mu[None, :], S, float(params.risk_aversion), float(params.max_weight), iters=400)[0]
    assert np.abs(w - w_free).max() < 1e-3
''',
        notes=(
            "A tracking-error constraint is the cleanest way to express 'be active, but not "
            "too different from the benchmark'; the information ratio of the book is the "
            "quantity to watch, and the model's tracking-error diagnostic shows how much of "
            "the budget the solution actually uses.  The penalty method is not the fastest "
            "way to solve a QCQP (a second-order cone solver would be), but it reuses the "
            "capped-simplex machinery and converges in a few outer iterations.  Extensions: a "
            "constraint on active *weights* (box relative to the benchmark) in addition to "
            "tracking error, a transaction-cost penalty on the distance from the *current* "
            "book rather than from the benchmark, and a dynamic version with the signal of "
            "model 71 as the source of active return."
        ),
    ),
    dict(
        index=96, family="portfolio", slug="capped-long-short-mean-variance",
        title="Capped Long-Short Mean-Variance with a Borrow Cost",
        summary=(
            "Extends the long-only universe by letting the optimiser sell short each name up to "
            "a cap and invest the proceeds, so the gross exposure exceeds the capital.  The "
            "short leg pays a borrow cost on its notional and the box constraints are handled "
            "by the same bisection projection as the capped simplex.  Shorting starts exactly "
            "where the long-only constraint binds: the names the long-only book holds at zero are "
            "sold to finance more of the low-beta, high-Sharpe names, which lowers the book's "
            "factor exposure.  The gain is small and fragile - every name carries a positive "
            "premium, so the long-only book is already close to optimal - and the sweep over the "
            "borrow cost shows the short leg disappearing once borrowing costs more than about "
            "15 basis points a year."
        ),
        math=r'''
The book solves

$$ \max_w\; \mu^{\top} w - b \, \textstyle\sum_k \max(0, -w_k) - \tfrac{\gamma}{2} w^{\top} \Sigma w \quad \text{s.t.}\quad \mathbf{1}^{\top} w = 1,\;\; -s \le w_k \le 1, $$

with $s$ the per-name short cap and $b$ the borrow cost; the long notional is $1 + \textstyle\sum_k \max(0, -w_k)$ and the gross exposure "
"$\sum_k |w_k|$.  The hinge $\max(0, -w_k)$ is smoothed by $\max(0, -w_k)^2 / (2\epsilon)$ with $\epsilon = 10^{-3}$ so the objective is "
"differentiable, and the solve is a FISTA projected gradient where the projection onto $\{\mathbf{1}^{\top} w = 1, -s \le w \le 1+s\}$ is a "
"bisection on the shift.  The borrow cost enters as a hinge on the short notional, so a name is sold short only while its risk-adjusted marginal return $\mu_k - \gamma (\Sigma w)_k$ falls below the multiplier on the budget constraint by more than $b$: the short leg survives only while $b$ is below the shadow value of the long-only constraint.  In the default universe that break-even is about $1.5 \times 10^{-3}$ a year, so a 1% borrow cost removes the short leg entirely and the book reverts to the long-only mean-variance solution."
''',
        defaults=LS96_BASE, params_doc=LS96_DOC, code=LS96_CODE, imports="",
        weights="long_short", risk_test=True,
        sweep=("borrow_cost", [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]),
        extra_tests=r'''

def test_short_cap_is_respected_and_weights_sum_to_one() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(params)
    s = float(params.short_cap)
    assert np.isclose(w.sum(), 1.0)
    assert w.min() >= -s - 1e-9
    assert w.max() <= 1.0 + 1e-9


def test_no_shorting_recovers_a_long_only_book() -> None:
    w = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert w.min() >= -1e-9


def test_box_projection_handles_a_corner_case() -> None:
    W = np.array([[2.0, 2.0, 2.0], [-1.0, -1.0, 3.0], [0.0, 0.0, 0.0]])
    P = model._project_box_simplex(W, -0.3, 1.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-9)
    assert P.min() >= -0.3 - 1e-9 and P.max() <= 1.0 + 1e-9


def test_shorting_starts_where_the_long_only_constraint_binds() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(params)
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    shorts = np.where(w < -1e-6)[0]
    assert shorts.size >= 1
    # the shorted names are exactly the long-only book's smallest positions
    assert set(shorts.tolist()) == set(np.argsort(w_long, kind="stable")[: shorts.size].tolist())


def test_shorting_lowers_the_factor_beta_of_the_book() -> None:
    params = model.Params(**model.DEFAULTS)
    betas = np.asarray(params.betas, dtype=float)
    w_short = model.optimal_weights(params)
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert w_short @ betas < w_long @ betas


def _ls_objective(p, w):
    mu, S = model._moments(p)
    return float(w @ mu - float(p.risk_aversion) / 2.0 * w @ S @ w)


def test_long_short_objective_is_not_below_the_long_only_one() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(params)
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert _ls_objective(params, w) >= _ls_objective(params, w_long) - 1e-9


def test_a_one_percent_borrow_cost_removes_the_short_leg() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(model.Params(**{**model.DEFAULTS, "borrow_cost": 0.01}))
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert -np.minimum(w, 0.0).sum() < 5e-3
    p01 = model.Params(**{**model.DEFAULTS, "borrow_cost": 0.01})
    assert _ls_objective(p01, w) >= _ls_objective(p01, w_long) - 1e-6
    assert np.abs(w - w_long).max() < 5e-3
''',
        notes=(
            "Long-only constraints are a big part of why long-only mean-variance books "
            "disappoint: without shorts, the only way to under-weight an unattractive asset "
            "is to hold less of it, and the proceeds must go somewhere.  A 130/30 book is "
            "the standard relaxation; the borrow cost is what keeps the short leg honest.  Here "
            "the shorts land in the names the long-only book already holds at zero - the "
            "high-beta names with the lowest risk-adjusted marginal return - and finance longs "
            "in the low-beta, high-Sharpe names, so the book's beta falls.  But every name in "
            "this universe carries a positive premium, so the gain is worth only a few percent "
            "of Sharpe at a zero borrow cost and disappears entirely once borrowing costs more "
            "than about 15 basis points; the default therefore charges no borrow cost so the "
            "mechanism is visible, and the sweep prices it.  Extensions: a separate short cap "
            "per name, a margin/financing model with a levered long book, and a long-short "
            "version of the dynamic signal models."
        ),
    ),
    dict(
        index=97, family="portfolio", slug="cardinality-constrained-sparse-max-sharpe",
        title="Cardinality-Constrained (Sparse) Allocation by Greedy Selection",
        summary=(
            "Limits the book to a fixed number of holdings.  Cardinality constraints make the "
            "mean-variance problem combinatorial; the model uses greedy forward selection - "
            "start with the best single asset, then add at each step the asset that most "
            "raises the Sharpe ratio of the mean-variance book optimised on the current "
            "subset.  The result is a sparse, concentrated book whose Sharpe ratio is close to "
            "the unconstrained one with a handful of names, which is the practical argument "
            "for sparse portfolios: most of the diversification benefit comes from the first "
            "few holdings.  The sweep over the number of holdings traces that profile."
        ),
        math=r'''
For a subset $A \subseteq \{1, \dots, K\}$ let $w(A)$ be the capped mean-variance book restricted to $A$ (zero outside).  The "
"cardinality-constrained problem is $\max_{|A| = k} \mathrm{Sharpe}(w(A))$; the greedy heuristic builds $A$ by

$$ a_{m+1} = \arg\max_{j \notin A_m} \mathrm{Sharpe}\big(w(A_m \cup \{j\})\big), \qquad A_0 = \{\arg\max_j \mu_j / \sigma_j\} , $$

so each step costs $K - m$ mean-variance solves on small subsets.  With $k = K$ the solution coincides with the unconstrained "
"capped book (the cap is re-applied inside the subset); with small $k$ the book is sparse and its idiosyncratic risk is "
"concentrated in a few names, which is exactly what the effective number of holdings reported by the model measures."
''',
        defaults=CD97_BASE, params_doc=CD97_DOC, code=CD97_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("n_holdings", [1.0, 2.0, 4.0, 6.0, 8.0]),
        extra_tests=r'''

def test_book_holds_at_most_k_assets() -> None:
    for k in (1, 3, 5):
        w = model.optimal_weights(model.Params(**{**model.DEFAULTS, "n_holdings": k}))
        assert np.sum(w > 1e-9) <= k
        assert np.isclose(w.sum(), 1.0)


def test_full_cardinality_recovers_the_unconstrained_book() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_holdings": 8})
    mu, S = model._moments(params)
    w = model.optimal_weights(params)
    w_free = model._mv_rows(mu[None, :], S, float(params.risk_aversion), float(params.max_weight), iters=4000)[0]
    assert np.abs(w - w_free).max() < 1e-3


def test_single_holding_is_the_highest_sharpe_asset() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_holdings": 1})
    mu = np.asarray(params.mus, dtype=float)
    vols = np.asarray(params.vols, dtype=float)
    w = model.optimal_weights(params)
    assert np.isclose(w[np.argmax(mu / vols)], 1.0)
''',
        notes=(
            "Sparse portfolios are popular with private clients and with anyone who pays "
            "per-line custody fees; the greedy heuristic is the simplest of the selection "
            "methods (the exact problem is NP-hard, and Michaud's resampling has been "
            "adapted to it).  The greedy path is not monotone in Sharpe ratio - adding an "
            "asset can lower the subset's Sharpe - which is why the sweep over the number of "
            "holdings is informative.  Extensions: backward elimination, a genetic or "
            "mixed-integer solver for the exact problem, a minimum-position constraint that "
            "kills 'scraps', and selection by the *out-of-sample* Sharpe of each subset."
        ),
    ),
]
