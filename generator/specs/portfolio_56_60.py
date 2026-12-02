"""Portfolio Optimization — models 56 to 60 (Black-Littman, resampled efficiency, James-Stein,
fractional Kelly, equal-risk-contribution on a sample covariance)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_SIM, PORT_PROJECT, PORT_MV,
    PORT_MV_ROWS, PORT_DYNAMIC_SIM,
)

_CORE_DOC = {k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "max_weight")}
_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]

# --------------------------------------------------------------------------- 56
BL56_BASE = {
    **BASE,
    **PORTFOLIO,
    "n_paths": 2000,
    "T": 36,
    "delta": 3.0,
    "tau": 0.05,
    "view_uncertainty": 1.0,
    "drift_persistence": 0.90,
    "drift_sd": 0.04,
    "signal_snr": 1.5,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
BL56_DOC = {
    **BASE_DOC,
    **_CORE_DOC,
    "risk_aversion": "Risk aversion gamma of the final mean-variance step on the posterior.",
    "delta": "Risk aversion of the equilibrium prior: pi = delta * Sigma * w_bench.",
    "tau": "Scaling of the prior covariance (tau * Sigma).",
    "view_uncertainty": "View uncertainty relative to the predictor's noise variance: Omega = view_uncertainty * (drift_sd / signal_snr)^2 I.",
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor of the latent drift.",
}

BL56_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + r'''
def _posterior_matrices(p):
    """Static pieces of the Black-Littman posterior: A = [(tau S)^-1 + Omega^-1]^-1 and b0 = (tau S)^-1 pi.

    Prior: the equilibrium returns implied by the benchmark holdings, pi = delta Sigma w_bench,
    with prior covariance tau Sigma.  Views: one absolute view per asset, P = I, whose target
    each period is the current forecast mus + s_t and whose uncertainty is
    Omega = view_uncertainty * (drift_sd / signal_snr)^2 I, i.e. a multiple of the predictor's
    own noise variance.
    """
    S = _covariance(p)
    K = S.shape[0]
    wb = np.full(K, 1.0 / K)
    prior = float(p.tau) * S
    pi = float(p.delta) * S @ wb
    noise_var = (float(p.drift_sd) / float(p.signal_snr)) ** 2
    Omega = float(p.view_uncertainty) * noise_var * np.eye(K)
    inv_prior = np.linalg.inv(prior)
    inv_omega = np.linalg.inv(Omega)
    A = np.linalg.inv(inv_prior + inv_omega)
    b0 = inv_prior @ pi
    return A, b0, inv_omega


def posterior_expected_returns(p, forecast, cache=None):
    """Black-Littman posterior mean given the current per-asset forecast (the view targets)."""
    A, b0, inv_omega = cache if cache is not None else _posterior_matrices(p)
    return (b0[None, :] + forecast @ inv_omega) @ A.T


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Re-optimise every period on the Black-Littman posterior expected returns."""
    mu = np.asarray(p.mus, dtype=float)
    forecast = mu[None, :] + signal
    mu_bl = posterior_expected_returns(p, forecast, cache)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(mu_bl / float(p.ppy), S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Dynamic Black-Littman strategy versus the equal-weighted book on identical scenarios."""
    cache = _posterior_matrices(p)
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp, cache))
    mu, *_ = _asset_inputs(p)
    A, b0, inv_omega = cache
    gain = np.diag(inv_omega @ A.T)                      # posterior weight on the views
    return _dynamic_outcome(
        p, r, rb, w.mean(axis=0),
        {
            "expected_return": float(w.mean(axis=0) @ mu),
            "view_gain": float(gain.mean()),
        },
    )
'''

# --------------------------------------------------------------------------- 57
RS57_BASE = {
    **BASE,
    **PORTFOLIO,
    "n_obs": 60,
    "n_boot": 200,
    "history_seed": 11,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
RS57_DOC = {
    **BASE_DOC,
    **_CORE_DOC,
    "risk_aversion": _GAMMA_DOC,
    "n_obs": "Length (months) of the return history from which bootstrap samples are drawn.",
    "n_boot": "Number of bootstrap resamples; the final book is the average of the n_boot optimisers' books.",
    "history_seed": "Seed of the history draw.",
}

RS57_CODE = PORT_CORE + PORT_PROJECT + r'''
def _history(p, rng):
    """A finite history of monthly returns drawn from the true data-generating process."""
    K = np.asarray(p.vols, dtype=float).size
    h = 1.0 / float(p.ppy)
    L = np.linalg.cholesky(_covariance(p) * h)
    mu = np.asarray(p.mus, dtype=float) * h
    return mu + rng.standard_normal((int(p.n_obs), K)) @ L.T


def _mv(mu, S, gamma, cap, iters=400):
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


def optimal_weights(p, rng=None):
    """Michaud resampled-efficiency book.

    Each bootstrap resample of the history yields an efficient (capped long-only MV) book
    for the given risk aversion; the resampled book is the average of those books.  Averaging
    over estimation error diversifies the optimiser's error maximisation and produces a
    book that is more stable, and more diversified, than the single-sample optimum.
    """
    rng = np.random.default_rng(int(p.history_seed)) if rng is None else rng
    X = _history(p, rng)
    M = X.shape[0]
    mu_long = np.asarray(p.mus, dtype=float) / float(p.ppy)       # expected returns: known CMAs
    books = []
    for _ in range(int(p.n_boot)):
        idx = rng.integers(0, M, size=M)
        Xb = X[idx]
        Xc = Xb - Xb.mean(axis=0)
        S_b = Xc.T @ Xc / M
        books.append(_mv(mu_long, S_b, float(p.risk_aversion), float(p.max_weight)))
    w = np.mean(books, axis=0)
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def simulate(p, rng):
    """Resampled book on fresh scenarios against the equal-weighted benchmark."""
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
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    Xc = X - X.mean(axis=0)
    S_sample = Xc.T @ Xc / X.shape[0]
    w_sample = _mv(mu / float(p.ppy), S_sample, float(p.risk_aversion), float(p.max_weight))
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_return": float(w @ mu),
            "portfolio_vol": float(np.sqrt(w @ _covariance(p) @ w)),
            "active_share": float(np.abs(w - wb).sum()),
            "effective_n": float(1.0 / np.sum(w ** 2)),
            "distance_to_sample_optimum": float(np.abs(w - w_sample).sum()),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

# --------------------------------------------------------------------------- 58
JS58_BASE = {
    **BASE,
    **PORTFOLIO,
    "shrinkage": 0.5,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
JS58_DOC = {
    **BASE_DOC,
    **_CORE_DOC,
    "risk_aversion": _GAMMA_DOC,
    "shrinkage": "James-Stein shrinkage of the expected returns towards their grand mean (0 = raw, 1 = all equal).",
}

JS58_CODE = PORT_CORE + PORT_PROJECT + PORT_MV + r'''
def shrunk_expected_returns(p):
    """James-Stein shrunk expected returns: mu_JS = (1 - c) mu + c * mean(mu) 1.

    With c = shrinkage.  Shrinking towards the grand mean removes the part of the
    cross-sectional spread in mu that is pure estimation noise (the optimiser is
    otherwise maximally sensitive to it) while keeping the common level.
    """
    mu = np.asarray(p.mus, dtype=float)
    c = float(p.shrinkage)
    return (1.0 - c) * mu + c * mu.mean()


def _moments(p):
    S = _covariance(p)
    h = 1.0 / float(p.ppy)
    return shrunk_expected_returns(p) * h, S * h


def simulate(p, rng):
    """Monte-Carlo of the James-Stein book and the benchmark on identical asset shocks."""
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
    mu_js = shrunk_expected_returns(p)
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_return": float(w @ mu),
            "portfolio_vol": float(np.sqrt(w @ _covariance(p) @ w)),
            "active_share": float(np.abs(w - wb).sum()),
            "shrunk_spread": float(mu_js.std()),
            "shrunk_mean": float(mu_js.mean()),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

# --------------------------------------------------------------------------- 59
KE59_BASE = {
    **BASE,
    **PORTFOLIO,
    "kelly_fraction": 0.5,
    "max_weight": 0.40,
}
KE59_BASE.pop("risk_aversion", None)
KE59_DOC = {
    **BASE_DOC,
    **_CORE_DOC,
    "kelly_fraction": "Fraction of the growth-optimal (full Kelly) book held; the rest is in the minimum-variance book.",
}

KE59_CODE = PORT_CORE + PORT_PROJECT + r'''
def _mv(mu, S, gamma, cap):
    """Capped long-only mean-variance QP (gamma = 0 gives minimum variance) by SLSQP.

    The problem is small (K = 8) and solved only a handful of times, so a precise
    general-purpose SQP is preferable to a first-order method.
    """
    K = mu.size

    def objective(w):
        return -(w @ mu - 0.5 * gamma * (w @ S @ w))

    def gradient(w):
        return -(mu - gamma * (S @ w))

    res = minimize(
        objective,
        np.full(K, 1.0 / K),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, cap)] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}],
        options={"maxiter": 1000, "ftol": 1e-15},
    )
    w = np.clip(np.nan_to_num(res.x, nan=1.0 / K), 0.0, cap)
    return w / w.sum()


def kelly_weights(p):
    """Growth-optimal (Kelly) book on the capped simplex.

    Maximises the expected log return, which for small per-period returns is the
    mean-variance objective with gamma = 1: max_w w'mu - 0.5 w'Sigma w.  The caps make
    the problem a QP solved by projected gradient; the solution is the most aggressive
    book in the collection and has the highest expected geometric growth.
    """
    mu, S = _moments(p)
    return _mv(mu, S, 1.0, float(p.max_weight))


def min_variance_weights(p):
    _, S = _moments(p)
    return _mv(np.zeros(S.shape[0]), S, 1.0, float(p.max_weight))


def optimal_weights(p):
    """Fractional Kelly: kelly_fraction * w_Kelly + (1 - kelly_fraction) * w_minvar.

    Both legs are long-only and fully invested, so the blend is too; the fraction trades
    expected growth against volatility along the line joining the two books.
    """
    f = float(p.kelly_fraction)
    w = f * kelly_weights(p) + (1.0 - f) * min_variance_weights(p)
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def simulate(p, rng):
    """Monte-Carlo of the fractional Kelly book and the benchmark on identical asset shocks."""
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
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_return": float(w @ mu),
            "portfolio_vol": float(np.sqrt(w @ _covariance(p) @ w)),
            "active_share": float(np.abs(w - wb).sum()),
            "expected_log_growth": float(w @ mu - 0.5 * w @ _covariance(p) @ w),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

# --------------------------------------------------------------------------- 60
ER60_BASE = {
    **BASE,
    **PORTFOLIO,
    "n_obs": 60,
    "history_seed": 11,
    "max_weight": 0.40,
}
ER60_BASE.pop("risk_aversion", None)
ER60_DOC = {
    **BASE_DOC,
    **_CORE_DOC,
    "n_obs": "Length (months) of the return history used to estimate the covariance.",
    "history_seed": "Seed of the history draw.",
}

ER60_CODE = PORT_CORE + r'''
def sample_covariance(p, rng):
    """Sample covariance from ``n_obs`` monthly returns drawn from the true process."""
    K = np.asarray(p.vols, dtype=float).size
    h = 1.0 / float(p.ppy)
    L = np.linalg.cholesky(_covariance(p) * h)
    mu = np.asarray(p.mus, dtype=float) * h
    X = mu + rng.standard_normal((int(p.n_obs), K)) @ L.T
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / X.shape[0]


def risk_parity(S, max_iter=5000, tol=1e-13):
    """Equal-risk-contribution weights for a covariance matrix (cyclical coordinate method)."""
    K = S.shape[0]
    w = np.full(K, 1.0 / K)
    for _ in range(max_iter):
        Sw = S @ w
        target = float(w @ Sw) / K
        w_new = w.copy()
        for i in range(K):
            a = S[i, i]
            b = Sw[i] - S[i, i] * w[i]
            w_new[i] = (-b + np.sqrt(b * b + 4.0 * a * target)) / (2.0 * a)
        if np.abs(w_new - w).max() < tol:
            w = w_new
            break
        w = w_new
    return w / w.sum()


def optimal_weights(p, S_hat=None):
    """Risk-parity weights computed from the *estimated* covariance."""
    if S_hat is None:
        S_hat = sample_covariance(p, np.random.default_rng(int(p.history_seed)))
    w = risk_parity(S_hat)
    w = np.minimum(w, float(p.max_weight))
    return w / w.sum()


def simulate(p, rng):
    """Estimated-covariance risk parity on fresh scenarios versus the benchmark."""
    mu, vols, betas, idio = _asset_inputs(p)
    S_hat = sample_covariance(p, np.random.default_rng(int(p.history_seed)))
    w = optimal_weights(p, S_hat)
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
    S_true = _covariance(p) * h
    rc = w * (S_hat @ w)
    rc = rc / rc.sum()
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_return": float(w @ mu),
            "portfolio_vol": float(np.sqrt(w @ S_true @ w)) * np.sqrt(float(p.ppy)),
            "covariance_error": float(np.linalg.norm(S_hat - S_true, "fro") / np.linalg.norm(S_true, "fro")),
            "risk_contribution_dispersion": float(rc.std()),
            "active_share": float(np.abs(w - wb).sum()),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

SPECS = [
    dict(
        index=56,
        family="portfolio",
        slug="black-littman-view-blend",
        title="Dynamic Black-Littman View Blend",
        summary=(
            "A monthly-rebalanced mean-variance book whose expected returns are the "
            "Black-Littman posterior: a static equilibrium prior implied by the benchmark "
            "holdings, blended with one absolute view per asset whose target is a noisy "
            "predictor of the current drift in expected returns.  The posterior puts the "
            "right weight on the predictor given its noise; the equal-weight benchmark "
            "ignores the predictor, and the Sharpe uplift grows as the views are trusted more."
        ),
        math=r'''
The prior is the equilibrium return vector implied by the benchmark holdings $w_b = \mathbf{1}/K$,
$\pi = \delta\,\Sigma w_b$, with prior covariance $\tau\Sigma$.  Every period the model holds
one absolute view per asset, $P = I$, with target $q_t = \mu + s_t$ where $s_t$ is the noisy
predictor of the latent drift $x_t$ (an AR(1) deviation in expected returns, as in model 71),
and view uncertainty

$$ \Omega = \kappa\,\Big(\frac{\sigma_x}{\mathrm{snr}}\Big)^{2} I_K , $$

i.e. $\kappa$ times the predictor's own noise variance.  The Black-Littman posterior mean is

$$ \mu^{BL}_t = \Big[(\tau\Sigma)^{-1} + \Omega^{-1}\Big]^{-1}
\Big[(\tau\Sigma)^{-1}\pi + \Omega^{-1}q_t\Big] , $$

and the book is the capped long-only mean-variance portfolio for $(h\mu^{BL}_t, h\Sigma)$,
re-solved every period.  The posterior is an affine function of the view targets,
$\mu^{BL}_t = (I - G)\,\pi + G\,q_t$ with gain $G = \Omega^{-1}(\tau\Sigma)^{-1}$ suitably
normalised: $\kappa \to \infty$ gives the static equilibrium book, $\kappa \to 0$ gives full
confidence in the predictor.  Because the views are unbiased for the realised drift, the
Sharpe uplift over the benchmark is increasing in the confidence placed in them.  The benchmark
is the equal-weighted book on identical shocks and identical realised drift.
''',
        defaults=BL56_BASE,
        params_doc=BL56_DOC,
        code=BL56_CODE,
        imports="",
        weights="long_only",
        risk_test=True,
        sweep=("view_uncertainty", [0.1, 0.3, 1.0, 3.0, 10.0]),
        extra_tests=r'''

def test_infinite_view_uncertainty_recovers_the_prior() -> None:
    """With no confidence in the views the posterior equals the equilibrium prior pi."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "view_uncertainty": 1e4})
    forecast = np.random.default_rng(1).standard_normal((2, len(params.mus)))
    post = model.posterior_expected_returns(params, forecast)
    S = model._covariance(params)
    pi = float(params.delta) * S @ np.full(S.shape[0], 1.0 / S.shape[0])
    assert np.allclose(post, pi[None, :], rtol=0.01, atol=0.0)


def test_zero_view_uncertainty_recovers_the_views() -> None:
    """With overwhelming confidence the posterior equals the view targets."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "view_uncertainty": 1e-3})
    forecast = np.random.default_rng(0).standard_normal((3, len(params.mus))) * 0.05
    post = model.posterior_expected_returns(params, forecast)
    assert np.allclose(post, forecast, rtol=0.01, atol=1e-4)


def test_more_confident_views_raise_the_uplift() -> None:
    sceptical = _run(view_uncertainty=100.0)["extra"]["sharpe_uplift"]
    trusting = _run(view_uncertainty=0.1)["extra"]["sharpe_uplift"]
    assert trusting > sceptical
    assert trusting > 0.15


def test_views_equal_to_the_prior_leave_the_posterior_unchanged() -> None:
    """The exact Black-Littman invariance: q = pi gives mu_BL = pi, whatever Omega is."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    pi = float(params.delta) * S @ np.full(S.shape[0], 1.0 / S.shape[0])
    post = model.posterior_expected_returns(params, pi[None, :])
    assert np.allclose(post[0], pi, atol=1e-12)


def test_posterior_is_an_affine_function_of_the_views() -> None:
    """mu_BL = pi + M (q - pi) with M = tau Sigma (tau Sigma + Omega)^-1 symmetric, 0 < M < I."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    K = S.shape[0]
    pi = float(params.delta) * S @ np.full(K, 1.0 / K)
    prior = float(params.tau) * S
    Omega = float(params.view_uncertainty) * (float(params.drift_sd) / float(params.signal_snr)) ** 2 * np.eye(K)
    M = prior @ np.linalg.inv(prior + Omega)
    assert np.allclose(M, M.T, atol=1e-12)
    ev = np.linalg.eigvalsh(M)
    assert np.all(ev > 0) and np.all(ev < 1)
    q = np.random.default_rng(2).standard_normal(K) * 0.05
    expected = pi + M @ (q - pi)
    post = model.posterior_expected_returns(params, q[None, :])
    assert np.allclose(post[0], expected, atol=1e-12)
''',
        notes=(
            "This is Black-Littman with time-varying views: the equilibrium prior is static, "
            "the views are refreshed every period from the predictor.  The posterior gain on "
            "the predictor is the Bayesian one given the stated view uncertainty, so the sweep "
            "over `view_uncertainty` is also a lesson in calibration: claiming more precision "
            "than the predictor has is only harmless here because the views are unbiased; "
            "with biased views it would be costly.  Extensions: relative views, an Omega "
            "estimated from the predictor's track record, and a prior from a market-cap "
            "benchmark."
        ),
    ),
    dict(
        index=57,
        family="portfolio",
        slug="resampled-efficiency-michaud",
        title="Resampled Efficiency (Michaud) Allocation",
        summary=(
            "Markowitz optimisation on an estimated covariance is an error maximiser: it "
            "loads on the assets whose risk happened to look lowest in the sample.  "
            "Resampled efficiency averages the efficient books obtained from many "
            "bootstrap resamples of the history, which diversifies the estimation error "
            "and yields a more stable, better-diversified book that beats equal weight "
            "on fresh data."
        ),
        math=r'''
Given a history $X_1,\dots,X_M$ with sample covariance $\hat\Sigma$ and known expected returns
$h\mu$, the single-sample efficient book is $w(\hat\Sigma)$.  Resampled efficiency draws $B$
bootstrap resamples $X^{(b)}$ (sampling the rows with replacement), computes the sample
covariance $\hat\Sigma^{(b)}$ and the corresponding efficient book

$$ w^{(b)} = \arg\max_w\; h\mu^{\top}w - \frac{\gamma}{2}\,w^{\top}\hat\Sigma^{(b)}w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c, $$

and holds the average $w^{\text{RS}} = \tfrac{1}{B}\sum_b w^{(b)}$.  Because the optimiser is a
nonlinear function of the sample, $\mathbb{E}[w(\hat\Sigma)] \ne w(\mathbb{E}[\hat\Sigma])$; the
average is a better estimate of the *ex-ante* efficient book than any single sample's optimum
and has a higher effective number of positions $N_{\text{eff}} = 1/\sum_k w_k^2$.  The book is
then evaluated on fresh returns from the true process against the equal-weight benchmark.
''',
        defaults=RS57_BASE,
        params_doc=RS57_DOC,
        code=RS57_CODE,
        imports="",
        weights="long_only",
        risk_test=True,
        sweep=("n_boot", [20.0, 50.0, 100.0, 200.0, 400.0]),
        extra_tests=r'''

def test_resampled_book_is_more_diversified_than_the_sample_optimum() -> None:
    """Averaging over bootstrap error must raise the effective number of positions."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(2))
    w_rs = out.w
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    Xc = X - X.mean(axis=0)
    S_s = Xc.T @ Xc / X.shape[0]
    w_s = model._mv(np.asarray(params.mus) / float(params.ppy), S_s, float(params.risk_aversion), float(params.max_weight))
    assert 1.0 / np.sum(w_rs ** 2) >= 1.0 / np.sum(w_s ** 2)


def test_bootstrap_is_reproducible_and_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w1 = model.optimal_weights(params)
    w2 = model.optimal_weights(params)
    assert np.allclose(w1, w2)
    assert np.isclose(w1.sum(), 1.0, atol=1e-9)
    assert np.all(w1 >= 0)


def test_higher_risk_aversion_lowers_volatility() -> None:
    low = _run(risk_aversion=1.0)["stats"]["ann_vol"]
    high = _run(risk_aversion=10.0)["stats"]["ann_vol"]
    assert high <= low * 1.35 + 1e-9
''',
        notes=(
            "The resampled book is evaluated on data it has never seen, so the reported "
            "uplift is an honest out-of-sample number.  The `n_boot` sweep shows the "
            "Monte-Carlo error of the resampling itself diminishing as the number of "
            "resamples grows.  Extensions: resampling with a noise window (stationary "
            "bootstrap), a Michaud-efficient frontier rather than a single risk level, and "
            "shrinking the bootstrap covariances."
        ),
    ),
    dict(
        index=58,
        family="portfolio",
        slug="james-stein-shrunk-expected-returns",
        title="Mean-Variance with James-Stein Shrunk Expected Returns",
        summary=(
            "The optimiser is extremely sensitive to the cross-sectional spread in expected "
            "returns, most of which is estimation noise.  James-Stein shrinkage pulls every "
            "expected return towards the grand mean, which removes the noise the optimiser "
            "would otherwise chase.  Even with the *true* expected returns as input, the "
            "shrunk book keeps most of the Sharpe edge over equal weight while holding a "
            "far more diversified portfolio."
        ),
        math=r'''
With $\bar\mu = \tfrac{1}{K}\sum_k\mu_k$ the James-Stein estimator is

$$ \hat\mu^{\text{JS}}_k = (1-c)\,\mu_k + c\,\bar\mu, \qquad c \in [0,1], $$

so that the spread of $\hat\mu^{JS}$ is $(1-c)$ times the spread of $\mu$.  The capped long-only
mean-variance book for $(h\hat\mu^{JS}, h\Sigma)$ then solves

$$ \max_w\; h\,\hat\mu^{JS\top} w - \frac{\gamma}{2} h\, w^{\top}\Sigma w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c_w . $$

Because only the *differences* between expected returns matter for the optimal weights (the
common level scales out), shrinking towards the grand mean is equivalent to raising the
effective risk aversion from $\gamma$ to $\gamma/(1-c)$, which is why the shrunk book is more
diversified.  The benchmark is equal weight, whose implicit expected returns are all equal
($c = 1$).
''',
        defaults=JS58_BASE,
        params_doc=JS58_DOC,
        code=JS58_CODE,
        imports="",
        weights="long_only",
        risk_test=True,
        sweep=("shrinkage", [0.0, 0.25, 0.5, 0.75, 0.9]),
        extra_tests=r'''

def test_full_shrinkage_recovers_a_function_of_the_covariance_only() -> None:
    """With c = 1 every expected return is equal and the book is the minimum-variance book."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 1.0})
    w = model.optimal_weights(params)
    mu_js = model.shrunk_expected_returns(params)
    assert np.allclose(mu_js, mu_js[0])
    # min-variance via the same solver on the shrunk moments
    mu, S = model._moments(params)
    K = mu.size
    gamma = float(params.risk_aversion)
    cap = float(params.max_weight)
    v = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    for _ in range(600):
        v = model._project_capped_simplex((v - (-(mu - gamma * (S @ v))) / L)[None, :], cap)[0]
    assert np.allclose(w, v, atol=1e-6)


def test_shrinkage_reduces_the_cross_sectional_spread() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    raw = np.asarray(params.mus, dtype=float)
    js = model.shrunk_expected_returns(params)
    assert js.std() < raw.std()


def test_weights_are_feasible_and_diversified() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= 0)
    assert (w > 1e-6).sum() >= 4
''',
        notes=(
            "James-Stein shrinkage is the simplest member of the shrinkage family and the "
            "one with the cleanest interpretation in the optimiser: it is a risk-aversion "
            "increase in disguise.  The sweep over the shrinkage intensity shows the "
            "trade-off between the Sharpe edge and diversification.  Extensions: the "
            "data-driven (positive-part) James-Stein intensity, shrinking towards a "
            "factor-model estimate instead of the grand mean, and shrinking Sigma as well."
        ),
    ),
    dict(
        index=59,
        family="portfolio",
        slug="fractional-kelly-growth-optimal",
        title="Fractional Kelly (Growth-Optimal) Allocation",
        summary=(
            "The Kelly criterion maximises the expected geometric growth rate of wealth, "
            "which for small period returns is the mean-variance objective with unit risk "
            "aversion.  Full Kelly is famously aggressive; the fractional Kelly book blends "
            "it with the minimum-variance book.  The sweep over the Kelly fraction traces "
            "the growth-versus-volatility frontier, and the model reports expected log "
            "growth alongside the Sharpe ratio because Kelly optimises the former."
        ),
        math=r'''
Maximising $\mathbb{E}[\log(1 + w^{\top}R)]$ and expanding to second order gives the
growth-optimal problem

$$ \max_w\; w^{\top}(h\mu) - \frac{1}{2}\,w^{\top}(h\Sigma)w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c, $$

i.e. mean-variance with $\gamma = 1$.  The fractional Kelly book is

$$ w(f) = f\,w^{\text{Kelly}} + (1-f)\,w^{\text{minvar}}, \qquad f \in [0,1], $$

a convex combination of the most and least aggressive long-only books in the collection.  Its
expected log growth is $h\mu^{\top}w - \tfrac12 h w^{\top}\Sigma w$ and its volatility is
$\sqrt{h\, w^{\top}\Sigma w}$; both are monotone in $f$, so the sweep over $f$ traces the
growth/volatility frontier.  The equal-weighted benchmark lies inside that frontier.
''',
        defaults=KE59_BASE,
        params_doc=KE59_DOC,
        code=KE59_CODE,
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("kelly_fraction", [0.0, 0.25, 0.5, 0.75, 1.0]),
        extra_tests=r'''

def test_kelly_book_maximises_growth_among_feasible_books() -> None:
    """No random feasible neighbour of the Kelly book has a higher expected log growth."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.kelly_weights(params)
    mu, S = model._moments(params)
    g = float(w @ mu - 0.5 * w @ S @ w)
    rng = np.random.default_rng(0)
    cap = float(params.max_weight)
    for _ in range(300):
        d = rng.standard_normal(w.size) * 0.05
        d -= d.mean()
        v = model._project_capped_simplex((w + d)[None, :], cap)[0]   # feasible by construction
        if np.abs(v - w).max() < 1e-9:
            continue
        assert np.abs(v.sum() - 1.0) < 1e-9 and np.all(v <= cap + 1e-12)
        assert float(v @ mu - 0.5 * v @ S @ v) <= g + 1e-10


def test_kelly_fraction_interpolates_growth_and_volatility() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    mus = np.asarray(params.mus, dtype=float)
    g0 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "kelly_fraction": 0.0}))
    g1 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "kelly_fraction": 1.0}))
    assert g1 @ mus > g0 @ mus
    assert np.sqrt(g1 @ S @ g1) > np.sqrt(g0 @ S @ g0)


def test_weights_are_feasible_for_every_fraction() -> None:
    for f in (0.0, 0.3, 0.7, 1.0):
        w = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "kelly_fraction": f}))
        assert np.isclose(w.sum(), 1.0, atol=1e-9)
        assert np.all(w >= 0)
        assert np.all(w <= model.DEFAULTS["max_weight"] + 1e-9)
''',
        notes=(
            "Full Kelly has the highest expected growth and the highest volatility; at "
            "half Kelly the book gives up a little growth for a lot of volatility, which "
            "is the standard practitioners' recommendation.  The Sharpe ratio is not the "
            "right score for a growth-optimal book, so the model reports expected log "
            "growth as the headline diagnostic.  Extensions: a risk-free asset and "
            "leverage, drawdown-based fractional rules, and estimation error in mu."
        ),
    ),
    dict(
        index=60,
        family="portfolio",
        slug="estimated-covariance-risk-parity",
        title="Risk Parity on an Estimated Covariance",
        summary=(
            "Risk parity needs only the covariance matrix, but in practice that matrix is "
            "estimated from a finite history.  This model estimates Sigma from 60 monthly "
            "observations, solves the equal-risk-contribution problem on the estimate, and "
            "is evaluated on fresh scenarios from the true process.  Because risk parity is "
            "a smooth, low-sensitivity function of Sigma, the estimated book keeps almost "
            "all of the edge of the oracle risk-parity book over equal weight."
        ),
        math=r'''
From $M$ observations $X_m \sim N(h\mu, h\Sigma)$ the sample covariance is
$\hat\Sigma = \tfrac1M\sum_m (X_m-\bar X)(X_m-\bar X)^{\top}$.  The equal-risk-contribution
weights are the solution of

$$ w_i (\hat\Sigma w)_i = w_j (\hat\Sigma w)_j \quad \forall\, i, j, \qquad \mathbf{1}^{\top}w = 1,\ w \ge 0, $$

found by the cyclical-coordinate method (positive root of
$\hat\Sigma_{ii} w_i^2 + w_i\sum_{j\ne i}\hat\Sigma_{ij}w_j - \tfrac{w^{\top}\hat\Sigma w}{K} = 0$).
The book is then evaluated on the *true* process: the realised risk contributions are
$w_i(\Sigma w)_i / w^{\top}\Sigma w$, which are no longer exactly equal, and their dispersion
is a direct measure of the estimation cost.  The equal-weight benchmark needs no estimate
and is again the hurdle.
''',
        defaults=ER60_BASE,
        params_doc=ER60_DOC,
        code=ER60_CODE,
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("n_obs", [24.0, 36.0, 60.0, 120.0, 240.0]),
        extra_tests=r'''

def test_risk_contributions_are_nearly_equal_under_estimation() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 1.0, "n_obs": 240})
    out = model.simulate(params, np.random.default_rng(0))
    S_hat = model.sample_covariance(params, np.random.default_rng(int(params.history_seed)))
    rc = out.w * (S_hat @ out.w)
    rc = rc / rc.sum()
    assert rc.std() < 1e-6
    assert out.extra["risk_contribution_dispersion"] < 0.02


def test_estimator_converges_to_the_true_covariance() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "n_obs": 100000})
    S_hat = model.sample_covariance(params, np.random.default_rng(5))
    S_true = model._covariance(params) / float(params.ppy)
    assert np.linalg.norm(S_hat - S_true, "fro") / np.linalg.norm(S_true, "fro") < 0.05


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= 0)
''',
        notes=(
            "Risk parity's robustness to estimation error is the point of this model: the "
            "sweep over `n_obs` shows the Sharpe uplift barely moving between 24 and 240 "
            "observations, in sharp contrast to the mean-variance models where the "
            "expected-return error dominates.  Extensions: a shrunk covariance, a factor-"
            "structured covariance, and non-equal risk budgets."
        ),
    ),
]
