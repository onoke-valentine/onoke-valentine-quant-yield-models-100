"""Credit Derivative Optimization — model 50 (Kalman-filtered credit cycle)."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MERTON_PD

# --------------------------------------------------------------------------- 50
KC_BASE = {
    **BASE,
    **CREDIT,
    "cycle_kappa": 3.0,
    "cycle_sd": 0.8,
    "cycle_beta": 1.5,
    "pool_size": 10000,
    "review_month": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    "risk_premium": 0.50,
    "correlation": 0.18,
    "mtm_vol": 0.03,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
KC_BASE.pop("spreads", None)                                              # quotes are set at each name's rating review
KC_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "lgd", "correlation", "mtm_vol")},
    "horizon": "Horizon of the Merton spot default probability at a neutral cycle, in years.",
    "cycle_kappa": "Mean reversion of the latent credit cycle, per year.",
    "cycle_sd": "Stationary standard deviation of the credit cycle (the cycle enters the hazard as exp(beta c)).",
    "cycle_beta": "Sensitivity of every name's log default intensity to the cycle.",
    "pool_size": "Number of rated names in the panel whose monthly default count is published (the filter's observation).",
    "review_month": "Month of the year in which each name's rating (and therefore its quote) is reviewed.",
    "risk_premium": "Risk premium the market adds to the expected loss at the review date.",
    "risk_aversion": "Mean-variance risk aversion of the per-period allocation (higher = closer to equal weight).",
    "max_weight": "Long-only position cap per name in every period.",
}

KC_CODE = MERTON_PD.replace("_hazard", "_neutral_hazard") + r'''
def _neutral_period_pd(p):
    """Per-period default probability at a neutral cycle (c = 0)."""
    return -np.expm1(-_neutral_hazard(p) / float(p.ppy))


def cycle_step(c, p, rng, n):
    """One period of the latent credit cycle: an Ornstein-Uhlenbeck process with stationary sd ``cycle_sd``."""
    kappa, h = float(p.cycle_kappa), 1.0 / float(p.ppy)
    sigma = float(p.cycle_sd) * np.sqrt(2.0 * kappa)
    return c * (1.0 - kappa * h) + sigma * np.sqrt(h) * rng.standard_normal(n)


def cycle_hazard(p, c):
    """Annual default intensity of every name at cycle level ``c``: lambda_k(0) exp(beta c), ``c`` broadcastable."""
    c = np.asarray(c, dtype=float)
    base = _neutral_hazard(p)
    if c.ndim == 1:
        return base[None, :] * np.exp(float(p.cycle_beta) * c)[:, None]
    return base * np.exp(float(p.cycle_beta) * c)


def cycle_period_pd(p, c):
    """Per-period default probability at cycle level ``c`` (same broadcasting as ``cycle_hazard``)."""
    return -np.expm1(-cycle_hazard(p, c) / float(p.ppy))


def pool_default_count(p, c):
    """Expected monthly default count of the rating panel at cycle level ``c`` (the filter's observation mean)."""
    return float(p.pool_size) * cycle_period_pd(p, c).mean(axis=-1)


def kalman_update(c_est, var, y, p):
    """One extended Kalman step of the cycle from the panel's default count ``y`` (Poisson observation).

    The observation is non-linear in the cycle, so the update uses the local slope of the expected
    count and the Poisson variance (equal to the mean) as the observation noise. Vectorised over paths.
    """
    eps = 1e-4
    m = pool_default_count(p, c_est)
    slope = (pool_default_count(p, c_est + eps) - pool_default_count(p, c_est - eps)) / (2.0 * eps)
    noise = np.maximum(m, 1e-9)
    gain = var * slope / (slope * slope * var + noise)
    c_new = np.clip(c_est + gain * (y - m), -4.0 * float(p.cycle_sd), 4.0 * float(p.cycle_sd))
    return c_new, (1.0 - gain * slope) * var


def kalman_track(p, rng, n, T):
    """Run the filter on a simulated cycle without any bond book; returns (estimate, truth, variance)."""
    h = 1.0 / float(p.ppy)
    kappa = float(p.cycle_kappa)
    sigma = float(p.cycle_sd) * np.sqrt(2.0 * kappa)
    c = np.zeros(n)
    c_est, var = np.zeros(n), np.ones(n) * float(p.cycle_sd) ** 2
    truth = np.zeros((T, n))
    est = np.zeros((T, n))
    for t in range(T):
        c = cycle_step(c, p, rng, n)
        y = rng.poisson(pool_default_count(p, c))
        c_est = c_est * (1.0 - kappa * h)
        var = var * (1.0 - kappa * h) ** 2 + sigma * sigma * h
        c_est, var = kalman_update(c_est, var, y, p)
        truth[t], est[t] = c, c_est
    return est, truth, var


def review_quotes(p, c_review):
    """Annual spreads quoted for every name from the cycle level at its last rating review."""
    pd_annual = -np.expm1(-cycle_hazard(p, c_review))
    return float(p.lgd) * pd_annual * (1.0 + float(p.risk_premium))


def _project_capped_simplex(w, cap, iters=30):
    """Project every row of ``w`` onto {sum w = 1, 0 <= w <= cap} by bisection on the shift.

    The shifted-and-clipped sum increases continuously from 0 (shift = -max w) to K cap
    (shift = cap - min w), so that interval brackets the root for every row.
    """
    lo, hi = -w.max(axis=1), cap - w.min(axis=1)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        total = np.clip(w + mid[:, None], 0.0, cap).sum(axis=1)
        lo = np.where(total < 1.0, mid, lo)
        hi = np.where(total < 1.0, hi, mid)
    mid = 0.5 * (lo + hi)
    return np.clip(w + mid[:, None], 0.0, cap)


def path_weights(mu, pd_hat, p, iters=48):
    """Long-only mean-variance weights for every path at once.

    max_w  w'mu - (gamma/2) w'Sigma w   s.t.  sum w = 1, 0 <= w <= max_weight, with
    Sigma = rho v v' + (1 - rho) diag(v^2) + s^2 I and v = lgd sqrt(pd (1 - pd)) the per-path default
    volatilities. Solved by accelerated projected gradient (FISTA) with the projection onto the capped
    simplex; the factor structure gives Sigma w and a Lipschitz bound without forming any matrix.
    """
    mu, pd_hat = np.asarray(mu, dtype=float), np.asarray(pd_hat, dtype=float)
    n, K = mu.shape
    h = 1.0 / float(p.ppy)
    rho, gamma, cap = float(p.correlation), float(p.risk_aversion), float(p.max_weight)
    lgd = float(p.lgd)
    v = lgd * np.sqrt(np.clip(pd_hat, 1e-12, None) * (1.0 - pd_hat))
    diag = (1.0 - rho) * v * v + (float(p.mtm_vol) ** 2) * h
    lipschitz = gamma * (rho * (v * v).sum(axis=1) + diag.max(axis=1)) + 1e-12
    w = np.full((n, K), 1.0 / K)
    y, tk = w.copy(), 1.0
    for _ in range(iters):
        sigma_y = rho * v * (v * y).sum(axis=1, keepdims=True) + diag * y
        grad = -(mu - gamma * sigma_y)
        w_new = _project_capped_simplex(y - grad / lipschitz[:, None], cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        y = w_new + ((tk - 1.0) / t_new) * (w_new - w)
        w, tk = w_new, t_new
    return w


def simulate(p, rng):
    """Simulate the cycle, the rating panel, the filter and the rebalanced book; model vs equal weight."""
    K = len(p.asset_vols)
    n, T = int(p.n_paths), int(p.T)
    h, kappa = 1.0 / float(p.ppy), float(p.cycle_kappa)
    sigma = float(p.cycle_sd) * np.sqrt(2.0 * kappa)
    review = np.asarray(p.review_month, dtype=int)
    rho, lgd = float(p.correlation), float(p.lgd)
    wb = np.full(K, 1.0 / K)

    c = np.zeros(n)
    c_est, var = np.zeros(n), np.ones(n) * float(p.cycle_sd) ** 2
    c_review = np.zeros((n, K))                                                # cycle level at each name's last review
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    w_sum = np.zeros(K)
    tilt = 0.0
    err = 0.0
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    for t in range(T):
        c = cycle_step(c, p, rng, n)
        pd_true = cycle_period_pd(p, c)                                        # (n, K)
        z = rng.standard_normal((n, 1))
        asset = a_rho * z + b_rho * rng.standard_normal((n, K))
        defaulted = (asset < -norm.isf(pd_true)).astype(float)
        y = rng.poisson(pool_default_count(p, c))
        c_est = c_est * (1.0 - kappa * h)
        var = var * (1.0 - kappa * h) ** 2 + sigma * sigma * h
        c_est, var = kalman_update(c_est, var, y, p)
        reviewed = (t % 12) == review                                           # names whose rating is reviewed this month
        c_review[:, reviewed] = c[:, None]
        spread = review_quotes(p, c_review)                                    # (n, K) annual quotes
        pd_hat = cycle_period_pd(p, c_est)                                     # (n, K) filtered probabilities
        w = path_weights(spread * h - lgd * pd_hat, pd_hat, p)
        losses = defaulted * lgd
        r[t] = ((spread * h - losses) * w).sum(axis=1)
        rb[t] = ((spread * h - losses) * wb).sum(axis=1)
        w_sum += w.mean(axis=0)
        tilt += float(np.abs(w - wb[None, :]).sum(axis=1).mean())
        err += float(np.mean((c_est - c) ** 2))
    w_avg = w_sum / T
    return Outcome(
        r=r,
        rb=rb,
        w=w_avg,
        extra={
            "cycle_sd": float(p.cycle_sd),
            "filter_rmse": float(np.sqrt(err / T)),
            "filter_corr": _filter_correlation(p, np.random.default_rng(12345)),
            "avg_turnover": tilt / T,
            "max_weight_hit": float(w_avg.max()),
        },
    )


def _filter_correlation(p, rng, n=2000, T=120):
    """Correlation between the filtered and the true cycle on a long simulated history (diagnostic)."""
    est, truth, _ = kalman_track(p, rng, n, T)
    a, b = est.ravel(), truth.ravel()
    return float(np.corrcoef(a, b)[0, 1])


def _period_pd(p):
    return _neutral_period_pd(p)
'''

KC_TESTS = r"""
def test_the_kalman_filter_tracks_the_latent_cycle() -> None:
    p = model.Params(**model.DEFAULTS)
    est, truth, var = model.kalman_track(p, np.random.default_rng(3), n=3000, T=120)
    rmse = float(np.sqrt(np.mean((est - truth) ** 2)))
    assert rmse < 0.7 * float(p.cycle_sd)                                         # better than guessing the mean
    corr = float(np.corrcoef(est.ravel(), truth.ravel())[0, 1])
    assert corr > 0.8
    assert np.all(var > 0.0) and np.all(np.isfinite(est))
    # the stationary variance of the filter is below the prior variance: the observations are informative
    assert float(np.mean(var)) < 0.8 * float(p.cycle_sd) ** 2


def test_the_cycle_moves_every_hazard_and_the_panel_count_is_its_mean() -> None:
    p = model.Params(**model.DEFAULTS)
    neutral = model._neutral_period_pd(p)
    assert np.allclose(model.cycle_period_pd(p, 0.0), neutral)
    up, down = model.cycle_period_pd(p, 1.0), model.cycle_period_pd(p, -1.0)
    assert np.all(up > neutral) and np.all(down < neutral)
    mid = model.cycle_period_pd(p, 0.5)
    assert np.all((mid > neutral) & (mid < up))                                      # monotone in the cycle
    c = np.array([0.0, 1.0, -1.0])
    expected = float(p.pool_size) * model.cycle_period_pd(p, c).mean(axis=1)
    assert np.allclose(model.pool_default_count(p, c), expected)


def test_quotes_are_set_at_the_review_and_stale_in_between() -> None:
    p = model.Params(**model.DEFAULTS)
    c_review = np.zeros((4, len(p.asset_vols)))
    c_review[:, 0] = 1.0
    spread = model.review_quotes(p, c_review)
    neutral = model.review_quotes(p, np.zeros_like(c_review))
    assert np.all(spread[:, 0] > neutral[:, 0]) and np.allclose(spread[:, 1:], neutral[:, 1:])
    assert np.all(spread >= 0.0)


def test_the_path_optimiser_matches_the_reference_solution() -> None:
    p = model.Params(**model.DEFAULTS)
    rng = np.random.default_rng(1)
    K = len(p.asset_vols)
    pd_hat = rng.uniform(0.001, 0.03, K)
    spread = p.lgd * 0.10 * 1.5
    mu = (spread / p.ppy - p.lgd * pd_hat)[None, :]
    w = model.path_weights(mu, pd_hat[None, :], p)[0]
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    # reference: dense long-only mean-variance solved by numpy-only projected gradient with many iterations
    v = p.lgd * np.sqrt(pd_hat * (1.0 - pd_hat))
    S = p.correlation * np.outer(v, v) + (1.0 - p.correlation) * np.diag(v ** 2) + (p.mtm_vol ** 2 / p.ppy) * np.eye(K)
    utility = w @ mu[0] - 0.5 * p.risk_aversion * (w @ S @ w)
    ref = w.copy()
    for _ in range(4000):                                                           # plain projected gradient, small step
        g = -(mu[0] - p.risk_aversion * (S @ ref))
        cand = ref - 0.5 * g / (p.risk_aversion * np.linalg.eigvalsh(S).max())
        lo, hi = -1.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.clip(cand + mid, 0.0, p.max_weight).sum() < 1.0 else (lo, mid)
        ref = np.clip(cand + 0.5 * (lo + hi), 0.0, p.max_weight)
    assert utility >= ref @ mu[0] - 0.5 * p.risk_aversion * (ref @ S @ ref) - 1e-7
    # more risk aversion -> weights closer to equal weight
    cautious = model.path_weights(mu, pd_hat[None, :], model.Params(**{**model.DEFAULTS, "risk_aversion": 40.0}))[0]
    assert float(np.abs(cautious - 1.0 / K).sum()) <= float(np.abs(w - 1.0 / K).sum()) + 1e-9


def test_the_rebalanced_book_beats_the_stale_quote_benchmark() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_paths": 3000, "T": 36})
    out = model.simulate(params, np.random.default_rng(2))
    assert float(out.r.mean()) > float(out.rb.mean()) + 0.5 * float(out.r.std() / np.sqrt(out.r.shape[1]))
    assert float(out.extra["filter_rmse"]) < 0.8 * float(params.cycle_sd)
    assert float(out.extra["avg_turnover"]) > 0.05                                 # the book actually rebalances
    w = np.asarray(out.w)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= params.max_weight + 1e-9)
"""

SPECS = [
    dict(
        index=50,
        family="credit",
        slug="kalman-filtered-credit-cycle",
        title="Kalman-Filtered Credit Cycle",
        summary="""Runs a high-yield bond book that is rebalanced every month against a
latent credit cycle. Every name's default intensity rises and falls with
a common unobserved cycle, an Ornstein-Uhlenbeck process that the model
never observes directly; what it sees is the monthly default count of a
large rated panel, a Poisson signal whose mean moves with the cycle,
and it nowcasts the cycle with a Kalman filter. Ratings, and therefore
spreads, are reviewed once a year on a staggered calendar, so at any
time some quotes are fresh and others are up to eleven months stale.
Each month the long-only mean-variance book is rebuilt from the quotes
and the filtered default probabilities: it leans towards the names whose
stale quotes still pay for a risk that has since faded and away from
those whose quotes have fallen behind a deteriorating cycle. The
benchmark is the equal-weighted book on the same quotes and defaults.""",
        math=r"""
**Cycle and defaults.** The latent cycle follows $c_{t+1} = c_t(1-\kappa h) + \sigma_c\sqrt{2\kappa}\,\sqrt{h}\,\xi_t$
with stationary variance $\sigma_c^2$. Name $k$'s intensity is $\lambda_k(c) = \lambda_k(0)\,e^{\beta c}$ with
$\lambda_k(0)$ the Merton intensity at a neutral cycle, and its period probability is $p_k(c) = 1 - e^{-\lambda_k(c) h}$.
Defaults follow a one-factor Gaussian copula with correlation $\rho$ on those probabilities.

**Observation and filter.** The panel of $N$ rated names publishes $y_t \sim \mathrm{Poisson}(N\,\bar p(c_t))$ with
$\bar p$ the cross-sectional average period probability. The filter predicts $c_{t|t-1} = \hat c_{t-1}(1-\kappa h)$,
$P_{t|t-1} = P_{t-1}(1-\kappa h)^2 + 2\kappa\sigma_c^2 h$ and updates with the local slope $m'(\hat c)$ of the
expected count and the Poisson variance: $K_t = P_{t|t-1} m' / (m'^2 P_{t|t-1} + m)$,
$\hat c_t = \hat c_{t|t-1} + K_t (y_t - m(\hat c_{t|t-1}))$.

**Quotes.** Name $k$ is reviewed in month $r_k$ of every year; its quote is frozen at
$s_k = \delta\,(1+\pi)\,P_k(c_{\text{review}})$ with $P_k(c) = 1 - e^{-\lambda_k(c)}$ until the next review.

**Allocation.** Every period the long-only mean-variance problem
$\max_w w^\top\mu - \tfrac{\gamma}{2} w^\top\Sigma w$, $\sum w = 1$, $0 \le w_k \le \bar w$, is solved for every
scenario with $\mu_k = s_k h - \delta\,\hat p_k$ and $\Sigma = \rho\, vv^\top + (1-\rho)\,\mathrm{diag}(v^2) + s^2 I$,
$v_k = \delta\sqrt{\hat p_k(1-\hat p_k)}$, $\hat p_k = p_k(\hat c_t)$, by accelerated projected gradient onto the
capped simplex. The benchmark is the equal-weighted book on the same quotes and defaults.
""",
        defaults=KC_BASE,
        params_doc=KC_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("cycle_sd", [0.4, 0.6, 0.8, 1.2]),
        code=KC_CODE,
        extra_tests=KC_TESTS,
        notes="""The filter is an extended Kalman filter because the default count is a
non-linear function of the cycle; the Poisson variance is the observation
noise. Each Monte-Carlo path is its own world with its own cycle, panel
count and filtered estimate, and the book is re-solved path by path, so
the reported weights are time and scenario averages. The rating calendar
is staggered across the ten names, which is what turns a common cycle
into relative mispricing between names.""",
    ),
]
