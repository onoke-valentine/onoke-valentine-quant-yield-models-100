"""Credit Derivative Optimization — models 41 to 43."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")

# --------------------------------------------------------------------------- 41
JLT_BASE = {
    **BASE,
    "class_default_intensity": (0.0005, 0.002, 0.006, 0.015, 0.040, 0.090, 0.200),
    "upgrade_rate": (0.0, 0.03, 0.06, 0.08, 0.10, 0.12, 0.10),
    "downgrade_rate": (0.03, 0.05, 0.07, 0.09, 0.12, 0.15, 0.0),
    "name_rating": (5, 5, 5, 6, 4, 4, 3, 3, 2, 2),
    "within_class": (0.25, 0.60, 0.05, -0.30, 0.25, 0.60, 0.60, 0.80, 0.50, 1.00),
    "lgd": 0.45,
    "risk_premium": 1.50,
    "duration": 2.5,
    "correlation": 0.30,
    "mtm_vol": 0.02,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
JLT_DOC = {
    **BASE_DOC,
    "class_default_intensity": "Annual default intensity of every rating class, in percent (AAA first).",
    "upgrade_rate": "Annual probability (decimal) of a one-notch upgrade from every class.",
    "downgrade_rate": "Annual probability (decimal) of a one-notch downgrade from every class.",
    "name_rating": "Current rating class of every name (0 = AAA ... 6 = CCC).",
    "within_class": "Relative deviation of every name's default intensity from its class average (the model's information).",
    "lgd": "Loss given default.",
    "risk_premium": "Flat premium over the class expected loss carried by the market's class spreads.",
    "duration": "Spread duration used to mark bonds to market when they migrate.",
    "correlation": "Correlation of the Gaussian copula driving the joint migrations and defaults.",
    "mtm_vol": "Annual volatility of the idiosyncratic spread noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 42
SN_BASE = {
    **BASE,
    "asset_vols": (0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.10),
    "leverage": (0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83),
    "asset_drift": 0.04,
    "horizon": 1.0,
    "shot_share": (0.30, 0.25, 0.22, 0.35, 0.20, 0.25, 0.18, 0.18, 0.15, 0.15),
    "idio_loading_scale": 0.5,
    "market_intensity_multiple": (1.40, 0.70, 1.20, 0.80, 1.50, 0.90, 1.30, 0.70, 1.60, 1.00),
    "common_shot_rate": 1.5,
    "idiosyncratic_shot_rate": 2.0,
    "shot_decay": 3.0,
    "lgd": 0.45,
    "risk_premium": 0.50,
    "mtm_vol": 0.02,
    "risk_aversion": 6.0,
    "max_weight": 0.35,
}
SN_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "horizon", "lgd")},
    "shot_share": "Share of every name's long-run mean intensity that comes from the common shot-noise state.",
    "idio_loading_scale": "Idiosyncratic shot-noise sensitivity as a multiple of the common one.",
    "market_intensity_multiple": "Ratio of the market's estimate of every name's long-run intensity to the truth.",
    "common_shot_rate": "Annual arrival rate of the common (macro news) shots.",
    "idiosyncratic_shot_rate": "Annual arrival rate of the idiosyncratic shots of every name.",
    "shot_decay": "Exponential decay rate of a shot's effect on the intensity.",
    "risk_premium": "Multiple of the long-run expected loss at which the market quotes the spreads.",
    "mtm_vol": "Annual volatility of the mark-to-market noise.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Long-only position cap per name.",
}

# --------------------------------------------------------------------------- 43
BC_BASE = {
    **BASE,
    "ppy": 4,
    "T": 20,
    "asset_vols": (0.30, 0.28, 0.26, 0.24, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12),
    "leverage": (0.37, 0.42, 0.48, 0.52, 0.58, 0.63, 0.68, 0.73, 0.78, 0.83),
    "asset_drift": 0.04,
    "horizon": 1.0,
    "exposure": (0.14, 0.13, 0.12, 0.11, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06),
    "attach": (0.0, 0.03, 0.06, 0.09),
    "detach": (0.03, 0.06, 0.09, 0.15),
    "correlation": 0.30,
    "nu": 5.0,
    "lgd": 0.45,
    "risk_premium": (2.00, 1.00, 0.50, 0.25),
    "risk_free": 0.03,
    "risk_aversion": 3.0,
    "max_weight": 0.60,
    "pilot_paths": 4000,
    "pilot_seed": 4242,
}
BC_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "horizon", "lgd", "correlation")},
    "exposure": "Share of the collateral pool held in every obligor.",
    "attach": "Attachment point of every tranche, as a fraction of the pool notional.",
    "detach": "Detachment point of every tranche, as a fraction of the pool notional.",
    "nu": "Degrees of freedom of the one-factor t-copula; lower means heavier default clustering.",
    "risk_premium": "Risk premium the market adds to its Gaussian-copula fair spread of each tranche (equity to senior).",
    "risk_free": "Continuously compounded discount rate of the tranche legs.",
    "risk_aversion": "Mean-variance risk aversion.",
    "max_weight": "Position cap per tranche (long = selling protection, short = buying it).",
    "pilot_paths": "Monte-Carlo scenarios the model uses to estimate the tranche moments.",
    "pilot_seed": "Random seed of the model's moment-estimation simulation.",
}
SPECS = [
    dict(
        index=41,
        family="credit",
        slug="jlt-ratings-migration-carry",
        title="Jarrow-Lando-Turnbull Ratings-Migration Carry Book",
        summary="""Models ten bonds as a continuous-time Markov chain across seven
rating classes and default, as in Jarrow, Lando and Turnbull (1997): the
generator combines class default intensities with one-notch upgrade and
downgrade rates, every name's own default intensities deviate from its class
average, and the risk-neutral chain is the actual chain run faster by the
risk premium (a deterministic time change). The risk premium is calibrated
tranche by tranche so that the risk-neutral survival curve of every name
reproduces the survival curve implied by the market's class spreads. The
market quotes every bond at its class spread - class default intensity times
loss given default times a flat premium - and reprices it at the new class
spread whenever it migrates, while the simulation lets names migrate and
default through a Gaussian-copula Markov chain. A long-only mean-variance
book overweights the names whose within-class intensity is below the class
average and underweights the downgrade-prone low classes; the benchmark is
the equal-weighted book on identical migration scenarios.""",
        math=r"""
**The chain.** States $1,\dots,7$ are the rating classes and $8$ is default.
The generator of name $k$ has $\Lambda^{(k)}_{j,j-1} = u_j$ (one notch up), $\Lambda^{(k)}_{j,j+1} = d_j$ (one notch down),
$\Lambda^{(k)}_{j,8} = h_j(1+\epsilon_k)$ and
$\Lambda^{(k)}_{j,j} = -(u_j + d_j + h_j(1+\epsilon_k))$, where $h_j$ is the class
default intensity and $\epsilon_k$ the name's within-class deviation. Transition
probabilities over $t$ years are $\Pi^{(k)}(t) = e^{t\Lambda^{(k)}}$.

**Pricing.** The market pays the class spread $s_j = \delta\, h_j (1+\pi)$ and marks
the bond to market with duration $D$ when it migrates, so a one-period return
from class $j$ is $s_j h - \delta\, Q_{j,8} - D \sum_{l \le 7} Q_{jl}(s_l - s_j)$
plus idiosyncratic noise, with $Q = \Pi^{(k)}(h)$. The model's per-name moments
average these over the chain's state distribution $\pi_k(t) = e_{r_k}\Pi^{(k)}(t)$.

**Risk premium (JLT).** A risk-neutral generator $\tilde\Lambda(t) = \mu(t)\Lambda$
with a deterministic $\mu$ is the actual chain under the time change
$M(t) = \int_0^t \mu(s)\,ds$, so the risk-neutral survival from class $r$ is
$S_r(M(t))$. Matching the market's survival curve $S^{mkt}(t)$ of the name (the
class-average chain) therefore gives $\mu_k(t) = M'_k(t)$ with
$S^{(k)}_r(M_k(t)) = S^{mkt}_k(t)$; names with $\epsilon_k > 0$ need $\mu_k < 1$
(a negative premium) to match the market, i.e. the market pays too little for them.

**Allocation.** Long-only mean-variance on the model's moments with a one-factor
correlation of the migration uniforms; the benchmark is equal-weighted on the
same scenarios.
""",
        defaults=JLT_BASE,
        params_doc=JLT_DOC,
        imports="from scipy.linalg import expm\nfrom scipy.optimize import brentq, minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("risk_premium", [0.5, 1.0, 1.5, 2.5]),
        code=MV_LONG_ONLY + r'''
RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
N_CLASSES = len(RATINGS)
DEFAULT_STATE = N_CLASSES


def generator(p, k=None):
    """Generator matrix of the ratings chain of name k (or of the class-average chain if k is None)."""
    h = np.asarray(p.class_default_intensity, dtype=float)
    if k is not None:
        h = h * (1.0 + float(np.asarray(p.within_class, dtype=float)[k]))
    up, down = np.asarray(p.upgrade_rate, dtype=float), np.asarray(p.downgrade_rate, dtype=float)
    lam = np.zeros((N_CLASSES + 1, N_CLASSES + 1))
    for j in range(N_CLASSES):                                   # index 0 = AAA: upgrade = j -> j - 1
        if j > 0:
            lam[j, j - 1] = up[j]
        if j + 1 < N_CLASSES:
            lam[j, j + 1] = down[j]
        lam[j, DEFAULT_STATE] = h[j]
        lam[j, j] = -(up[j] + down[j] + h[j])
    return lam


def transition_matrix(p, k, years):
    """Transition matrix of name k over ``years`` (rows sum to one; default is absorbing)."""
    return expm(generator(p, k) * float(years))


def class_spreads(p):
    """Market spread of every rating class (decimal, annual): LGD x intensity x (1 + premium)."""
    return float(p.lgd) * np.asarray(p.class_default_intensity, dtype=float) * (1.0 + float(p.risk_premium))


def survival(p, k, years):
    """Actual survival probability of name k over ``years`` (scalar or array) from its current rating."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    r = int(np.asarray(p.name_rating)[k])
    return np.array([transition_matrix(p, k, t)[r, :N_CLASSES].sum() for t in years])


def market_survival(p, k, years):
    """Survival curve the market implies for name k: the class-average chain (no within-class deviation)."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    r = int(np.asarray(p.name_rating)[k])
    return np.array([transition_matrix(p, None, t)[r, :N_CLASSES].sum() for t in years])


def time_change(p, k, years):
    """JLT time change M(t): the actual time at which name k's survival equals the market's at t."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    r = int(np.asarray(p.name_rating)[k])
    target = market_survival(p, k, years)
    out = []
    for t, s in zip(years, target):
        f = lambda m: transition_matrix(p, k, m)[r, :N_CLASSES].sum() - s
        out.append(brentq(f, 1e-9, 50.0 * max(t, 0.1), xtol=1e-10) if s < 1.0 - 1e-12 else t)
    return np.array(out)


def risk_premium(p, k, years):
    """JLT risk premium mu_k(t) = M'(t) implied by the market curve (finite differences on the grid)."""
    years = np.atleast_1d(np.asarray(years, dtype=float))
    m = time_change(p, k, years)
    eps = 1e-4
    bump = time_change(p, k, years + eps)
    return (bump - m) / eps


def chain_moments(p):
    """Per-name per-period expected return and variance of the migration book under the model's chain."""
    h = 1.0 / float(p.ppy)
    T = int(p.T)
    s = class_spreads(p)
    lgd, dur = float(p.lgd), float(p.duration)
    K = len(p.name_rating)
    mu = np.zeros(K)
    var = np.zeros(K)
    ret = np.zeros((N_CLASSES, N_CLASSES + 1))                        # one-step return from state j to state l
    for j in range(N_CLASSES):
        ret[j, :N_CLASSES] = s[j] * h - dur * (s - s[j])
        ret[j, DEFAULT_STATE] = -lgd
    for k in range(K):
        q = transition_matrix(p, k, h)
        mean_j = (q[:N_CLASSES] * ret).sum(axis=1)
        var_j = (q[:N_CLASSES] * (ret - mean_j[:, None]) ** 2).sum(axis=1)
        pi = np.zeros(N_CLASSES + 1)
        pi[int(np.asarray(p.name_rating)[k])] = 1.0
        acc_mu, acc_var = 0.0, 0.0
        for _ in range(T):
            acc_mu += pi[:N_CLASSES] @ mean_j
            acc_var += pi[:N_CLASSES] @ var_j
            pi = pi @ q
        mu[k] = acc_mu / T
        var[k] = acc_var / T + (float(p.mtm_vol) ** 2) * h
    return mu, var


def _moments(p):
    """Per-period mean vector and one-factor covariance of the migration book."""
    mu, var = chain_moments(p)
    v = np.sqrt(var)
    rho = float(p.correlation)
    S = rho * np.outer(v, v) + (1.0 - rho) * np.diag(var)
    return mu, S


def chain_paths(p, rng):
    """Per-name period returns of the Gaussian-copula Markov chain, shape (T, n, K)."""
    K = len(p.name_rating)
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    s = class_spreads(p)
    lgd, dur = float(p.lgd), float(p.duration)
    rho = float(p.correlation)
    q = np.array([transition_matrix(p, k, h) for k in range(K)])
    cum = np.cumsum(q, axis=2)
    state = np.tile(np.asarray(p.name_rating, dtype=int), (n, 1))
    s_ext = np.append(s, 0.0)
    paths = np.zeros((T, n, K))
    for t in range(T):
        alive = state < DEFAULT_STATE
        u = norm.cdf(np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho) * rng.standard_normal((n, K)))
        new_state = np.empty_like(state)
        for k in range(K):
            thresholds = cum[k][state[:, k]]                            # (n, states)
            new_state[:, k] = np.minimum((thresholds < u[:, k][:, None]).sum(axis=1), DEFAULT_STATE)
        defaulted = (new_state == DEFAULT_STATE) & alive
        pnl = np.where(alive, s_ext[state] * h, 0.0)
        pnl -= np.where(defaulted, lgd, 0.0)
        pnl -= np.where(alive & ~defaulted, dur * (s_ext[new_state] - s_ext[state]), 0.0)
        pnl += np.where(alive, float(p.mtm_vol) * np.sqrt(h) * rng.standard_normal((n, K)), 0.0)
        paths[t] = pnl
        state = new_state
    return paths


def simulate(p, rng):
    """Gaussian-copula Markov-chain simulation of migrations and defaults; model vs equal weight."""
    w = optimal_weights(p)
    K = w.size
    wb = np.full(K, 1.0 / K)
    paths = chain_paths(p, rng)
    r, rb = paths @ w, paths @ wb
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_1y": float(w @ (1.0 - np.array([survival(p, k, 1.0)[0] for k in range(K)]))),
            "market_PD_1y": float(w @ (1.0 - np.array([market_survival(p, k, 1.0)[0] for k in range(K)]))),
            "class_spread": float(w @ class_spreads(p)[np.asarray(p.name_rating)]),
        },
    )
''',
        extra_tests=r'''
def test_generator_and_transition_matrices_are_well_formed() -> None:
    p = model.Params()
    for k in (0, 4, 9):
        lam = model.generator(p, k)
        assert np.allclose(lam.sum(axis=1), 0.0, atol=1e-12)
        assert np.all(np.diag(lam) <= 0.0) and np.all(lam[model.DEFAULT_STATE] == 0.0)
        q = model.transition_matrix(p, k, 1.0 / p.ppy)
        assert np.allclose(q.sum(axis=1), 1.0) and np.all(q >= -1e-15)
    # a worse-than-class name survives less; survival falls with the horizon
    assert model.survival(p, 0, 1.0)[0] < model.market_survival(p, 0, 1.0)[0]
    assert model.survival(p, 3, 1.0)[0] > model.market_survival(p, 3, 1.0)[0]
    sv = model.survival(p, 2, np.array([0.5, 1.0, 3.0]))
    assert np.all(np.diff(sv) < 0.0)


def test_a_constant_risk_premium_is_a_time_change_of_the_chain() -> None:
    p = model.Params()
    k = 4
    mu = 1.7
    h = 1.0 / 48.0                                   # weekly steps
    lam = mu * model.generator(p, k)
    q = model.expm(lam * h)
    r = int(p.name_rating[k])
    rng = np.random.default_rng(3)
    state = np.full(200000, r)
    alive = np.ones(200000, dtype=bool)
    t = 0.0
    target = 1.0
    while t < target - 1e-12:
        u = rng.random(state.shape)
        cum = np.cumsum(q[state], axis=1)
        state = np.minimum((cum < u[:, None]).sum(axis=1), model.DEFAULT_STATE)
        alive &= state < model.DEFAULT_STATE
        t += h
    mc = alive.mean()
    analytic = model.transition_matrix(p, k, mu * target)[r, :model.N_CLASSES].sum()
    assert abs(mc - analytic) < 0.01


def test_the_calibrated_premium_reproduces_the_market_curve() -> None:
    p = model.Params()
    grid = np.linspace(0.25, 3.0, 12)
    for k in (0, 3, 9):
        mu = model.risk_premium(p, k, grid)
        assert np.all(mu > 0.0) and np.all(np.isfinite(mu))
        # piecewise-constant mu on the grid: survival of the time-changed chain equals the market's
        h = 1.0 / 48.0
        r = int(p.name_rating[k])
        state = np.full(100000, r)
        alive = np.ones(100000, dtype=bool)
        rng = np.random.default_rng(5)
        for i in range(len(grid)):
            m_end = model.time_change(p, k, np.array([grid[i]]))[0]
            m_start = model.time_change(p, k, np.array([grid[i - 1]]))[0] if i else 0.0
            n_steps = 4
            step = (grid[i] - (grid[i - 1] if i else 0.0)) / n_steps
            q = model.expm(model.generator(p, k) * (m_end - m_start) / n_steps)
            for _ in range(n_steps):
                u = rng.random(state.shape)
                cum = np.cumsum(q[state], axis=1)
                state = np.minimum((cum < u[:, None]).sum(axis=1), model.DEFAULT_STATE)
                alive &= state < model.DEFAULT_STATE
            if i in (3, 7, 11):
                assert abs(alive.mean() - model.market_survival(p, k, np.array([grid[i]]))[0]) < 0.01


def test_within_class_deviation_signs_the_implied_premium() -> None:
    p = model.Params()
    eps = np.asarray(p.within_class, dtype=float)
    for k in range(10):
        mu1 = model.risk_premium(p, k, np.array([1.0]))[0]
        if eps[k] > 0.05:
            assert mu1 < 1.0 - 0.02
        elif eps[k] < -0.05:
            assert mu1 > 1.0 + 0.02
    worse = p.__class__(**{**model.DEFAULTS, "within_class": tuple(v + 0.5 for v in eps)})
    assert np.all(model.survival(worse, 2, 1.0) < model.survival(p, 2, 1.0))
    assert model.risk_premium(worse, 2, np.array([1.0]))[0] < model.risk_premium(p, 2, np.array([1.0]))[0]


def test_the_chain_moments_match_the_simulation() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 40000})
    mu, var = model.chain_moments(p)
    paths = model.chain_paths(p, np.random.default_rng(9))          # (T, n, K)
    realised_mean = paths.mean(axis=(0, 1))
    realised_var = paths.var(axis=(0, 1))
    assert np.all(np.abs(realised_mean - mu) < 0.2 * np.abs(mu) + 2e-5)
    assert np.all(np.abs(realised_var - var) < 0.2 * var)
    assert np.all(var > 0.0) and np.all(np.isfinite(mu))
    alive_rate = float(np.mean([model.transition_matrix(p, k, 1.0)[int(p.name_rating[k]), :model.N_CLASSES].sum() for k in range(10)]))
    assert 0.85 < alive_rate < 0.995
''',
        notes="""The market's class spreads are the pricing benchmark and the
risk premium is calibrated to them, so the model's edge is purely the
within-class information and the migration dynamics it implies. The
simulation draws one correlated uniform per name per period and maps it
through the one-period transition matrix of the current class, which is the
exact Markov chain (not an Euler approximation).""",
    ),
    dict(
        index=42,
        family="credit",
        slug="shot-noise-default-intensity",
        title="Shot-Noise Default-Intensity Credit Book",
        summary="""Prices ten bonds when default is the first jump of a Cox process
whose intensity is a shot-noise process: a long-run level plus the decaying
memory of macro-news and idiosyncratic shocks that arrive as Poisson events
and die out exponentially. Because the intensity is random, the survival
probability is the Laplace transform of the integrated intensity, which has a
closed form in terms of a one-dimensional integral, and the stationary
shot-noise state is a gamma random variable. By Jensen's inequality the
random intensity lowers the one-year default probability below the value
implied by the mean intensity, because defaults cluster in time; the market
quotes every name at a stale estimate of its long-run mean intensity and
ignores this clustering discount, while the model prices the full survival
curve and simulates the shot-noise paths. A long-only mean-variance
book overweights the names whose quote overstates their default intensity
and underweights the shot-sensitive ones; the benchmark is the equal-weighted
book on identical shot-noise scenarios.""",
        math=r"""
**Shot-noise intensity.** The intensity of name $k$ is
$\lambda_k(t) = \bar\lambda_k + a_k X_c(t) + b_k X_k(t)$ where $X_c$ and $X_k$
are independent shot-noise processes,
$X(t) = \sum_{T_i \le t} Y_i e^{-\delta(t - T_i)}$, driven by Poisson arrivals of
rate $\nu$ and exponential marks $Y_i$ of mean one. Defaults are the first jump
of a Cox process with intensity $\lambda_k$, independent across names given the
shot paths.

**Survival.** By the Cox property,
$S_k(t) = \mathbb{E}\big[e^{-\int_0^t \lambda_k(s)ds}\big] = e^{-\bar\lambda_k t}\, L_{a_k,\nu_c}(t)\, L_{b_k,\nu_i}(t)$
with the Laplace transform of the integrated shot noise

$$
L_{a,\nu}(t) = \exp\Big(-\nu \int_0^t \big[1 - \tfrac{1}{1 + a\, g(t-s)}\big]\,ds\Big), \qquad g(u) = \tfrac{1 - e^{-\delta u}}{\delta},
$$

where $1/(1+v)$ is the Laplace transform of an exponential mark. In stationarity
$X \sim \mathrm{Gamma}(\nu/\delta, 1)$ (shape, scale), with mean $\nu/\delta$
and variance $\nu/\delta$, and the per-period default probability follows from the
stationary Laplace transform $\mathbb{E}[e^{-uX}] = (1+u)^{-\nu/\delta}$.

**Pricing.** The market pays $s_k = \delta\, m_k\bar\lambda_k (1+\pi)$ where $m_k$ is
its (stale) estimate of the long-run mean intensity relative to the truth. By
Jensen's inequality $S_k(t) = \mathbb{E}[e^{-\int_0^t\lambda_k}] \ge e^{-\bar\lambda_k t}$,
so the model's expected loss $1 - S_k(t)$ lies *below* the mean-intensity value
$1 - e^{-\bar\lambda_k t}$ by a clustering discount that grows with $a_k^2$: defaults
arrive in bursts, and fewer names survive the typical year than a smooth
intensity would suggest is dangerous.

**Allocation.** Long-only mean-variance on the model's moments; the common
shot process is the source of default correlation. The benchmark is
equal-weighted on the same shot paths.
""",
        defaults=SN_BASE,
        params_doc=SN_DOC,
        imports="from scipy.integrate import quad\nfrom scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("common_shot_rate", [0.5, 1.0, 1.5, 3.0]),
        code=MV_LONG_ONLY + r'''
def _hazard(p):
    """Long-run mean default intensity of every name (Merton distance to default of the shared universe)."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def loadings(p):
    """Common and idiosyncratic shot-noise sensitivities of every name (intensity per unit shot state)."""
    a = np.asarray(p.shot_share, dtype=float) * _hazard(p)
    return a, a * float(p.idio_loading_scale)


def base_intensity(p):
    """Baseline intensity of every name: the long-run mean minus the stationary shot-noise mean."""
    a, b = loadings(p)
    delta = float(p.shot_decay)
    return _hazard(p) - (float(p.common_shot_rate) * a + float(p.idiosyncratic_shot_rate) * b) / delta


def shot_laplace(a, nu, delta, t):
    """log L(t): log Laplace transform of the integrated shot noise over [0, t] with rate nu and loading a."""
    if a <= 0.0 or t <= 0.0:
        return 0.0
    g = lambda u: (1.0 - np.exp(-delta * u)) / delta
    integral, _ = quad(lambda s: 1.0 - 1.0 / (1.0 + a * g(t - s)), 0.0, t, limit=200)
    return -nu * integral


def survival(p, k, t):
    """Survival probability of name k over t years from the stationary shot-noise state."""
    a, b = loadings(p)
    lam0 = base_intensity(p)[k]
    delta = float(p.shot_decay)
    c = (1.0 - np.exp(-delta * t)) / delta                            # integrated weight of the current state
    stat = lambda u, nu: -float(nu) / delta * np.log1p(u)
    return float(np.exp(-lam0 * t + stat(a[k] * c, p.common_shot_rate) + stat(b[k] * c, p.idiosyncratic_shot_rate)
                        + shot_laplace(a[k], float(p.common_shot_rate), delta, t)
                        + shot_laplace(b[k], float(p.idiosyncratic_shot_rate), delta, t)))


def stationary_laplace(nu, delta, u):
    """Laplace transform E[e^{-u X}] of the stationary shot-noise state: (1 + u)^(-nu / delta), a Gamma(nu/delta, 1) law."""
    return (1.0 + float(u)) ** (-float(nu) / float(delta))


def stationary_sample(rng, nu, delta, n):
    """Exact draws of the stationary shot-noise state: a Poisson sum of decaying exponential marks."""
    out = np.zeros(n)
    for i in range(n):
        x, clock = 0.0, 0.0
        while True:
            clock += rng.exponential(1.0 / float(nu))
            weight = np.exp(-float(delta) * clock)
            if weight < 1e-12:
                break
            x += rng.exponential() * weight
        out[i] = x
    return out


def mean_intensity(p):
    """Long-run mean intensity of every name (baseline plus the stationary shot-noise mean)."""
    a, b = loadings(p)
    return base_intensity(p) + (float(p.common_shot_rate) * a + float(p.idiosyncratic_shot_rate) * b) / float(p.shot_decay)


def quoted_spreads(p):
    """Market quotes: LGD times the market's (stale) long-run intensity estimate, times a flat premium."""
    return float(p.lgd) * mean_intensity(p) * np.asarray(p.market_intensity_multiple, dtype=float) * (1.0 + float(p.risk_premium))


def period_default_probability(p):
    """Unconditional one-period default probability of every name (closed form)."""
    a, b = loadings(p)
    h = 1.0 / float(p.ppy)
    lam0 = base_intensity(p)
    delta = float(p.shot_decay)
    c = (1.0 - np.exp(-delta * h)) / delta
    stat_c = (1.0 + a * c) ** (-float(p.common_shot_rate) / delta)
    stat_i = (1.0 + b * c) ** (-float(p.idiosyncratic_shot_rate) / delta)
    log_s = -lam0 * h + np.log(stat_c) + np.log(stat_i)
    log_s += np.array([shot_laplace(a[k], float(p.common_shot_rate), delta, h) for k in range(a.size)])
    log_s += np.array([shot_laplace(b[k], float(p.idiosyncratic_shot_rate), delta, h) for k in range(a.size)])
    return -np.expm1(log_s)


def _moments(p):
    """Per-period moments: carry minus expected loss, one-factor covariance from the common shot state."""
    h = 1.0 / float(p.ppy)
    lgd = float(p.lgd)
    a, _ = loadings(p)
    pd = period_default_probability(p)
    mu = quoted_spreads(p) * h - lgd * pd
    var_x = float(p.common_shot_rate) / float(p.shot_decay)
    diag = lgd ** 2 * pd * (1.0 - pd) + (float(p.mtm_vol) ** 2) * h
    S = lgd ** 2 * h ** 2 * var_x * np.outer(a, a) + np.diag(diag)
    return mu, S


def simulate(p, rng):
    """Shot-noise Cox-process simulation with the exact integrated intensity over each period."""
    w = optimal_weights(p)
    K = w.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    lgd = float(p.lgd)
    delta = float(p.shot_decay)
    a, b = loadings(p)
    lam0 = base_intensity(p)
    spread = quoted_spreads(p)
    nu_c, nu_i = float(p.common_shot_rate), float(p.idiosyncratic_shot_rate)
    # stationary states: Gamma(nu / delta, 1)
    x_c = rng.gamma(nu_c / delta, 1.0, size=n)
    x_i = rng.gamma(nu_i / delta, 1.0, size=(n, K))
    alive = np.ones((n, K), dtype=bool)
    r = np.zeros((T, n))
    rb = np.zeros((T, n))
    for t in range(T):
        # new shots: counts, arrival times within the period, exponential marks
        n_c = rng.poisson(nu_c * h, size=n)
        n_i = rng.poisson(nu_i * h, size=(n, K))
        int_c = np.zeros(n)
        int_i = np.zeros((n, K))
        for j in range(int(n_c.max())):
            mask = n_c > j
            times = rng.random(int(mask.sum())) * h
            marks = rng.exponential(size=int(mask.sum()))
            int_c[mask] += marks * (1.0 - np.exp(-delta * (h - times))) / delta
        for j in range(int(n_i.max())):
            mask = n_i > j
            idx = np.argwhere(mask)
            times = rng.random(len(idx)) * h
            marks = rng.exponential(size=len(idx))
            int_i[idx[:, 0], idx[:, 1]] += marks * (1.0 - np.exp(-delta * (h - times))) / delta
        carry = (1.0 - np.exp(-delta * h)) / delta
        intensity = lam0[None, :] * h + (a[None, :] * x_c[:, None] + b[None, :] * x_i) * carry
        intensity += a[None, :] * int_c[:, None] + b[None, :] * int_i
        pd = -np.expm1(-intensity)
        defaulted = alive & (rng.random((n, K)) < pd)
        pnl = np.where(alive, spread[None, :] * h, 0.0)
        pnl -= np.where(defaulted, lgd, 0.0)
        pnl += np.where(alive, float(p.mtm_vol) * np.sqrt(h) * rng.standard_normal((n, K)), 0.0)
        r[t] = pnl @ w
        rb[t] = pnl @ wb
        alive &= ~defaulted
        x_c = x_c * np.exp(-delta * h) + int_c
        x_i = x_i * np.exp(-delta * h) + int_i
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "PD_1y": float(w @ (1.0 - np.array([survival(p, k, 1.0) for k in range(K)]))),
            "market_PD_1y": float(w @ (-np.expm1(-mean_intensity(p)))),
            "intensity_vol": float(w @ (a * np.sqrt(nu_c / delta))),
            "spread_carry": float(w @ spread),
        },
    )
''',
        extra_tests=r'''
def test_the_stationary_state_is_gamma() -> None:
    p = model.Params()
    delta, nu = float(p.shot_decay), float(p.common_shot_rate)
    rng = np.random.default_rng(1)
    x = model.stationary_sample(rng, nu, delta, 30000)
    assert abs(x.mean() - nu / delta) < 0.04 * nu / delta
    assert abs(x.var() - nu / delta) < 0.06 * nu / delta
    for u in (0.5, 2.0, 6.0):
        assert abs(np.exp(-u * x).mean() - model.stationary_laplace(nu, delta, u)) < 0.01
    # the closed form is the gamma law with shape nu / delta and unit scale
    g = rng.gamma(nu / delta, 1.0, size=200000)
    assert abs(g.var() - x.var()) < 0.06 * nu / delta


def test_the_cox_survival_matches_the_closed_form() -> None:
    p = model.Params()
    k = 2
    a, b = model.loadings(p)
    lam0, delta = model.base_intensity(p)[k], float(p.shot_decay)
    nu_c, nu_i = float(p.common_shot_rate), float(p.idiosyncratic_shot_rate)
    rng = np.random.default_rng(2)
    n = 100000
    t_max = 1.0
    steps = 500
    h = t_max / steps
    xc = rng.gamma(nu_c / delta, 1.0, size=n)
    xi = rng.gamma(nu_i / delta, 1.0, size=n)
    integ = np.zeros(n)
    for _ in range(steps):
        nc = rng.poisson(nu_c * h, size=n)
        ni = rng.poisson(nu_i * h, size=n)
        xc = xc * np.exp(-delta * h) + rng.exponential(size=n) * nc
        xi = xi * np.exp(-delta * h) + rng.exponential(size=n) * ni
        integ += (lam0 + a[k] * xc + b[k] * xi) * h
    mc = 1.0 - np.exp(-integ).mean()
    closed = 1.0 - model.survival(p, k, t_max)
    assert abs(mc - closed) < 0.04 * closed + 1e-4
    # Jensen: a random intensity lowers the one-year default probability relative to the mean intensity
    naive = -np.expm1(-model.mean_intensity(p)[k] * t_max)
    assert closed < naive and closed > naive * 0.97


def test_the_clustering_discount_grows_with_the_loading() -> None:
    p = model.Params()
    base = 1.0 - model.survival(p, 4, 1.0)
    double = p.__class__(**{**model.DEFAULTS, "shot_share": tuple(min(2.0 * v, 0.9) for v in p.shot_share)})
    assert 1.0 - model.survival(double, 4, 1.0) < base
    flat = p.__class__(**{**model.DEFAULTS, "shot_share": (0.0,) * 10, "idiosyncratic_shot_rate": 0.0})
    assert np.allclose(1.0 - model.survival(flat, 4, 1.0), -np.expm1(-model.mean_intensity(flat)[4]), rtol=1e-6)
    for k in range(10):
        assert 1.0 - model.survival(p, k, 1.0) < -np.expm1(-model.mean_intensity(p)[k])
    assert np.allclose(model.mean_intensity(p), model._hazard(p), rtol=1e-9)
    assert np.all(model.base_intensity(p) > 0.0)


def test_the_simulated_default_frequency_matches_the_closed_form() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 120000})
    pd = model.period_default_probability(p)
    # one period of the model's own simulation, equal-weighted book: count defaults per name
    K = 10
    n = int(p.n_paths)
    h = 1.0 / float(p.ppy)
    rng = np.random.default_rng(4)
    delta = float(p.shot_decay)
    a, b = model.loadings(p)
    lam0 = model.base_intensity(p)
    nu_c, nu_i = float(p.common_shot_rate), float(p.idiosyncratic_shot_rate)
    x_c = rng.gamma(nu_c / delta, 1.0, size=n)                       # stationary Gamma(nu / delta, 1)
    x_i = rng.gamma(nu_i / delta, 1.0, size=(n, K))
    n_c = rng.poisson(nu_c * h, size=n)
    n_i = rng.poisson(nu_i * h, size=(n, K))
    int_c = rng.exponential(size=n) * n_c * (1.0 - np.exp(-delta * h * rng.random(n))) / delta
    int_i = rng.exponential(size=(n, K)) * n_i * (1.0 - np.exp(-delta * h * rng.random((n, K)))) / delta
    carry = (1.0 - np.exp(-delta * h)) / delta
    intensity = lam0[None, :] * h + (a[None, :] * x_c[:, None] + b[None, :] * x_i) * carry + a[None, :] * int_c[:, None] + b[None, :] * int_i
    defaulted = rng.random((n, K)) < -np.expm1(-intensity)
    mc = defaulted.mean(axis=0)
    assert np.allclose(mc, pd, rtol=0.10, atol=2e-4)


def test_the_book_prices_the_convexity_premium_the_market_ignores() -> None:
    p = model.Params()
    w = model.optimal_weights(p)
    wb = np.full(10, 0.1)
    assert np.allclose(model.quoted_spreads(p), p.lgd * model.mean_intensity(p) * np.asarray(p.market_intensity_multiple) * (1.0 + p.risk_premium))
    mu, S = model._moments(p)
    gamma = float(p.risk_aversion)
    objective = lambda v: float(v @ mu - 0.5 * gamma * v @ S @ v)
    assert objective(w) > objective(wb)
    assert np.all(np.diag(S) > 0.0)
    off = ~np.eye(10, dtype=bool)
    assert np.all(S[off] > 0.0)
    # every name's model default probability is below the mean-intensity value the market uses
    pd = model.period_default_probability(p)
    assert np.all(pd < -np.expm1(-model.mean_intensity(p) / p.ppy))
''',
        notes="""The shot-noise state is simulated exactly (Poisson counts,
uniform arrival times, exponential marks) and the default draw uses the exact
integrated intensity of the period, so the only discretisation is the period
length. The market's quotes use the long-run mean intensity; the model's
closed-form survival includes both the stationary state and the new shots of
the period.""",
    ),
    dict(
        index=43,
        family="credit",
        slug="cdo-tranche-skew-relative-value",
        title="CDO Tranche-Skew Relative Value",
        summary="""Prices the four standard tranches (0-3, 3-6, 6-9 and 9-15%) of a
five-year collateralised debt obligation on an investment-grade ten-name
universe with a one-factor Student-t copula, computing the loss
distribution of every tranche exactly by enumerating the default subsets of
the pool under a quadrature over the common factor and the chi-square
mixing variable. The market quotes the same pool with the Gaussian copula
at the same asset correlation plus a premium that is large in the equity
tranche and small in the senior one; the base correlation implied by each
quote through the large-pool Vasicek formula is the market's skew, and
inverting the same formula on the model's fair spreads gives the skew the
model believes in. Heavy default clustering makes equity protection
cheaper and senior protection dearer than the Gaussian market thinks, so
a mean-variance book sells protection on the tranches whose quotes exceed
the model's expected loss the most per unit of risk and buys the senior
tranche, whose quote is below its expected loss, as the tail hedge; the
benchmark is an equal-weighted position in the four tranches on identical
default scenarios.""",
        math=r"""
**The pool.** Ten investment-grade obligors with Merton hazard rates $\lambda_k$,
exposures $w_k$ and loss given default $\delta$. Under the one-factor t-copula
with $\nu$ degrees of freedom and asset correlation $\rho$,
$X_k = (\sqrt\rho Z_0 + \sqrt{1-\rho} Z_k)/\sqrt{W/\nu}$ with $W \sim \chi^2_\nu$
and $\tau_k = -\ln(1 - t_\nu(X_k))/\lambda_k$, so that $P(\tau_k > t) = e^{-\lambda_k t}$
marginally; the Gaussian copula is the limit $\nu \to \infty$.

**Exact tranche pricing.** Given the factor $z = Z_0$ and the mixing variable
$w = W$, defaults are independent with
$p_k(z, w) = \Phi\big((t_\nu^{-1}(1-e^{-\lambda_k t})\sqrt{w/\nu} - \sqrt\rho z)/\sqrt{1-\rho}\big)$,
and with $2^{10}$ default subsets $D$ the expected tranche loss is the finite sum
$\mathbb{E}[L_{[a,d]}(t)] = \sum_D \prod_k p_k^{D_k}(1-p_k)^{1-D_k}\,\big[\min(L_D, d) - \min(L_D, a)\big]$,
integrated over $z$ (Gauss-Hermite) and $w$ (generalised Gauss-Laguerre). The fair
spread of tranche $j$ is the ratio of the discounted expected default leg to the
discounted expected premium leg on the quarterly grid, both per unit of tranche
notional.

**Market quotes and the base-correlation lens.** The market prices the same
pool with the Gaussian copula (the $\nu \to \infty$ limit of the same pricer) at
the same $\rho$ and adds a risk premium that is largest for the equity and
smallest for the senior tranche, $s^{mkt}_j = (1+\pi_j)\, s^{gauss}_j$ with
$\pi = (2.0, 1.0, 0.5, 0.25)$. The base correlation of a tranche is the
flat correlation that reprices its spread under the Gaussian large-pool Vasicek
formula
$L_j(t) = \mathbb{E}\big[\min(\delta\,\Phi(\tfrac{\Phi^{-1}(\bar p(t)) - \sqrt{\rho} z}{\sqrt{1-\rho}}), d_j) - \min(\cdot, a_j)\big]$
with the average default probability $\bar p(t)$; inverting it tranche by
tranche turns any set of spreads into a skew. The market's quotes and the
model's fair spreads imply different skews (for the mezzanine tranches the
inversion is not unique because their spread is hump-shaped in $\rho$).

**Allocation.** Mean-variance across the four tranches with weights that sum
to one and are bounded by $\pm w_{max}$: a positive weight sells protection
on the tranche (earning $s^{mkt}_j$ against the model's expected loss), a
negative weight buys it as a hedge. The tranche return moments are estimated
by the model's own t-copula simulation; the horizon is five years and the
pool is an investment-grade slice of the shared universe so that the
standard tranching is meaningful. The benchmark is equal-weighted across
tranches.
""",
        defaults=BC_BASE,
        params_doc=BC_DOC,
        imports="from scipy.optimize import brentq, minimize\nfrom scipy.special import gamma as gamma_fn, roots_genlaguerre\nfrom scipy.stats import norm, t as student_t",
        weights="long_short",
        risk_test=True,
        sweep=("correlation", [0.10, 0.20, 0.30, 0.50]),
        code=r'''
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()
LP_X, LP_W = np.polynomial.hermite_e.hermegauss(160)                          # finer rule for the kinked large-pool loss
LP_W = LP_W / LP_W.sum()
K_NAMES = 10
SUBSETS = ((np.arange(2 ** K_NAMES)[:, None] >> np.arange(K_NAMES)) & 1).astype(float)   # (1024, K)
GAUSSIAN_NU = 2000.0                                                           # t-copula with this nu is the Gaussian copula


def _hazard(p):
    """Annual default intensity of every obligor (Merton distance to default of the pool)."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    tau = float(p.horizon)
    dd = (-np.log(leverage) + (float(p.asset_drift) - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return -np.log1p(-np.clip(norm.cdf(-dd), 1e-10, 0.999)) / tau


def tranche_bounds(p):
    """Attachment and detachment points of every tranche."""
    return np.asarray(p.attach, dtype=float), np.asarray(p.detach, dtype=float)


def tranche_payoffs(p, loss):
    """Loss of every tranche for pool losses ``loss`` (array), shape (..., n_tranches), in pool-notional units."""
    a, d = tranche_bounds(p)
    loss = np.asarray(loss, dtype=float)[..., None]
    return np.clip(loss, a, d) - a


def subset_losses(p):
    """Pool loss of every default subset, shape (2^K,)."""
    ead = np.asarray(p.exposure, dtype=float) * float(p.lgd)
    return SUBSETS @ ead


def t_copula_nodes(nu):
    """Quadrature for the factor (Gauss-Hermite) and the chi-square mixing variable W (generalised Gauss-Laguerre on W/2)."""
    nu = float(nu)
    if nu >= GAUSSIAN_NU:                                                     # Gaussian limit: W / nu = 1
        return GH_X, GH_W, np.array([nu]), np.array([1.0])
    alpha = 0.5 * nu - 1.0
    x, w = roots_genlaguerre(24, alpha)
    return GH_X, GH_W, 2.0 * x, w / gamma_fn(alpha + 1.0)


def conditional_pd(p, t, z, w, nu=None):
    """Default probabilities by time t given factor z and mixing variable w; the result has shape (..., K)."""
    nu = float(p.nu) if nu is None else float(nu)
    rho = float(p.correlation)
    pd = -np.expm1(-_hazard(p) * t)
    scale = np.sqrt(np.asarray(w, dtype=float) / nu)[..., None]
    z = np.asarray(z, dtype=float)[..., None]
    return norm.cdf((student_t.ppf(pd, nu) * scale - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))


def expected_tranche_loss(p, t, nu=None):
    """Expected loss of every tranche at horizon t: exact subset enumeration under the t-copula (``nu`` overrides p.nu)."""
    zx, zw, wx, ww = t_copula_nodes(float(p.nu) if nu is None else nu)
    pay = tranche_payoffs(p, subset_losses(p))                                # (2^K, J)
    total = np.zeros(pay.shape[1])
    for iz, z in enumerate(zx):
        for iw, w in enumerate(wx):
            pd = np.clip(conditional_pd(p, t, z, w, nu), 1e-12, 1.0 - 1e-12)
            logp = SUBSETS @ np.log(pd) + (1.0 - SUBSETS) @ np.log1p(-pd)
            total += zw[iz] * ww[iw] * (np.exp(logp) @ pay)
    return total


def large_pool_loss(p, t, base_rho):
    """Expected tranche losses at horizon t under the Gaussian large-pool Vasicek model; ``base_rho`` is one correlation per tranche."""
    pd_bar = float(np.mean(-np.expm1(-_hazard(p) * t)))
    rho = np.broadcast_to(np.asarray(base_rho, dtype=float), np.asarray(p.attach).shape)
    k = norm.ppf(pd_bar)
    loss = float(p.lgd) * norm.cdf((k - np.sqrt(rho)[None, :] * LP_X[:, None]) / np.sqrt(1.0 - rho)[None, :])
    a, d = tranche_bounds(p)
    return LP_W @ (np.clip(loss, a, d) - a)


def fair_spread(p, expected_loss_fn):
    """Fair running spread of every tranche: discounted expected default leg over discounted expected premium leg, per unit of tranche notional."""
    T, ppy = int(p.T), int(p.ppy)
    dt = 1.0 / ppy
    r = float(p.risk_free)
    a, d = tranche_bounds(p)
    width = d - a
    losses = [expected_loss_fn((i + 1) * dt) for i in range(T)]
    prev = np.zeros(len(a))
    default_leg = np.zeros(len(a))
    premium_leg = np.zeros(len(a))
    for i in range(T):
        df = np.exp(-r * (i + 1) * dt)
        default_leg += df * (losses[i] - prev) / width
        premium_leg += df * dt * (1.0 - prev / width)
        prev = losses[i]
    return default_leg / np.maximum(premium_leg, 1e-12), losses[-1]


_SPREAD_CACHE: dict = {}


def _spread_key(p):
    return (float(p.nu), float(p.correlation), tuple(map(float, np.atleast_1d(p.risk_premium))), tuple(map(float, p.exposure)), tuple(map(float, p.attach)),
            tuple(map(float, p.detach)), int(p.T), int(p.ppy), float(p.risk_free))


def model_spreads(p):
    """Fair spreads and terminal expected losses under the model's t-copula (cached)."""
    key = ("t",) + _spread_key(p)
    if key not in _SPREAD_CACHE:
        _SPREAD_CACHE[key] = fair_spread(p, lambda t: expected_tranche_loss(p, t))
    return _SPREAD_CACHE[key]


def gaussian_spreads(p):
    """Fair spreads of the same pool under the Gaussian copula at the same correlation: the market's pricing model (cached)."""
    key = ("gauss",) + _spread_key(p)
    if key not in _SPREAD_CACHE:
        _SPREAD_CACHE[key] = fair_spread(p, lambda t: expected_tranche_loss(p, t, GAUSSIAN_NU))
    return _SPREAD_CACHE[key]


def market_quotes(p):
    """Market quotes: the Gaussian-copula fair spreads plus a proportional risk premium (cached)."""
    key = ("mkt",) + _spread_key(p)
    if key not in _SPREAD_CACHE:
        fair, terminal = gaussian_spreads(p)
        _SPREAD_CACHE[key] = ((1.0 + np.asarray(p.risk_premium, dtype=float)) * fair, terminal)
    return _SPREAD_CACHE[key]


def implied_base_correlation(p, spreads):
    """Base correlation of every tranche: the flat large-pool correlation that reprices ``spreads`` (clamped to [0.001, 0.99]).

    The mezzanine spreads are hump-shaped in the correlation, so their inversion is not unique;
    the root bracketed on [0.001, 0.99] is returned when one exists and the nearer end otherwise.
    """
    spreads = np.asarray(spreads, dtype=float)
    out = []
    for j in range(spreads.size):
        def gap(rho, j=j):
            fair, _ = fair_spread(p, lambda t: large_pool_loss(p, t, np.full(len(p.attach), rho)))
            return fair[j] - spreads[j]
        lo, hi = 0.001, 0.99
        try:
            out.append(brentq(gap, lo, hi, xtol=1e-6))
        except ValueError:
            out.append(lo if abs(gap(lo)) < abs(gap(hi)) else hi)
    return np.array(out)


def default_times(p, rng, n):
    """Default times of every obligor on n scenarios under the one-factor t-copula."""
    nu, rho = float(p.nu), float(p.correlation)
    z0 = rng.standard_normal((n, 1))
    w = rng.chisquare(nu, size=(n, 1))
    zk = rng.standard_normal((n, K_NAMES))
    x = (np.sqrt(rho) * z0 + np.sqrt(1.0 - rho) * zk) / np.sqrt(w / nu)
    u = np.clip(student_t.cdf(x, nu), 1e-12, 1.0 - 1e-12)
    return -np.log1p(-u) / _hazard(p)[None, :]


def tranche_returns(p, rng, n):
    """Per-period returns of one unit of tranche notional at the market quotes, shape (T, n, J)."""
    T, ppy = int(p.T), int(p.ppy)
    dt = 1.0 / ppy
    tau = default_times(p, rng, n)
    ead = np.asarray(p.exposure, dtype=float) * float(p.lgd)
    a, d = tranche_bounds(p)
    width = d - a
    quotes = market_quotes(p)[0]
    out = np.zeros((T, n, len(a)))
    prev = np.zeros((n, len(a)))
    for i in range(T):
        loss = tranche_payoffs(p, (tau <= (i + 1) * dt).astype(float) @ ead)
        remaining = 1.0 - prev / width
        out[i] = quotes * dt * remaining - (loss - prev) / width
        prev = loss
    return out


_PILOT_CACHE: dict = {}


_WEIGHT_CACHE: dict = {}


def optimal_weights(p):
    """Long/short mean-variance weights across the tranches: max_w  w'mu - (gamma/2) w'Sigma w.

    Solved with SLSQP subject to sum(w) = 1 and -max_weight <= w_j <= max_weight; a positive
    weight sells protection on the tranche, a negative one buys it as a hedge.
    """
    key = (float(p.nu), float(p.correlation), float(p.risk_aversion), float(p.max_weight), tuple(map(float, np.atleast_1d(p.risk_premium))))
    if key in _WEIGHT_CACHE:
        return _WEIGHT_CACHE[key]
    mu, S = _moments(p)
    K = mu.size
    gamma = float(p.risk_aversion)
    cap = float(p.max_weight)

    def neg_utility(w):
        return -(w @ mu - 0.5 * gamma * (w @ S @ w))

    def grad(w):
        return -(mu - gamma * (S @ w))

    res = minimize(
        neg_utility,
        np.array([cap] + [(1.0 - cap) / (K - 1)] * (K - 1)),
        jac=grad,
        method="SLSQP",
        bounds=[(-cap, cap)] * K,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                      "jac": lambda w: np.ones(K)}],
        options={"maxiter": 400, "ftol": 1e-12},
    )
    w = res.x if res.success else np.full(K, 1.0 / K)
    w = np.nan_to_num(w, nan=0.0)
    w = w / w.sum() if abs(w.sum()) > 1e-9 else np.full(K, 1.0 / K)
    _WEIGHT_CACHE[key] = w
    return w


def _moments(p):
    """Per-period tranche moments estimated by the model's own t-copula simulation at the market quotes."""
    key = (int(p.pilot_paths), int(p.pilot_seed), float(p.nu), float(p.correlation), tuple(map(float, np.atleast_1d(p.risk_premium))))
    if key in _PILOT_CACHE:
        return _PILOT_CACHE[key]
    rng = np.random.default_rng(int(p.pilot_seed))
    ret = tranche_returns(p, rng, int(p.pilot_paths))
    mu = ret.mean(axis=(0, 1))
    flat = ret.reshape(-1, ret.shape[-1])
    S = np.atleast_2d(np.cov(flat.T))
    S += np.diag(np.diag(S)) * 1e-6 + 1e-10
    _PILOT_CACHE[key] = (mu, S)
    return mu, S


def simulate(p, rng):
    """Long/short protection book across the tranches versus the equal-weighted protection-selling book."""
    w = optimal_weights(p)
    J = w.size
    n = int(p.n_paths)
    wb = np.full(J, 1.0 / J)
    ret = tranche_returns(p, rng, n)
    fair, _ = model_spreads(p)
    gauss, _ = gaussian_spreads(p)
    quotes, _ = market_quotes(p)
    implied_model = implied_base_correlation(p, fair)
    implied_market = implied_base_correlation(p, quotes)
    return Outcome(
        r=ret @ w,
        rb=ret @ wb,
        w=w,
        extra={
            "model_equity_spread": float(fair[0]),
            "gaussian_equity_spread": float(gauss[0]),
            "market_equity_spread": float(quotes[0]),
            "model_senior_spread": float(fair[-1]),
            "gaussian_senior_spread": float(gauss[-1]),
            "market_senior_spread": float(quotes[-1]),
            "model_implied_base_corr_equity": float(implied_model[0]),
            "market_implied_base_corr_equity": float(implied_market[0]),
            "model_implied_base_corr_senior": float(implied_model[-1]),
            "market_implied_base_corr_senior": float(implied_market[-1]),
        },
    )
''',
        extra_tests=r'''
def test_the_exact_pricing_partitions_the_pool_and_matches_monte_carlo() -> None:
    p = model.Params()
    loss = np.linspace(0.0, 0.25, 26)
    pay = model.tranche_payoffs(p, loss)
    assert np.allclose(pay.sum(axis=1), np.minimum(loss, p.detach[-1]))
    assert np.all(np.diff(pay, axis=0) >= -1e-12)                       # each tranche loss is monotone in the pool loss
    assert np.isclose(model.subset_losses(p).max(), sum(p.exposure) * p.lgd)
    exact = model.expected_tranche_loss(p, 5.0)
    pool_el = float(np.asarray(p.exposure) @ -np.expm1(-model._hazard(p) * 5.0)) * p.lgd
    assert 0.85 * pool_el <= exact.sum() <= pool_el + 1e-9               # the tranches cover losses up to the last detachment
    rng = np.random.default_rng(11)
    tau = model.default_times(p, rng, 40000)
    mc = model.tranche_payoffs(p, (tau <= 5.0).astype(float) @ (np.asarray(p.exposure) * p.lgd)).mean(axis=0)
    assert np.allclose(mc, exact, rtol=0.08, atol=2e-5)
    # the large-pool Vasicek formula: with independent names the loss is deterministic, and the quadrature
    # reproduces a Monte-Carlo integration of the same conditional loss at moderate correlations
    pd_bar = float(np.mean(-np.expm1(-model._hazard(p) * 5.0)))
    assert np.allclose(model.large_pool_loss(p, 5.0, np.full(4, 1e-4)), model.tranche_payoffs(p, p.lgd * pd_bar), atol=1e-4)
    z = np.random.default_rng(5).standard_normal(400000)
    k = model.norm.ppf(pd_bar)
    for rho in (0.05, 0.3, 0.5, 0.8):
        loss = p.lgd * model.norm.cdf((k - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))
        mc = model.tranche_payoffs(p, loss).mean(axis=0)
        assert np.allclose(mc, model.large_pool_loss(p, 5.0, np.full(4, rho)), rtol=0.05, atol=1e-5)


def test_the_t_copula_prices_a_skew_the_gaussian_market_misses() -> None:
    p = model.Params()
    fair, _ = model.model_spreads(p)
    gauss, _ = model.gaussian_spreads(p)
    quotes, _ = model.market_quotes(p)
    assert np.all(np.diff(fair) < 0.0) and np.all(np.diff(quotes) < 0.0)      # the equity tranche pays most
    assert np.allclose(quotes, gauss * (1.0 + np.asarray(p.risk_premium)))
    assert fair[0] < 0.95 * gauss[0]                                           # clustering makes equity protection cheaper ...
    assert fair[-1] > 1.1 * gauss[-1]                                          # ... and senior protection dearer
    assert quotes[0] > fair[0] and quotes[-1] < fair[-1]                       # the equity is cheap to sell, the senior dear
    w = model.optimal_weights(p)
    assert w[0] > 0.0 and w[1] >= 0.0 and w[-1] <= w[0]                        # the book sells the junior tranches
    # the base-correlation inversion round-trips on large-pool spreads where it is unique (equity and senior)
    lp, _ = model.fair_spread(p, lambda t: model.large_pool_loss(p, t, np.full(4, p.correlation)))
    implied = model.implied_base_correlation(p, lp)
    assert abs(implied[0] - p.correlation) < 0.01 and abs(implied[-1] - p.correlation) < 0.01
    assert model.implied_base_correlation(p, fair)[0] > p.correlation          # repricing the cheap equity needs a higher correlation
    # the Gaussian copula really is the nu -> infinity limit of the same pricer
    wide = model.Params(**{**model.DEFAULTS, "nu": 200.0})
    assert np.allclose(model.expected_tranche_loss(wide, 5.0), model.expected_tranche_loss(p, 5.0, model.GAUSSIAN_NU), rtol=0.05)
''',
        notes="""The exact pricer enumerates the 2^10 default subsets of the pool on a
40 x 24 node quadrature over the factor and the chi-square mixing variable,
and the Gaussian copula enters as the nu -> infinity limit of the same
pricer, so the only difference between the model and the market's pricing
model is the copula (plus the premium). The implied base correlations are
diagnostics computed with the large-pool Vasicek formula and are not used in
the allocation. Weights are long/short: a positive weight sells protection,
a negative one buys it, so the book can hold the senior tranche as a hedge.""",
    ),
]
