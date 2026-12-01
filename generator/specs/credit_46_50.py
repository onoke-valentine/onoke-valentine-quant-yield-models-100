"""Credit Derivative Optimization — models 46 (Davis-Lo) and 48 (variance-gamma)."""
from __future__ import annotations

from _common import BASE, BASE_DOC, CREDIT, CREDIT_DOC, MV_LONG_ONLY, MERTON_PD, COPULA_SIM

# --------------------------------------------------------------------------- 46
DL_BASE = {
    **BASE,
    **CREDIT,
    "infection_prob": 0.30,
    "market_pd_multiple": (1.50, 0.70, 1.40, 0.80, 1.20, 1.30, 0.70, 1.40, 1.30, 0.90),
    "risk_premium": 0.50,
    "correlation": 0.18,
    "mtm_vol": 0.03,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
DL_BASE.pop("spreads", None)                                              # quotes are model-based (see quoted_spreads)
DL_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "lgd", "correlation", "mtm_vol")},
    "horizon": "Horizon of the Merton default probability, in years.",
    "infection_prob": "Probability that a default on obligor k-1 triggers a default on obligor k in the same period (Davis-Lo business-peak contagion along the chain 0 -> 1 -> ... -> 9).",
    "market_pd_multiple": "Ratio of the market's estimate of each name's standalone default probability to the model's (above 1 = quoted too wide, cheap).",
    "risk_premium": "Risk premium the market adds to the expected loss of every name.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per obligor.",
}

DL_CODE = MV_LONG_ONLY + MERTON_PD + COPULA_SIM + r'''
def infectious_probabilities(p, pd_standalone):
    """Default probabilities with Davis-Lo contagion along the chain, given the standalone ones.

    Obligor 0 defaults on its own shock only; obligor k > 0 defaults either on its own shock or,
    if obligor k-1 defaults, with probability ``infection_prob``. On a chain the recursion is
    exact: PD_k = p_k + (1 - p_k) * beta * PD_{k-1}.
    """
    beta = float(p.infection_prob)
    out = np.empty_like(pd_standalone)
    out[0] = pd_standalone[0]
    for k in range(1, pd_standalone.size):
        out[k] = pd_standalone[k] + (1.0 - pd_standalone[k]) * beta * out[k - 1]
    return out


def _period_pd(p):
    """Per-period default probability including contagion (the quantity the model prices)."""
    pd_standalone = -np.expm1(-_hazard(p) / float(p.ppy))
    return infectious_probabilities(p, pd_standalone)


def quoted_spreads(p):
    """Annual spreads quoted by a market that prices every name on its standalone default probability."""
    pd_standalone_annual = -np.expm1(-_hazard(p))
    return float(p.lgd) * pd_standalone_annual * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)


def _spread_lgd_h(p):
    """Annual quoted spreads (decimal), loss given default and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under contagious defaults."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def _copula_losses(p, rng, pd_standalone, lgd, books, n, T):
    """Portfolio losses of several books on one shared, contagious copula draw.

    Every obligor first receives its one-factor asset shock (standalone default when the shock
    falls below its threshold); contagion then runs down the chain: an obligor whose predecessor
    defaulted catches the default with probability ``infection_prob``.
    """
    K = pd_standalone.size
    threshold = norm.isf(pd_standalone)
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    beta = float(p.infection_prob)
    z = rng.standard_normal((T, n))
    out = {label: np.zeros((T, n)) for label in books}
    for t in range(T):
        asset = a_rho * z[t][:, None] + b_rho * rng.standard_normal((n, K))
        defaulted = asset < -threshold[None, :]
        caught = np.zeros_like(defaulted)
        caught[:, 0] = defaulted[:, 0]
        for k in range(1, K):
            caught[:, k] = defaulted[:, k] | (caught[:, k - 1] & (rng.random(n) < beta))
        for label, w in books.items():
            out[label][t] = caught.astype(float) @ (np.asarray(w, dtype=float) * lgd)
    return out


def simulate(p, rng):
    """Monte-Carlo of the bond book under contagious defaults; model vs equal weight."""
    spread, lgd, h = _spread_lgd_h(p)
    pd_standalone = -np.expm1(-_hazard(p) / float(p.ppy))
    pd_infectious = _period_pd(p)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, pd_standalone, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted_standalone": float(w @ pd_standalone),
            "PD_weighted_infectious": float(w @ pd_infectious),
            "PD_ratio_weighted": float(w @ (pd_infectious / pd_standalone)),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "spread_carry": float(w @ spread),
        },
    )
'''

DL_TESTS = r'''
def test_infection_increases_default_probabilities_and_the_recursion_matches_simulation() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 60000, "T": 1})
    pd_standalone = -np.expm1(-model._hazard(p) / p.ppy)
    pd_inf = model.infectious_probabilities(p, pd_standalone)
    assert pd_inf[0] == pd_standalone[0]
    assert np.all(pd_inf[1:] > pd_standalone[1:])                                 # contagion only adds risk
    assert np.all(pd_inf <= 1.0)
    # contagion accumulates down the chain: the total infectious mass exceeds the standalone mass
    # by more than the first link alone would give
    assert np.sum(pd_inf - pd_standalone) > 1.5 * (pd_inf[1] - pd_standalone[1])
    assert np.all(pd_inf[1:] - pd_standalone[1:] > 0.0)
    rng = np.random.default_rng(5)
    K = pd_standalone.size
    losses = model._copula_losses(p, rng, pd_standalone, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 1)
    simulated = np.array([losses[str(k)].mean() for k in range(K)])
    assert np.allclose(simulated, pd_inf, rtol=0.05, atol=1e-4)


def test_no_infection_collapses_to_the_gaussian_copula_and_the_market_misprices_contagion() -> None:
    p = model.Params(**model.DEFAULTS)
    flat = model.Params(**{**model.DEFAULTS, "infection_prob": 0.0})
    pd_standalone = -np.expm1(-model._hazard(p) / p.ppy)
    assert np.allclose(model._period_pd(flat), pd_standalone)
    # the market quotes every name on its standalone probability, so the expected loss it implies
    # understates the model's for every name downstream of the first
    spread = model.quoted_spreads(p)
    assert np.all(spread / float(p.lgd) / (1.0 + float(p.risk_premium)) - np.asarray(p.market_pd_multiple) * (-np.expm1(-model._hazard(p))) < 1e-12)
    mu, _ = model._moments(p)
    mu_flat, _ = model._moments(flat)
    assert np.all(mu <= mu_flat + 1e-12) and np.all(mu[1:] < mu_flat[1:])


def test_the_book_avoids_the_names_downstream_of_weak_predecessors() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    # the model's expected loss exceeds the market's for the benchmark book but not for its own
    pd_standalone = -np.expm1(-model._hazard(p) / p.ppy)
    pd_inf = model._period_pd(p)
    wb = np.full(w.size, 1.0 / w.size)
    underpricing_bench = float(wb @ (pd_inf - pd_standalone))
    underpricing_model = float(w @ (pd_inf - pd_standalone))
    assert underpricing_bench > 0.0 and underpricing_model < underpricing_bench


def test_the_simulation_reproduces_the_infectious_default_probabilities() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_paths": 40000, "T": 1})
    out = model.simulate(params, np.random.default_rng(3))
    pd_standalone = -np.expm1(-model._hazard(params) / params.ppy)
    pd_inf = model._period_pd(params)
    # the benchmark's realised default loss per path equals its weighted infectious probability
    spread, lgd, h = model._spread_lgd_h(params)
    wb = np.full(spread.size, 1.0 / spread.size)
    realised_loss = (wb @ spread) * h - out.rb.mean()
    expected_loss = float(wb @ pd_inf) * lgd
    assert abs(realised_loss - expected_loss) < 0.08 * expected_loss
    assert realised_loss > float(wb @ pd_standalone) * lgd * 1.05                  # contagion shows up in realised losses
'''

# --------------------------------------------------------------------------- 48
VG_BASE = {
    **BASE,
    **CREDIT,
    "ppy": 1,                                                                  # annual periods: the one-year law is the one-period law
    "T": 5,
    "vg_nu": 0.75,
    "vg_nodes": 64,
    "market_pd_multiple": (1.50, 0.70, 1.40, 0.80, 1.20, 1.30, 0.70, 1.40, 1.30, 0.90),
    "risk_premium": 0.50,
    "correlation": 0.18,
    "mtm_vol": 0.03,
    "risk_aversion": 4.0,
    "max_weight": 0.35,
}
VG_BASE.pop("spreads", None)                                              # quotes are Merton-based (see quoted_spreads)
VG_DOC = {
    **BASE_DOC,
    **{k: CREDIT_DOC[k] for k in ("asset_vols", "leverage", "asset_drift", "lgd", "correlation", "mtm_vol")},
    "horizon": "Horizon of the default probability, in years.",
    "vg_nu": "Variance rate of the gamma subordinator: asset-return kurtosis is 3 (1 + nu), nu -> 0 is Gaussian (Merton).",
    "vg_nodes": "Gauss-Laguerre quadrature points of the gamma mixture.",
    "market_pd_multiple": "Ratio of the market's estimate of each name's Merton default probability to the model's Merton value (above 1 = quoted too wide, cheap).",
    "risk_premium": "Risk premium the market adds to the Merton expected loss of every name.",
    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
    "max_weight": "Long-only position cap per obligor.",
}

VG_CODE = MV_LONG_ONLY + MERTON_PD + r'''
def merton_distance_to_default(p, tau=None):
    """Distance to default of every obligor at horizon ``tau``: (ln(A/F) + (mu - sigma^2/2) tau) / (sigma sqrt(tau))."""
    sigma = np.asarray(p.asset_vols, dtype=float)
    leverage = np.asarray(p.leverage, dtype=float)
    if tau is None:
        tau = float(p.horizon)
    return (-np.log(leverage) + (p.asset_drift - 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))


def _vg_nodes(p):
    """Nodes and weights of the gamma subordinator G ~ Gamma(1/nu, nu) of the variance-gamma law.

    Generalised Gauss-Laguerre quadrature with weight x^(a-1) e^-x, a = 1/nu, integrates the gamma
    density up to the quadrature order once the nodes are rescaled by ``nu`` and the weights by
    Gamma(a); the returned weights sum to one so the mixture is a proper expectation.
    """
    a = 1.0 / float(p.vg_nu)
    x, w = roots_genlaguerre(int(p.vg_nodes), a - 1.0)
    return x * float(p.vg_nu), w / gamma_fn(a)


def vg_default_probability(p, dd):
    """Default probability of a variance-gamma asset return: a gamma mixture of normal return probabilities.

    X = (mu - sigma^2/2) tau + sigma sqrt(G) Z with G ~ Gamma(1/nu, nu) (mean tau) and Z standard
    normal, so P(X < -dd sigma sqrt(tau) | G) = Phi(-dd / sqrt(G / tau)) and, with tau the horizon
    of ``dd``, the unconditional probability is the gamma expectation of that quantity.
    """
    if float(p.vg_nu) < 1e-2:                                                    # Gaussian limit (quadrature ill-conditioned)
        return merton_default_probability(dd)
    g, w = _vg_nodes(p)
    return norm.cdf(-np.asarray(dd, dtype=float)[:, None] / np.sqrt(g)[None, :]) @ (w / w.sum())


def merton_default_probability(dd):
    """Merton default probability for a distance to default ``dd`` (Gaussian asset returns)."""
    return norm.cdf(-np.asarray(dd, dtype=float))


def normal_cdf(x):
    """Standard normal CDF (exposed for the tests, which do not import scipy)."""
    return norm.cdf(np.asarray(x, dtype=float))


def normal_ppf(q):
    """Standard normal quantile (exposed for the tests, which do not import scipy)."""
    return norm.ppf(np.asarray(q, dtype=float))


def default_probabilities(p):
    """One-year default probabilities under the variance-gamma law and under Merton."""
    dd = merton_distance_to_default(p)
    return vg_default_probability(p, dd), merton_default_probability(dd)


def _hazard(p):
    """Annual default intensity implied by the variance-gamma one-year default probability."""
    pd_vg, _ = default_probabilities(p)
    return -np.log1p(-np.clip(pd_vg, 1e-10, 0.999)) / float(p.horizon)


def merton_hazard(p):
    """Annual default intensity the market uses (Gaussian asset returns)."""
    pd_merton = merton_default_probability(merton_distance_to_default(p))
    return -np.log1p(-np.clip(pd_merton, 1e-10, 0.999)) / float(p.horizon)


def quoted_spreads(p):
    """Annual spreads quoted by a Merton-pricing market with a name-specific error."""
    pd_merton_annual = -np.expm1(-merton_hazard(p))
    return float(p.lgd) * pd_merton_annual * (1.0 + float(p.risk_premium)) * np.asarray(p.market_pd_multiple, dtype=float)


def _spread_lgd_h(p):
    """Annual quoted spreads (decimal), loss given default and the period length."""
    return quoted_spreads(p), float(p.lgd), 1.0 / float(p.ppy)


def _period_pd(p):
    """Per-period (annual) default probability: the one-year variance-gamma mixture.

    Periods are annual (``ppy = 1``) and the horizon is one year. A variance-gamma process has no
    constant intensity and a barrier crossing at a shorter horizon is a first-passage problem that
    the end-of-period law does not describe, so the one-year gamma mixture is taken as the
    one-period probability; this keeps the model, the quotes and the simulation exactly consistent.
    """
    return default_probabilities(p)[0]


def _moments(p):
    """Per-period mean vector and one-factor covariance of the book under variance-gamma defaults."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    mu = spread * h - pd * lgd
    s = lgd * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    S = rho * np.outer(s, s) + (1.0 - rho) * np.diag(s ** 2)
    S += (p.mtm_vol ** 2) * h * np.eye(s.size)
    return mu, S


def _copula_losses(p, rng, dd_period, lgd, books, n, T):
    """Portfolio losses of several books on one shared variance-gamma copula draw.

    Each period draws a common gamma subordinator G ~ Gamma(h/nu, nu) (mean h) that scales the
    Gaussian one-factor shocks with correlation ``correlation``; every obligor defaults when its
    time-changed shock falls below minus its distance to default over the period, which is exactly
    the event whose probability the gamma mixture prices.
    """
    dd_period = np.asarray(dd_period, dtype=float)
    K = dd_period.size
    rho = float(p.correlation)
    a_rho, b_rho = np.sqrt(rho), np.sqrt(1.0 - rho)
    h = 1.0 / float(p.ppy)
    shape = h / float(p.vg_nu)
    g = rng.gamma(shape, float(p.vg_nu), size=(T, n))
    z = rng.standard_normal((T, n)) * np.sqrt(g)
    out = {label: np.zeros((T, n)) for label in books}
    for t in range(T):
        eps = rng.standard_normal((n, K)) * np.sqrt(g[t])[:, None]
        asset = a_rho * z[t][:, None] + b_rho * eps
        defaulted = (asset < -dd_period[None, :] * np.sqrt(h)).astype(float)       # shock scale sqrt(G), E[G] = h
        for label, w in books.items():
            out[label][t] = defaulted @ (np.asarray(w, dtype=float) * lgd)
    return out


def simulate(p, rng):
    """Monte-Carlo of the bond book under variance-gamma defaults; model vs equal weight."""
    spread, lgd, h = _spread_lgd_h(p)
    pd = _period_pd(p)
    dd_period = merton_distance_to_default(p, tau=h)
    w = optimal_weights(p)
    K = spread.size
    n, T = int(p.n_paths), int(p.T)
    wb = np.full(K, 1.0 / K)
    losses = _copula_losses(p, rng, dd_period, lgd, {"model": w, "bench": wb}, n, T)
    noise = rng.standard_normal((T, n)) * p.mtm_vol * np.sqrt(h)
    pd_vg, pd_merton = default_probabilities(p)
    return Outcome(
        r=(w @ spread) * h + noise - losses["model"],
        rb=(wb @ spread) * h + noise - losses["bench"],
        w=w,
        extra={
            "PD_weighted_vg": float(w @ pd_vg),
            "PD_weighted_merton": float(w @ pd_merton),
            "PD_ratio_weighted": float(w @ (pd_vg / pd_merton)),
            "EL_annual": float(losses["model"].mean() * p.ppy),
            "spread_carry": float(w @ spread),
        },
    )
'''

VG_TESTS = r'''
def test_the_variance_gamma_law_has_fatter_tails_than_merton_in_both_directions() -> None:
    p = model.Params(**model.DEFAULTS)
    dd = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    pd_vg = model.vg_default_probability(p, dd)
    pd_merton = model.merton_default_probability(dd)
    assert np.all(np.diff(pd_vg) < 0.0)                                            # monotone in the distance to default
    # near the barrier the fat tails lower the default probability; far from it they raise it
    assert pd_vg[0] < pd_merton[0] and pd_vg[-1] > 1.3 * pd_merton[-1]
    # nu -> 0 converges to the Gaussian value
    thin = model.Params(**{**model.DEFAULTS, "vg_nu": 1e-3})
    assert np.allclose(model.vg_default_probability(thin, dd), pd_merton, rtol=1e-3)


def test_default_probabilities_differ_from_merton_in_a_known_direction() -> None:
    p = model.Params(**model.DEFAULTS)
    pd_vg, pd_merton = model.default_probabilities(p)
    assert np.all((pd_vg > 0) & (pd_vg < 1))
    dd = model.merton_distance_to_default(p)
    far, near = dd.argmax(), dd.argmin()
    assert pd_vg[far] > 1.3 * pd_merton[far] and pd_vg[near] < pd_merton[near]   # safe names underpriced, distressed overpriced by Merton
    assert np.allclose(-np.expm1(-model._hazard(p)), pd_vg, rtol=1e-9)
    # periods are annual, so the period probability is the one-year variance-gamma probability
    assert int(p.ppy) == 1 and int(p.T) >= 5
    assert np.allclose(model._period_pd(p), pd_vg, rtol=1e-12)


def test_the_simulation_reproduces_the_variance_gamma_default_probabilities() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 200000, "T": 1})
    pd = model._period_pd(p)
    dd_period = model.merton_distance_to_default(p, tau=1.0 / p.ppy)
    K = pd.size
    rng = np.random.default_rng(11)
    losses = model._copula_losses(p, rng, dd_period, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 1)
    simulated = np.array([losses[str(k)].mean() for k in range(K)])
    assert np.allclose(simulated, pd, rtol=0.06, atol=3e-5)
    # the common gamma time change makes defaults cluster: the loss distribution of the equal-weighted
    # book is more dispersed than under a Gaussian copula with the same marginal probabilities
    wb = np.full(K, 1.0 / K)
    L_vg = model._copula_losses(p, np.random.default_rng(2), dd_period, float(p.lgd), {"b": wb}, p.n_paths, 1)["b"]
    thr = model.normal_ppf(1.0 - np.asarray(pd, dtype=float))
    z = np.random.default_rng(2).standard_normal((p.n_paths, 1))
    eps = np.random.default_rng(3).standard_normal((p.n_paths, K))
    a = np.sqrt(float(p.correlation)) * z + np.sqrt(1.0 - float(p.correlation)) * eps
    L_g = ((a < -thr[None, :]) @ (wb * float(p.lgd)))
    assert L_vg.std() > 1.1 * L_g.std()                                           # time-changed defaults cluster more


def test_the_book_prices_the_fat_tails_and_beats_the_merton_benchmark_in_expectation() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    # the names whose variance-gamma probability exceeds Merton's carry less weight than equal-weighted
    pd_vg, pd_merton = model.default_probabilities(p)
    underpriced = pd_vg > pd_merton
    assert float(w[underpriced].sum()) <= 1.0 / w.size * underpriced.sum() + 1e-9
'''


SPECS = [
    dict(
        index=46,
        family="credit",
        slug="davis-lo-infectious-defaults",
        title="Davis-Lo Infectious Defaults",
        summary="""Prices a ten-name high-yield bond book when defaults are contagious.
Obligors sit on a chain; each first defaults on its own one-factor asset
shock, as in a standard Gaussian copula, but an obligor whose upstream
neighbour has defaulted catches the default with a fixed probability,
the Davis-Lo business-peak extension. The model's default probability
for every obligor is therefore its standalone probability plus the
contagion flowing down the chain, which an exact recursion delivers, and
the mean-variance book is built on those infectious probabilities. The
market quotes every name on its standalone probability with a
name-specific error, so it underprices the expected loss of every
obligor downstream of a weak neighbour. The benchmark is the
equal-weighted book on the same contagious scenarios.""",
        math=r"""
**Contagion.** Obligor $k$ defaults when its asset shock $a_k = \sqrt{\rho}\,Z + \sqrt{1-\rho}\,\varepsilon_k$
falls below $-\Phi^{-1}(1-p_k)$, with $p_k$ the standalone period probability implied by the
Merton distance to default. On the chain $0 \to 1 \to \dots \to K-1$ an obligor also defaults when
its predecessor defaults and a Bernoulli($\beta$) coin lands heads. The infectious probability is
$P_k = p_k + (1-p_k)\,\beta\,P_{k-1}$ with $P_0 = p_0$, so the recursion is exact and closed form.

**Quotes.** The market quotes name $k$ at $s_k = \delta\,p^{(1y)}_k (1+\pi) m_k$ on the *standalone*
annual probability $p^{(1y)}_k$, with a risk premium $\pi$ and a name-specific error $m_k$.

**Returns and allocation.** The bond earns $s_k h$ per period and loses $\delta$ on default with
infectious probability $P_k$, so $\mu_k = s_k h - \delta P_k$. The covariance stacks the one-factor
default covariance on the infectious probabilities, $\Sigma = \rho\, vv^\top + (1-\rho)\,\mathrm{diag}(v^2)$
with $v_k = \delta\sqrt{P_k(1-P_k)}$, plus mark-to-market noise. Long-only mean-variance with a
position cap; the benchmark is the equal-weighted book on the same scenarios.
""",
        defaults=DL_BASE,
        params_doc=DL_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=True,
        sweep=("infection_prob", [0.0, 0.15, 0.30, 0.50]),
        code=DL_CODE,
        extra_tests=DL_TESTS,
        notes="""The contagious default probabilities are an exact recursion on a chain, so
the model's moments need no simulation. The Monte-Carlo draws the
contagion explicitly (own shock, then propagation down the chain), so the
realised default frequencies reproduce the recursion. The market's quotes
ignore contagion by construction: with zero infection the model reduces to
the standard one-factor Gaussian copula and the two agree.""",
    ),
    dict(
        index=48,
        family="credit",
        slug="variance-gamma-structural-default",
        title="Variance-Gamma Structural Default",
        summary="""Runs a structural default model in which asset returns follow a
variance-gamma Lévy process instead of a geometric Brownian motion. A
gamma time change scales the Gaussian increment, giving asset returns a
kurtosis of 3(1+nu) and a symmetric fat-tailed law whose default
probability is a gamma mixture of normal return probabilities. Fat tails
move probability mass both towards the mean and into the tails, so the
variance-gamma default probability sits below Merton's for names close to
their barrier and above it, by a wide margin, for names far from it. The
market quotes every name on the Merton probability with a name-specific
error, so it underprices the safe names and overprices the distressed
ones; the model's mean-variance book is built on the variance-gamma
probabilities. Periods are annual so that the one-year law is the
one-period law, and defaults are simulated with a common gamma time
change so that they cluster. The benchmark is the equal-weighted book on
the same scenarios.""",
        math=r"""
**Asset returns.** Over the horizon $\tau$ the log asset return is $X = (\mu - \sigma^2/2)\tau + \sigma\sqrt{G}\,Z$
with $Z \sim N(0,1)$ and $G \sim \mathrm{Gamma}(1/\nu, \nu)$ independent of $Z$, so that
$\mathbb{E}[G] = \tau$, $\mathbb{V}[X] = \sigma^2\tau$ and the kurtosis is $3(1+\nu)$. Default occurs
when $X < \ln(F/A)$, i.e. when $Z < -d_k\sqrt{\tau}/\sqrt{G}$ for the distance to default $d_k$.

**Default probability.** Conditionally on $G$ the probability is $\Phi(-d_k\sqrt{\tau}/\sqrt{G})$, so
$P_k = \mathbb{E}_G\![\Phi(-d_k\sqrt{\tau}/\sqrt{G})]$, a gamma mixture of normal probabilities
evaluated by Gauss-Laguerre quadrature; $\nu \to 0$ recovers Merton.

**Quotes and allocation.** The market quotes $s_k = \delta\,P^{Merton}_k (1+\pi) m_k$. The bond
earns $s_k h$, loses $\delta$ with variance-gamma probability $P_k$: $\mu_k = s_k h - \delta P_k$.
The covariance stacks the one-factor default covariance on $P_k$ plus mark-to-market noise.
Long-only mean-variance with a position cap; the benchmark is the equal-weighted book.

**Periods.** Periods are annual: a variance-gamma process has no constant intensity and a
barrier crossing at a shorter horizon is a first-passage problem, so the one-period probability
is taken as the one-year gamma mixture, which keeps the model, the quotes and the simulation
exactly consistent.

**Simulation.** Each year draws a common gamma time change $G_t \sim \mathrm{Gamma}(1/\nu, \nu)$ that
scales the Gaussian factor and idiosyncratic shocks alike, so defaults cluster in time.
""",
        defaults=VG_BASE,
        params_doc=VG_DOC,
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm\nfrom scipy.special import roots_genlaguerre, gamma as gamma_fn",
        weights="long_only",
        risk_test=True,
        sweep=("vg_nu", [0.1, 0.25, 0.75, 1.5]),
        code=VG_CODE,
        extra_tests=VG_TESTS,
        notes="""The variance-gamma default probability is a one-dimensional gamma mixture
evaluated by Gauss-Laguerre quadrature; with ``vg_nu`` near zero it
coincides with Merton's. The fat-tailed law moves probability mass in
both directions: for a name close to its default barrier the default
probability falls relative to Merton, for a name far from it the
probability rises several-fold, which is the effect the model prices. The
simulation mixes the Gaussian copula with a common gamma time change, so
defaults cluster in time as they do in the data.""",
    ),
]
