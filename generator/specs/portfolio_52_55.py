"""Portfolio Optimization — models 52 to 55 (minimum variance, risk parity, max Sharpe, shrinkage)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_SIM, PORT_PROJECT, PORT_MV,
)

_COMMON_DOC = {k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "max_weight")}

# --------------------------------------------------------------------------- 52
MV52_BASE = {**BASE, **PORTFOLIO, "max_weight": 0.40}
MV52_BASE.pop("risk_aversion", None)

MV52_CODE = PORT_CORE + PORT_PROJECT + r'''
def optimal_weights(p):
    """Long-only capped minimum-variance weights (accelerated projected gradient).

    Minimises w'Sigma w subject to sum w = 1 and 0 <= w <= max_weight.  The objective
    is a positive-definite quadratic and the feasible set is a polytope, so the KKT point
    is unique; the solver is FISTA with step 1/lambda_max(Sigma) and an exact projection
    onto the capped simplex.
    """
    _, S = _moments(p)
    cap = float(p.max_weight)
    K = S.shape[0]
    w = np.full(K, 1.0 / K)
    L = float(np.linalg.eigvalsh(S).max())
    t_prev, y = 1.0, w.copy()
    for _ in range(600):
        grad = S @ y
        w_new = _project_capped_simplex((y - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-12:
            w = w_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        y = w_new + ((t_prev - 1.0) / t_new) * (w_new - w)
        w, t_prev = w_new, t_new
    return _project_capped_simplex(w[None, :], cap)[0]
''' + PORT_SIM

# --------------------------------------------------------------------------- 53
RP53_BASE = {**BASE, **PORTFOLIO, "max_weight": 0.40}
RP53_BASE.pop("risk_aversion", None)

RP53_CODE = PORT_CORE + r'''
def optimal_weights(p):
    """Long-only risk-parity weights: every asset contributes an equal share of variance.

    The risk contribution of asset k is RC_k = w_k (Sigma w)_k / (w'Sigma w); risk parity
    asks for RC_k = 1/K for all k.  This is the unique minimiser of the convex objective
    sum_{i,j} (w_i (Sigma w)_i - w_j (Sigma w)_j)^2, solved with the cyclical-coordinate
    method of Griveau-Billion, Richard and Roncalli (2013): with the other weights held
    fixed, the first-order condition for w_i is the quadratic
        Sigma_ii w_i^2 + w_i * sum_{j != i} Sigma_ij w_j - (w'Sigma w)/K = 0,
    whose positive root is used as the update.  Convergence is linear; the iteration
    stops when the risk contributions are equal to 1e-12.
    """
    S = _covariance(p)
    K = S.shape[0]
    w = np.full(K, 1.0 / K)
    for _ in range(5000):
        Sw = S @ w
        target = float(w @ Sw) / K
        w_new = w.copy()
        for i in range(K):
            a = S[i, i]
            b = Sw[i] - S[i, i] * w[i]
            w_new[i] = (-b + np.sqrt(b * b + 4.0 * a * target)) / (2.0 * a)
        if np.abs(w_new - w).max() < 1e-13:
            w = w_new
            break
        w = w_new
    w = np.minimum(w, float(p.max_weight))
    return w / w.sum()
''' + PORT_SIM

# --------------------------------------------------------------------------- 54
MS54_BASE = {**BASE, **PORTFOLIO, "max_weight": 0.40}
MS54_BASE.pop("risk_aversion", None)

MS54_CODE = PORT_CORE + PORT_PROJECT + r'''
def _mv_weights(mu, S, gamma, cap):
    """Capped long-only mean-variance weights for a given risk aversion (FISTA)."""
    K = mu.size
    w = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    for _ in range(600):
        grad = -(mu - gamma * (S @ w))
        w_new = _project_capped_simplex((w - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-12:
            w = w_new
            break
        w = w_new
    return w


def optimal_weights(p):
    """Capped long-only maximum-Sharpe (tangency) weights.

    Maximises mu'w / sqrt(w'Sigma w) over {sum w = 1, 0 <= w <= cap}.  On the capped
    simplex the tangency portfolio is the mean-variance portfolio whose risk aversion
    maximises the Sharpe ratio, so the problem reduces to a one-dimensional search over
    log(gamma), carried out here with the golden-section method over [1e-3, 1e4].
    """
    mu, S = _moments(p)
    cap = float(p.max_weight)

    def neg_sharpe(log_gamma):
        w = _mv_weights(mu, S, np.exp(log_gamma), cap)
        return -(w @ mu) / np.sqrt(w @ S @ w)

    lo, hi = np.log(1e-3), np.log(1e4)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = neg_sharpe(a), neg_sharpe(b)
    for _ in range(60):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = neg_sharpe(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = neg_sharpe(b)
    return _mv_weights(mu, S, np.exp(0.5 * (lo + hi)), cap)
''' + PORT_SIM

# --------------------------------------------------------------------------- 55
LW55_BASE = {
    **BASE,
    **PORTFOLIO,
    "n_obs": 60,
    "shrinkage": 0.30,
    "history_seed": 11,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
LW55_DOC = {
    **BASE_DOC,
    **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "risk_aversion", "max_weight")},
    "n_obs": "Length (months) of the return history used to estimate the covariance matrix.",
    "shrinkage": "Shrinkage intensity towards the scaled-identity target (0 = sample covariance, 1 = target only).",
    "history_seed": "Seed of the training-window draw; the estimation error is itself a random variable.",
}

LW55_CODE = PORT_CORE + PORT_PROJECT + r'''
def training_returns(p, rng):
    """A finite history of monthly returns drawn from the true data-generating process.

    The model never sees the true covariance; it sees these ``n_obs`` observations and
    has to estimate Sigma from them, exactly as a practitioner would.
    """
    K = np.asarray(p.vols, dtype=float).size
    h = 1.0 / float(p.ppy)
    L = np.linalg.cholesky(_covariance(p) * h)
    mu = np.asarray(p.mus, dtype=float) * h
    return mu + rng.standard_normal((int(p.n_obs), K)) @ L.T


def shrunk_covariance(p, X):
    """Sample covariance shrunk towards the scaled-identity target (Ledoit-Wolf form)."""
    K = X.shape[1]
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / X.shape[0]
    target = (float(np.trace(S)) / K) * np.eye(K)
    delta = float(p.shrinkage)
    return (1.0 - delta) * S + delta * target


def optimal_weights(p, S_hat=None):
    """Capped long-only mean-variance weights with the *estimated* covariance.

    Expected returns are the long-run capital-market assumptions (taken as known); the
    covariance is the shrunk sample estimate from ``n_obs`` observations.
    """
    mu = np.asarray(p.mus, dtype=float) / float(p.ppy)
    if S_hat is None:
        S_hat = shrunk_covariance(p, training_returns(p, np.random.default_rng(int(p.history_seed))))
    gamma = float(p.risk_aversion)
    cap = float(p.max_weight)
    K = mu.size
    w = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S_hat).max())
    for _ in range(600):
        grad = -(mu - gamma * (S_hat @ w))
        w_new = _project_capped_simplex((w - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-12:
            w = w_new
            break
        w = w_new
    return w


def simulate(p, rng):
    """Estimate Sigma from a training window, optimise, then evaluate on fresh scenarios."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    X = training_returns(p, np.random.default_rng(int(p.history_seed)))
    S_hat = shrunk_covariance(p, X)
    w = optimal_weights(p, S_hat)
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
    return Outcome(
        r=r,
        rb=rb,
        w=w,
        extra={
            "expected_return": float(w @ mu),
            "portfolio_vol": float(np.sqrt(w @ S_true @ w)) * np.sqrt(float(p.ppy)),
            "covariance_error": float(np.linalg.norm(S_hat - S_true, "fro") / np.linalg.norm(S_true, "fro")),
            "active_share": float(np.abs(w - wb).sum()),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

SPECS = [
    dict(
        index=52,
        family="portfolio",
        slug="capped-long-only-minimum-variance",
        title="Capped Long-Only Minimum-Variance Allocation",
        summary=(
            "The global minimum-variance portfolio of the eight asset classes under the "
            "realistic constraints: long-only, fully invested, a cap on any single asset. "
            "It uses only the covariance matrix, so it is immune to the expected-return "
            "estimation error that plagues Markowitz portfolios, and it is the natural "
            "defensive benchmark for every other optimiser in this collection."
        ),
        math=r'''
With $\Sigma = bb^{\top} + D$ the one-factor covariance, the minimum-variance book is

$$ w^* = \arg\min_{w}\; w^{\top}\Sigma w \quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\quad 0 \le w_k \le c . $$

Without the caps the solution is the closed form $w \propto \Sigma^{-1}\mathbf{1}$, but that
book is dominated by the single least-volatile asset and takes negative weights in the
others.  The caps make the problem a genuine quadratic program whose KKT conditions read

$$ 2\Sigma w - \lambda \mathbf{1} + \boldsymbol{\mu}^{-} - \boldsymbol{\mu}^{+} = 0,\qquad
\mu^{-}_k, \mu^{+}_k \ge 0,\quad \mu^{-}_k w_k = 0,\quad \mu^{+}_k (c - w_k) = 0, $$

and it is solved with the accelerated projected-gradient method: the gradient step
$w \mapsto w - \Sigma w / \lambda_{\max}(\Sigma)$ followed by the exact projection onto
the capped simplex, with Nesterov momentum.  The benchmark is the equal-weighted book,
whose variance $\mathbf{1}^{\top}\Sigma\mathbf{1}/K^2$ is strictly larger than the optimum.
''',
        defaults=MV52_BASE,
        params_doc={**BASE_DOC, **_COMMON_DOC},
        code=MV52_CODE,
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("max_weight", [0.125, 0.15, 0.2, 0.3, 0.5]),
        extra_tests=r'''

def test_portfolio_variance_is_below_every_single_asset() -> None:
    """Diversification: the minimum-variance book must be less volatile than any asset."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 1.0})
    w = model.optimal_weights(params)
    _, S = model._moments(params)
    vols = np.sqrt(np.diag(S))
    assert np.sqrt(w @ S @ w) < vols.min()


def test_solution_is_variance_minimal_on_random_feasible_perturbations() -> None:
    """No random feasible book in a neighbourhood has a lower variance."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.5})
    w = model.optimal_weights(params)
    _, S = model._moments(params)
    rng = np.random.default_rng(0)
    best = float(w @ S @ w)
    for _ in range(200):
        d = rng.standard_normal(w.size) * 0.05
        d -= d.mean()
        v = np.clip(w + d, 0.0, 0.5)
        v = v / v.sum()
        assert float(v @ S @ v) >= best - 1e-12


def test_most_volatile_assets_are_short_shrifted() -> None:
    """EM equity (highest vol) gets less than cash-like (lowest vol) unless the cap binds."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.5})
    w = model.optimal_weights(params)
    assert w[1] < w[-1]
    assert w[0] < w[-1]
''',
        notes=(
            "Minimum variance is popular precisely because it needs no expected returns. "
            "In this universe it concentrates in cash-like instruments and government "
            "bonds, which have the highest Sharpe ratios; that is a property of the "
            "illustrative calibration, not a market claim.  Extensions: a volatility "
            "floor per asset to avoid the 'debt-only' corner solution, a sector or "
            "region cap, and shrinking Sigma towards a structured target."
        ),
    ),
    dict(
        index=53,
        family="portfolio",
        slug="long-only-risk-parity",
        title="Long-Only Risk-Parity Allocation",
        summary=(
            "Risk parity allocates capital so that every asset class contributes the same "
            "share of portfolio variance, rather than the same share of capital.  Compared "
            "with the equal-weighted book it shifts weight from the high-beta equities to "
            "bonds and cash-like instruments, which lowers volatility and raises the Sharpe "
            "ratio while keeping every asset in the book."
        ),
        math=r'''
The risk contribution of asset $k$ is $RC_k = w_k (\Sigma w)_k / (w^{\top}\Sigma w)$, and the
risk-parity book equalises them, $RC_k = 1/K$.  It is the unique minimiser (up to scaling) of
the convex function

$$ f(w) = \sum_{i}\sum_{j}\big(w_i(\Sigma w)_i - w_j(\Sigma w)_j\big)^2 , $$

and the first-order condition with respect to a single coordinate $w_i$ (others fixed) is the
quadratic

$$ \Sigma_{ii}\,w_i^{2} + w_i \sum_{j\ne i}\Sigma_{ij}w_j - \frac{w^{\top}\Sigma w}{K} = 0 , $$

whose positive root gives the cyclical-coordinate update (Griveau-Billion, Richard & Roncalli,
2013).  The iteration is a fixed point of a contraction and converges linearly; with equal
correlations and no caps the solution reduces to the inverse-volatility weights
$w_k \propto 1/\sigma_k$.  The benchmark is equal-weight *capital*, which over-weights the
high-volatility assets in risk terms.
''',
        defaults=RP53_BASE,
        params_doc={**BASE_DOC, **_COMMON_DOC},
        code=RP53_CODE,
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("max_weight", [0.2, 0.3, 0.4, 0.6, 1.0]),
        extra_tests=r'''

def test_risk_contributions_are_equal() -> None:
    """The defining property: every asset contributes 1/K of the variance."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 1.0})
    w = model.optimal_weights(params)
    S = model._covariance(params)
    rc = w * (S @ w)
    rc = rc / rc.sum()
    assert np.allclose(rc, 1.0 / w.size, atol=1e-6)


def test_risk_parity_weights_are_inversely_related_to_volatility() -> None:
    """Higher-volatility assets receive less capital, and no asset is dropped."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 1.0})
    w = model.optimal_weights(params)
    vols = np.asarray(params.vols, dtype=float)
    order = np.argsort(vols)
    # risk parity prices *risk*, not volatility alone (low-beta assets get more than
    # their vol suggests), so only check the robust ordering of the extremes
    assert w[order[0]] > w[order[len(order) // 2]] > w[order[-1]]
    assert np.all(w > 0)


def test_weights_sum_to_one_and_respect_the_cap() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.2})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w <= 0.2 + 1e-9)
''',
        notes=(
            "The cap matters here only when it binds: in this universe the risk-parity "
            "book wants about 37% in cash-like instruments, so caps below that force a "
            "re-normalisation and the contributions are no longer exactly equal (the sweep "
            "shows how the Sharpe ratio degrades).  Extensions: risk budgeting with "
            "non-equal targets, a covariance estimated from data, and an ERC variant with "
            "a factor structure."
        ),
    ),
    dict(
        index=54,
        family="portfolio",
        slug="capped-long-only-maximum-sharpe",
        title="Capped Long-Only Maximum-Sharpe (Tangency) Allocation",
        summary=(
            "The portfolio on the efficient frontier with the highest Sharpe ratio, "
            "mu'w / sqrt(w'Sigma w), subject to long-only, fully-invested and a position cap. "
            "It is the single-period portfolio a mean-variance investor should hold if she "
            "can also lend or borrow at the risk-free rate, and the portfolio every "
            "risk-aversion-specific mean-variance book rotates towards as gamma falls."
        ),
        math=r'''
The capped tangency portfolio solves

$$ \max_{w}\; \frac{\mu^{\top}w}{\sqrt{w^{\top}\Sigma w}} \quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\quad 0 \le w_k \le c . $$

Without the caps the solution is $w \propto \Sigma^{-1}\mu$, which is long in the high-Sharpe
assets and short in the low ones; long-only and the cap change the answer materially.  The
objective is quasi-concave on the feasible set (it is the ratio of a linear and a convex
positive function), and a key property is that the capped tangency portfolio is the capped
mean-variance portfolio for the risk aversion $\gamma^\*$ at which the mean-variance
portfolio's Sharpe ratio is maximal:

$$ \gamma^* = \arg\max_{\gamma}\; \mathrm{Sh}\big(w_{\mathrm{MV}}(\gamma)\big), \qquad
w_{\mathrm{MV}}(\gamma) = \arg\max_w \mu^{\top}w - \tfrac{\gamma}{2} w^{\top}\Sigma w . $$

The search is one-dimensional in $\log\gamma$ and is solved by golden-section over
$[10^{-3}, 10^{4}]$, with each $w_{\mathrm{MV}}(\gamma)$ obtained by accelerated projected
gradient.  The benchmark, equal capital in every asset, has a Sharpe ratio strictly below the
tangency portfolio's.
''',
        defaults=MS54_BASE,
        params_doc={**BASE_DOC, **_COMMON_DOC},
        code=MS54_CODE,
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("max_weight", [0.13, 0.2, 0.3, 0.4, 0.6]),
        extra_tests=r'''

def test_beats_every_mean_variance_book_on_sharpe() -> None:
    """By definition the tangency book has the highest Sharpe of all MV books."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu, S = model._moments(params)
    w = model.optimal_weights(params)
    sharpe = (w @ mu) / np.sqrt(w @ S @ w)
    for gamma in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0):
        v = model._mv_weights(mu, S, gamma, float(params.max_weight))
        assert sharpe >= (v @ mu) / np.sqrt(v @ S @ v) - 1e-9


def test_weights_are_feasible_and_long_only() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)


def test_tangency_overweights_the_highest_sharpe_assets() -> None:
    """Gov bonds and cash-like have the two highest Sharpe ratios; both must be held."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    sharpe = np.asarray(params.mus) / np.asarray(params.vols)
    top2 = np.argsort(sharpe)[-2:]
    assert np.all(w[top2] > 0.05)
''',
        notes=(
            "The maximum-Sharpe book is concentrated: in this universe it wants more than "
            "40% in government bonds and cash-like, so the cap binds and the sweep over "
            "the cap shows the Sharpe ratio rising as the cap is relaxed.  This is a "
            "feature of the illustrative calibration (bonds and cash have the highest "
            "unconditional Sharpe ratios), not a claim about live markets.  Extensions: "
            "a risk-free rate and a lending/borrowing spread, estimation error in mu, "
            "and cardinality constraints."
        ),
    ),
    dict(
        index=55,
        family="portfolio",
        slug="shrunk-covariance-mean-variance",
        title="Mean-Variance with a Shrunk Sample Covariance",
        summary=(
            "Mean-variance optimisation with the covariance matrix *estimated* from a "
            "finite history of monthly returns and shrunk towards a scaled-identity target. "
            "With 60 observations for 8 assets the sample covariance is noisy; shrinkage "
            "trades a little bias for a lot of variance in the weights.  The model is "
            "evaluated on fresh scenarios drawn from the true process, so the result "
            "measures the real cost of estimation error against the equal-weight book."
        ),
        math=r'''
The model is given the long-run expected returns $\mu$ (capital-market assumptions) but has to
estimate $\Sigma$ from $M$ observations $X_1,\dots,X_M \sim N(h\mu, h\Sigma)$,

$$ \hat\Sigma = \frac{1}{M}\sum_{m}(X_m - \bar X)(X_m - \bar X)^{\top}, $$

and shrinks it towards the scaled-identity target $F = \tfrac{\mathrm{tr}\hat\Sigma}{K} I$,

$$ \tilde\Sigma = (1-\delta)\,\hat\Sigma + \delta F, \qquad \delta \in [0, 1], $$

in the spirit of Ledoit & Wolf (2004).  The book is the capped long-only mean-variance
portfolio for $(h\mu, \tilde\Sigma)$, and it is then evaluated on *fresh* returns from the true
process, so the realised variance is $w^{\top}(h\Sigma)w$ and not $w^{\top}\tilde\Sigma w$.
The equal-weighted benchmark needs no estimate, which is exactly why it is hard to beat when
$M$ is small.  As $M \to \infty$, $\tilde\Sigma \to (1-\delta)h\Sigma + \delta F$ and the
model converges to the shrunk-oracle book; as $\delta \to 0$ with $M$ fixed, the weight
error grows like $M^{-1/2}$.
''',
        defaults=LW55_BASE,
        params_doc=LW55_DOC,
        code=LW55_CODE,
        imports="",
        weights="long_only",
        risk_test=True,
        sweep=("shrinkage", [0.0, 0.2, 0.4, 0.6, 0.8]),
        extra_tests=r'''

def test_shrunk_covariance_matches_the_target_at_full_shrinkage() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 1.0})
    X = model.training_returns(params, np.random.default_rng(0))
    S = model.shrunk_covariance(params, X)
    assert np.allclose(S, np.mean(np.diag(np.cov(X.T, bias=True))) * np.eye(X.shape[1]))


def test_estimation_error_shrinks_with_more_observations() -> None:
    """The Frobenius error between the sample and true covariance falls with n_obs."""
    errors = []
    for n_obs in (24, 240):
        params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 0.0, "n_obs": n_obs, "history_seed": 3})
        out = model.simulate(params, np.random.default_rng(1))
        errors.append(out.extra["covariance_error"])
    assert errors[1] < errors[0]


def test_weights_use_the_estimate_not_the_truth() -> None:
    """With a tiny history and no shrinkage the book differs from the oracle book."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 0.0, "n_obs": 12})
    w_est = model.optimal_weights(params)
    w_true = model.optimal_weights(params, model._covariance(params) / float(params.ppy))
    assert np.abs(w_est - w_true).max() > 1e-3
''',
        notes=(
            "With the covariance estimated from 60 months and shrunk 30% towards the "
            "scaled identity, the book loses a few hundredths of a Sharpe point against "
            "the oracle (true-covariance) book but still beats equal weight comfortably; "
            "the sweep over the shrinkage intensity and the `n_obs` parameter show the "
            "bias-variance trade-off directly.  Extensions: the Ledoit-Wolf "
            "constant-correlation target with a data-driven intensity, estimating mu as "
            "well, and a rolling re-estimation."
        ),
    ),
]
