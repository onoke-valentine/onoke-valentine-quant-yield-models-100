"""Portfolio Optimization — models 76 to 80.

Chance-constrained and Wasserstein distributionally-robust allocation,
entropy-pooling view conditioning, and the first two signal models —
time-series and cross-sectional momentum — whose signals are calibrated on a
synthetic history drawn from the same one-factor universe.
"""
from __future__ import annotations

from _common import (
    BASE,
    BASE_DOC,
    PORTFOLIO,
    PORTFOLIO_DOC,
    PORT_CORE,
    PORT_SIM2,
    QP_SLSQP,
    SCENARIOS,
)

PF = {**BASE, **PORTFOLIO}
PF_DOC = {**BASE_DOC, **PORTFOLIO_DOC}


def _signal_helper() -> str:
    """(S, H, K) synthetic history used by the signal models."""
    return r'''
def _signal_sample(p, rng, S, H):
    """(S, H, K) synthetic monthly histories from the one-factor model."""
    mu, vols, betas, idio = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    common = float(p.factor_vol) * np.sqrt(h) * rng.standard_normal((S, H))
    P = mu[None, None, :] * h + betas[None, None, :] * common[:, :, None]
    for k in range(mu.size):
        P[:, :, k] += idio[k] * np.sqrt(h) * rng.standard_normal((S, H))
    return P
'''


SPECS = [
    # ------------------------------------------------------------------ 76
    dict(
        index=76,
        family="portfolio",
        slug="chance-constrained",
        title="Chance-Constrained Portfolio",
        summary="""Maximises expected return subject to a probabilistic guarantee:
the probability of falling below a minimum annual return must not exceed
alpha.  Under the Gaussian return model the chance constraint is equivalent
to a mean-minus-z-times-volatility floor, giving a convex programme that
expresses safety-first preferences in the language of confidence levels.
Benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Chance constraint.**  Requiring the one-period return to exceed a floor
$t_h = h\,t$ with probability at least $1 - \alpha$,

$$
\Pr\!\big(\mathbf{w}^{\top}\mathbf{R} \ge t_h\big) \;\ge\; 1 - \alpha,
$$

is, for Gaussian $\mathbf{R} \sim N(\boldsymbol{\mu}_h, \Sigma_h)$, exactly

$$
\boldsymbol{\mu}_h^{\top}\mathbf{w}
   - z_{1-\alpha}\,\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}} \;\ge\; t_h,
\qquad z_{1-\alpha} = \Phi^{-1}(1 - \alpha),
$$

a convex second-order-cone constraint.

**Programme.**

$$
\max_{\mathbf{w}}\; \boldsymbol{\mu}_h^{\top}\mathbf{w}
\quad\text{s.t.}\quad
\boldsymbol{\mu}_h^{\top}\mathbf{w}
   - z_{1-\alpha}\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}} \ge t_h,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  Small $\alpha$ (high confidence) pushes the solution
towards the minimum-variance book; large $\alpha$ releases it towards the
maximum-return vertex — the sensitivity sweep over $\alpha$ traces exactly
that path.
""",
        defaults={**PF, "max_weight": 0.40, "alpha": 0.05, "target_return": 0.06},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "alpha": "Tolerated probability of missing the minimum return.",
                    "target_return": "Minimum annual return the guarantee refers to."},
        imports="from scipy.optimize import minimize\nfrom scipy.stats import norm",
        weights="long_only",
        risk_test=False,
        sweep=("alpha", [0.01, 0.05, 0.10, 0.20]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Maximum expected return subject to a Gaussian chance constraint."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    mu_h, S_h = mu * h, S * h
    z = float(norm.ppf(1.0 - float(p.alpha)))
    t_h = float(p.target_return) * h

    constraint = {
        "type": "ineq",
        "fun": lambda w: float(mu_h @ w) - z * np.sqrt(max(float(w @ S_h @ w), 1e-18)) - t_h,
    }
    return _slsqp_weights(
        lambda w: -float(mu_h @ w), lambda w: -mu_h, K, 0.0, float(p.max_weight),
        constraints=[constraint],
    )


def simulate(p, rng):
    """Chance-constrained weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 77
    dict(
        index=77,
        family="portfolio",
        slug="wasserstein-distributionally-robust",
        title="Wasserstein Distributionally-Robust Portfolio",
        summary="""Treats the estimated moments themselves as uncertain and
optimises the worst case over a Wasserstein ball of return distributions
around the scenario sample.  For a mean-variance objective the robust
counterpart is the nominal programme plus a radius-scaled penalty on
portfolio volatility — explicit payment for the confidence radius of the
estimator.  Benchmarked against the equal-weighted naive book on the same
scenarios.""",
        math=r"""
**Ambiguity set.**  Let the true return distribution lie within Wasserstein
distance $\rho$ of the scenario empirical measure.  Mohajerin Esfahani-Kuhn
duality turns the distributionally-robust mean-variance problem into the
penalised deterministic programme

$$
\max_{\mathbf{w}}\;
\boldsymbol{\mu}_h^{\top}\mathbf{w}
 - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
 - \gamma\,\rho\,\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

**Interpretation.**  The extra term $\gamma\rho\,\sigma_p$ is the worst-case
expected-return degradation over the ball: the larger the ambiguity radius
$\rho$, the more the solution flees volatility, smoothly interpolating
between the nominal mean-variance book ($\rho = 0$) and the
minimum-volatility book ($\rho \to \infty$).

**Solution.**  The objective is concave with gradient
$-\boldsymbol{\mu}_h + \gamma\Sigma_h\mathbf{w}
 + \gamma\rho\,\Sigma_h\mathbf{w}/\sigma_p$, so SLSQP solves it reliably;
the realised Sharpe ratio of the robust book is compared with the
equal-weight benchmark on identical simulated shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40, "wasserstein_radius": 0.05},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "wasserstein_radius": "Radius of the Wasserstein ambiguity ball."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("wasserstein_radius", [0.0, 0.02, 0.05, 0.10]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Wasserstein-robust mean-variance weights (volatility-penalised programme)."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    rho = float(p.wasserstein_radius)
    mu_h, S_h = mu * h, S * h

    def f(w):
        var = max(float(w @ S_h @ w), 1e-18)
        return -float(w @ mu_h) + 0.5 * gamma * var + gamma * rho * np.sqrt(var)

    def g(w):
        var = max(float(w @ S_h @ w), 1e-18)
        return -mu_h + gamma * (S_h @ w) * (1.0 + rho / np.sqrt(var))

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Distributionally-robust weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 78
    dict(
        index=78,
        family="portfolio",
        slug="entropy-pooling-views",
        title="Entropy-Pooling Scenario Reweighting",
        summary="""Implements Attilio Meucci's entropy pooling: instead of
perturbing a covariance matrix, a view on one asset's expected return is
imposed by reweighting the scenario probabilities with the
minimum-relative-entropy tilt that satisfies it.  The tilted scenario set
then feeds the mean-variance programme, so higher moments and tail shape are
conditioned consistently.  Benchmarked against the equal-weighted naive book
on the same scenarios.""",
        math=r"""
**Problem.**  Given scenario probabilities $p_s = 1/S$ and a view
$\mathbb{E}[R_j] = v$ on asset $j$, find the reweighting $\mathbf{q}$ that
satisfies the view with the smallest relative entropy

$$
\min_{\mathbf{q}}\; \sum_{s} q_s \ln \frac{q_s}{p_s}
\quad\text{s.t.}\quad
\sum_s q_s = 1,\;\; q_s \ge 0,\;\;
\sum_s q_s R_{sj} = v.
$$

**Solution.**  The Lagrangian dual gives the exponential tilting

$$
q_s(\theta) \;=\;
\frac{e^{\theta R_{sj}}}{\sum_{s'} e^{\theta R_{s'j}}},
\qquad
\theta^{\ast} \;=\; \text{root of }
g(\theta) = \sum_s q_s(\theta) R_{sj} - v,
$$

found by bracketing + bisection (brentq); $g$ is monotone increasing in
$\theta$, so the root is unique.

**Allocation.**  The tilted moments
$\boldsymbol{\mu}^{\mathrm{tilt}} = \mathbf{q}^{\top}R$ and
$\Sigma^{\mathrm{tilt}} = \sum_s q_s(\mathbf{R}_s - \boldsymbol{\mu}^{\mathrm{tilt}})
(\mathbf{R}_s - \boldsymbol{\mu}^{\mathrm{tilt}})^{\top}$
replace the model moments in the long-only mean-variance programme.  Because
the tilt acts on whole scenarios, correlations and tails move coherently
with the view — the property analytic view-blending (Black-Litterman) lacks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "estimation_scenarios": 4000, "view_asset": 1, "view_return": 0.02},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario set that is reweighted.",
                    "view_asset": "Index of the asset class the view is expressed on (1 = EM equity).",
                    "view_return": "View: the asset beats its model expected return by this annual amount."},
        imports="from scipy.optimize import brentq, minimize",
        weights="long_only",
        risk_test=True,
        sweep=("view_return", [0.0, 0.01, 0.02, 0.04]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _tilted_moments(p, rng):
    """Minimum-relative-entropy reweighting of the scenario set under one view."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    mu = _asset_inputs(p)[0]
    h = 1.0 / float(p.ppy)
    j = int(p.view_asset)
    target = float(mu[j]) * h + float(p.view_return) * h
    x = R[:, j]

    def weights(theta):
        q = np.exp(theta * (x - x.max()))
        return q / q.sum()

    def g(theta):
        return float(weights(theta) @ x) - target

    try:
        theta = brentq(g, -200.0, 200.0, maxiter=200)
    except ValueError:
        theta = 0.0
    q = weights(theta)
    mu_t = q @ R
    X = R - mu_t
    S_t = (X * q[:, None]).T @ X
    return mu_t, S_t


def optimal_weights(p, rng):
    """Mean-variance weights on the entropy-pooled scenario moments."""
    mu_t, S_t = _tilted_moments(p, rng)
    K = mu_t.size
    gamma = float(p.risk_aversion)

    def f(w):
        return -float(w @ mu_t) + 0.5 * gamma * float(w @ S_t @ w)

    def g(w):
        return -mu_t + gamma * (S_t @ w)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Entropy-pooled weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 79
    dict(
        index=79,
        family="portfolio",
        slug="time-series-momentum",
        title="Time-Series Momentum Allocation",
        summary="""Moskowitz-Ooi-Pedersen time-series momentum, adapted to the
scenario universe: each asset's own trailing return over a lookback window
(estimated on a synthetic history) is the signal, positive signals earn
inverse-volatility-scaled long weights and everything else sits in the
cash-like asset.  The rule is path-independent in execution but strictly
time-series in information, and is benchmarked against the equal-weighted
naive book on the same scenarios.""",
        math=r"""
**Signal.**  On a synthetic history of $H$ monthly returns per asset, the
time-series momentum signal of asset $k$ is its trailing compounded return

$$
s_k \;=\; \prod_{t=1}^{H}(1 + R_{t,k}) \;-\; 1,
$$

averaged across the simulated history paths to de-noise the single-path
estimate.

**Rule.**  Only positive signals are held, each scaled by inverse volatility
so that positions are comparable across asset classes,

$$
w_k \;=\;
\frac{\max(s_k, 0)/\sigma_k}{\sum_j \max(s_j, 0)/\sigma_j},
\qquad
w_{\mathrm{cash}} \;=\; 1 - \sum_{k \ne \mathrm{cash}} w_k,
$$

with the residual earning the cash-like return.  When every signal is
negative the book is fully in cash — the crash-protection property that made
TSMOM famous.

**Risk-adjusted yield.**  The signal weights are held over the simulated
horizon; the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.
""",
        defaults={**PF, "signal_paths": 200, "lookback": 12},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "signal_paths": "Number of synthetic history paths averaged to estimate the signal.",
                    "lookback": "Length of the trailing return window, in months."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("lookback", [6, 12, 24, 36]),
        code=PORT_CORE + PORT_SIM2 + _signal_helper() + r'''
def optimal_weights(p, rng):
    """Inverse-volatility-scaled positive trailing-return weights, balance in cash."""
    P = _signal_sample(p, rng, int(p.signal_paths), int(p.lookback))
    s = np.prod(1.0 + P, axis=1).mean(axis=0) - 1.0
    vols = _asset_inputs(p)[1]
    K = s.size
    signal = np.maximum(s, 0.0) / np.maximum(vols, 1e-12)
    w = np.zeros(K)
    if signal.sum() > 0.0:
        w = signal / signal.sum()
    w[-1] += max(0.0, 1.0 - w.sum())
    return w


def simulate(p, rng):
    """Time-series-momentum weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w, {"n_long": float(np.sum(w[:-1] > 1e-9))})
''',
    ),
    # ------------------------------------------------------------------ 80
    dict(
        index=80,
        family="portfolio",
        slug="cross-sectional-momentum-rank",
        title="Cross-Sectional Momentum-Rank Portfolio",
        summary="""Jegadeesh-Titman cross-sectional momentum: assets are ranked
by trailing return and only the top of the ranking is held, at
inverse-volatility weights, with the balance in cash.  Where time-series
momentum asks whether each asset is rising on its own, the cross-sectional
rule asks which assets are rising *relative to the others*.  Benchmarked
against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Ranking.**  On the synthetic history, compute each asset's trailing
compounded return $s_k$ (path-averaged over $H$ months) and order the assets
$s_{(1)} \ge s_{(2)} \ge \dots \ge s_{(K)}$.

**Rule.**  Hold the top $n$ assets of the ranking — provided their signal is
positive — at inverse-volatility weights:

$$
w_{(i)} \;=\;
\frac{1/\sigma_{(i)}}{\sum_{j \le n} 1/\sigma_{(j)}}
\quad\text{for } i \le n,\qquad
w_{\mathrm{cash}} \;=\; 1 - \sum_{i \le n} w_{(i)}.
$$

**Contrast with time-series momentum.**  TSMOM holds every asset with a
positive absolute trend; the rank rule is *relative*, so in a broadly falling
market it concentrates in the fewest-bad assets and holds the rest in cash —
a materially different book from the same universe.

**Risk-adjusted yield.**  The rank weights are held over the simulated
horizon; the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.
""",
        defaults={**PF, "signal_paths": 200, "lookback": 12, "n_long": 3},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "signal_paths": "Number of synthetic history paths averaged to estimate the ranking.",
                    "lookback": "Length of the trailing return window, in months.",
                    "n_long": "Number of top-ranked assets held."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("lookback", [6, 12, 24, 36]),
        code=PORT_CORE + PORT_SIM2 + _signal_helper() + r'''
def optimal_weights(p, rng):
    """Top-n trailing-return ranks at inverse-volatility weights, balance in cash."""
    P = _signal_sample(p, rng, int(p.signal_paths), int(p.lookback))
    s = np.prod(1.0 + P, axis=1).mean(axis=0) - 1.0
    vols = _asset_inputs(p)[1]
    K = s.size
    order = np.argsort(s)[::-1]
    picks = [int(i) for i in order[: int(p.n_long)] if s[i] > 0.0]
    w = np.zeros(K)
    if picks:
        inv = 1.0 / np.maximum(vols[picks], 1e-12)
        w[picks] = inv / inv.sum()
    w[-1] += max(0.0, 1.0 - w.sum())
    return w


def simulate(p, rng):
    """Cross-sectional momentum weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w, {"n_long": float(np.sum(w[:-1] > 1e-9))})
''',
    ),
]
