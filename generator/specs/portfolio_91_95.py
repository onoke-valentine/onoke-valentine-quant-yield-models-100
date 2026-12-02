"""Portfolio Optimization — models 91 to 95.

Rebalancing bands, PCA eigenportfolio risk parity, a statistical factor
model, a 130/30 long-short extension and a t-copula scenario
mean-variance book.  The dynamic model (rebalancing bands) evolves path by
path; the estimation models learn from scenario samples of the shared
universe.
"""
from __future__ import annotations

from _common import (
    BASE,
    BASE_DOC,
    MV_LONG_ONLY,
    PORTFOLIO,
    PORTFOLIO_DOC,
    PORT_CORE,
    PORT_SIM2,
    QP_SLSQP,
    SCENARIOS,
)

PF = {**BASE, **PORTFOLIO}
PF_DOC = {**BASE_DOC, **PORTFOLIO_DOC}

SPECS = [
    # ------------------------------------------------------------------ 91
    dict(
        index=91,
        family="portfolio",
        slug="rebalancing-bands",
        title="Rebalancing-Bands Portfolio",
        summary="""Executes the mean-variance target through a no-trade band:
weights are held while they drift within the band around the target and
reset only when a position breaches it, paying proportional transaction costs
on every reset.  Bands are the practical answer to continuous
rebalancing's cost drag, and the path-wise simulation charges every trade —
the reported yield is net of costs.  Benchmarked against the equal-weighted
naive book on the same scenarios.""",
        math=r"""
**Dynamics.**  With target weights $\mathbf{w}^{\ast}$, current weights
$\mathbf{c}_t$ and band half-width $b$, each period the book earns
$r_t = \mathbf{c}_t^{\top}\mathbf{R}_t$, then drifts with the asset returns,

$$
\mathbf{c}_t^{+} \;=\;
\frac{\mathbf{c}_t \circ (\mathbf{1} + \mathbf{R}_t)}{1 + r_t},
$$

and trades back to target only if the largest absolute deviation breaches
the band:

$$
\max_k \big|c^{+}_{t,k} - w^{\ast}_k\big| > b
\quad\Longrightarrow\quad
\mathbf{c}_{t+1} = \mathbf{w}^{\ast},\qquad
r_t \;\mapsto\; r_t - \kappa\,\big\|\mathbf{c}^{+}_t - \mathbf{w}^{\ast}\big\|_1,
$$

with $\kappa$ the proportional cost per unit of turnover; otherwise
$\mathbf{c}_{t+1} = \mathbf{c}^{+}_t$ and no cost is paid.

**Trade-off.**  A wide band keeps trading costs near zero but lets the book
drift away from the optimum; a zero band reproduces monthly rebalancing to
target with its full cost drag.  The sensitivity sweep over $b$ traces the
net-of-cost yield curve between the two extremes.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "band": 0.05, "rebalance_cost": 0.002},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion of the target book.",
                    "max_weight": "Long-only position cap per asset class.",
                    "band": "No-trade band half-width around the target weights.",
                    "rebalance_cost": "Proportional cost per unit of turnover on each reset."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("band", [0.02, 0.05, 0.10, 0.20]),
        code=MV_LONG_ONLY + PORT_CORE + PORT_SIM2 + r'''
def simulate(p, rng):
    """Path-wise banded rebalancing to the mean-variance target."""
    w_target = optimal_weights(p)
    P = _asset_paths(p, rng, int(p.n_paths))
    S, T, K = P.shape
    band = float(p.band)
    cost = float(p.rebalance_cost)

    C = np.tile(w_target, (S, 1))
    r = np.zeros((T, S))
    turnover_total = 0.0
    trades = 0.0
    for t in range(T):
        rt = np.einsum("sk,sk->s", P[:, t, :], C)
        C = C * (1.0 + P[:, t, :]) / (1.0 + rt)[:, None]
        dev = np.abs(C - w_target[None, :]).max(axis=1)
        trade = dev > band
        if trade.any():
            turn = np.abs(C[trade] - w_target[None, :]).sum(axis=1)
            rt[trade] -= cost * turn
            turnover_total += float(turn.sum())
            trades += float(trade.sum())
            C[trade] = w_target[None, :]
        r[t] = rt

    rb = P.mean(axis=2).T.copy()
    return Outcome(
        r=r, rb=rb, w=w_target.copy(),
        extra={"turnover_total": turnover_total / S, "trades_per_path": trades / S},
    )
''',
    ),
    # ------------------------------------------------------------------ 92
    dict(
        index=92,
        family="portfolio",
        slug="pca-eigenportfolio-risk-parity",
        title="PCA Eigenportfolio Risk Parity",
        summary="""Rotates the allocation problem into the principal-component
basis of the scenario covariance: each eigenvector scaled to unit variance is
an 'eigenportfolio', and capital is split across the leading eigenportfolios
by inverse volatility before rotating back to assets.  Diversifying across
statistical factors rather than across correlated asset labels is the
Avellaneda-Lee prescription, and the realised risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Eigenportfolios.**  Diagonalise the scenario covariance
$\hat{S} = V\Lambda V^{\top}$ with eigenvalues
$\lambda_1 \ge \dots \ge \lambda_K$.  The $k$-th eigenportfolio is the
unit-variance combination

$$
\mathbf{u}_k \;=\; \frac{\mathbf{v}_k}{\sqrt{\lambda_k}},
$$

a portfolio whose return is the $k$-th principal component scaled to unit
variance — the $k$-th independent statistical factor of the universe.

**Risk parity across factors.**  Capital is allocated across the leading $m$
eigenportfolios in inverse proportion to their volatility (which is 1 by
construction, so inverse-volatility and equal weighting coincide at the
factor level once rescaled by $\lambda_k$):

$$
b_k \;=\; \frac{1/\sqrt{\lambda_k}}{\sum_{j \le m} 1/\sqrt{\lambda_j}},
\qquad
\mathbf{w} \;=\; V_m\,\mathrm{diag}(b)\,\mathbf{1}
   \;=\; \sum_{k=1}^{m} b_k\,\mathbf{v}_k,
$$

then clipped to long-only and renormalised.  The book therefore spreads risk
across *independent* factors instead of across asset classes whose labels
overstate their diversification.
""",
        defaults={**PF, "estimation_scenarios": 4000, "n_components": 4},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "estimation_scenarios": "Size of the scenario sample the PCA is run on.",
                    "n_components": "Number of leading eigenportfolios held."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("n_components", [2, 4, 6, 8]),
        code=PORT_CORE + SCENARIOS + PORT_SIM2 + r'''
def optimal_weights(p, rng):
    """Inverse-volatility weights across the leading PCA eigenportfolios."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    cov = np.cov(R, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    m = min(int(p.n_components), evals.size)
    b = 1.0 / np.sqrt(np.maximum(evals[:m], 1e-12))
    b = b / b.sum()
    w = evecs[:, :m] @ b
    w = np.clip(w, 0.0, None)
    return w / max(w.sum(), 1e-12)


def simulate(p, rng):
    """Eigenportfolio-parity weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w, {"effective_n": float(1.0 / max(np.sum(w ** 2), 1e-12))})
''',
    ),
    # ------------------------------------------------------------------ 93
    dict(
        index=93,
        family="portfolio",
        slug="statistical-factor-model",
        title="Statistical-Factor-Model Portfolio",
        summary="""Fits a statistical factor model by principal components — the
leading eigenvectors are the factors, everything left is idiosyncratic —
and rebuilds the covariance as factor covariances plus a diagonal residual
term before running mean-variance on it.  Factor structuring removes the
noise a full sample covariance would inject, keeping the allocation sensitive
to the real common risks.  Benchmarked against the equal-weighted naive book
on the same scenarios.""",
        math=r"""
**Factor structure.**  From the scenario sample compute
$\hat{S} = V\Lambda V^{\top}$ and keep the leading $m$ components
$V_m \in \mathbb{R}^{K \times m}$, $\Lambda_m = \mathrm{diag}(\lambda_1, \dots, \lambda_m)$.
The factor-model covariance replaces the sample covariance by

$$
\Sigma^{\mathrm{FM}} \;=\;
V_m\,\Lambda_m\,V_m^{\top} \;+\; D,
\qquad
D \;=\; \mathrm{diag}\!\Big(\mathrm{diag}(\hat{S}) -
   \mathrm{diag}\big(V_m\Lambda_mV_m^{\top}\big)\Big),
$$

i.e. common variation through the $m$ factors and asset-specific variation
through the diagonal residual — the Ross arbitrage-pricing structure
estimated purely statistically.

**Allocation.**  Long-only mean-variance on the model's expected returns and
the annualised factor-model covariance
$\text{ppy}\,\Sigma^{\mathrm{FM}}$ with the shared risk aversion and caps.
Dropping the minor components acts as a structured shrinkage: pairwise
co-movement is assumed to flow only through the $m$ common factors, which
stabilises the inverse the optimiser implicitly computes.

**Risk-adjusted yield.**  The weights are held over the horizon and compared
with the equal-weight benchmark on identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "estimation_scenarios": 4000, "n_factors": 3},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the factor model is fitted on.",
                    "n_factors": "Number of principal components kept as factors."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("n_factors", [1, 2, 3, 5]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _factor_cov(p, rng):
    """Annual factor-model covariance: m principal components + diagonal residual."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    cov = np.cov(R, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    m = min(int(p.n_factors), evals.size)
    V = evecs[:, :m]
    L = np.diag(evals[:m])
    common = V @ L @ V.T
    resid = np.clip(np.diag(cov) - np.diag(common), 1e-12, None)
    S_fm = common + np.diag(resid)
    return S_fm * float(p.ppy), float(np.trace(common) / max(np.trace(cov), 1e-12))


def simulate(p, rng):
    """Mean-variance on the factor-model covariance vs equal weight."""
    S_fm, explained = _factor_cov(p, rng)
    mu = _asset_inputs(p)[0]
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    K = mu.size
    mu_h, S_h = mu * h, S_fm * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    w = _slsqp_weights(f, g, K, 0.0, float(p.max_weight))
    return _outcome_paths(p, rng, w, {"variance_explained": explained})
''',
    ),
    # ------------------------------------------------------------------ 94
    dict(
        index=94,
        family="portfolio",
        slug="long-short-130-30",
        title="130/30 Long-Short Extension Portfolio",
        summary="""Extends the long-only universe with a short book: weights solve
mean-variance with bounds of minus 30 to plus 50 percent per asset, so the
book can be 130 percent long and 30 percent short — the classic equity
extension structure.  Shorts fund incremental long exposure in the
highest-conviction assets, adding alpha sources and market-neutral-ish risk
control at the cost of short-side risk.  Benchmarked against the
equal-weighted naive book on the same scenarios.""",
        math=r"""
**Programme.**  The long-only mean-variance programme is relaxed to

$$
\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\boldsymbol{\mu}_h
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\qquad
-w_{\mathrm{short}} \;\le\; w_k \;\le\; w_{\max},
$$

with short bound $w_{\mathrm{short}} = 0.30$ and long bound
$w_{\max} = 0.50$, so the gross exposure satisfies
$\sum_k |w_k| \le 1 + 2\,w_{\mathrm{short}}$ in the worst case and the net
exposure is exactly one.

**Effect of the short leg.**  Negative weights let the optimiser express
*relative* views: an asset with a below-average risk-adjusted expected return
is not merely under-weighted but funded by the over-performers, which raises
the expected return of the net book without raising net equity exposure.  The
price is short-side volatility and the asymmetric risk of crowded shorts —
visible in the heavier left tail of the return distribution.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.50, "max_short": 0.30},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long position cap per asset class.",
                    "max_short": "Short position cap per asset class (as a positive fraction)."},
        imports="from scipy.optimize import minimize",
        weights="long_short",
        risk_test=True,
        sweep=("max_short", [0.0, 0.15, 0.30, 0.50]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Long-short mean-variance weights with a bounded short book."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    mu_h, S_h = mu * h, S * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    return _slsqp_weights(f, g, K, -float(p.max_short), float(p.max_weight))


def simulate(p, rng):
    """130/30 book held over the horizon vs equal weight."""
    w = optimal_weights(p)
    gross = float(np.abs(w).sum())
    return _outcome_paths(p, rng, w, {"gross_exposure": gross,
                                      "short_exposure": float(-np.minimum(w, 0.0).sum())})
''',
    ),
    # ------------------------------------------------------------------ 95
    dict(
        index=95,
        family="portfolio",
        slug="t-copula-scenario-mv",
        title="t-Copula Scenario Mean-Variance",
        summary="""Generates the estimation scenarios from a multivariate
Student-t instead of a Gaussian: a common chi-square shock divides every
asset's innovation, producing the fat tails and tail dependence that real
asset returns exhibit.  Mean-variance weights are then computed on the
sample moments of the t scenarios — automatically more conservative because
the t distribution's variance exceeds the Gaussian's.  Benchmarked against
the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Scenario generator.**  Draw $\mathbf{z}_s \sim N(0, I_K)$ and
$\chi_s \sim \chi^2_\nu$ independently and set

$$
\mathbf{g}_s \;=\; \frac{\mathbf{z}_s}{\sqrt{\chi_s/\nu}},
\qquad
\mathbf{R}_s \;=\; \boldsymbol{\mu}_h + L\,\mathbf{g}_s,
$$

with $L$ the Cholesky factor of the per-period covariance $\Sigma_h$.  The
$\mathbf{g}_s$ are multivariate $t_\nu(0, I_K)$ margins: $\mathbb{E}[g] = 0$,
$\mathrm{Cov}(g) = \frac{\nu}{\nu - 2} I_K$ for $\nu > 2$, and the common
denominator induces tail dependence — extreme moves arrive together, as in
crashes.

**Allocation.**  The sample moments of the t scenarios,

$$
\hat{\boldsymbol{\mu}}_t = \frac{1}{S}\sum_s \mathbf{R}_s,
\qquad
\hat{S}_t = \frac{1}{S}\sum_s(\mathbf{R}_s - \hat{\boldsymbol{\mu}}_t)
(\mathbf{R}_s - \hat{\boldsymbol{\mu}}_t)^{\top},
$$

replace the Gaussian moments in the long-only mean-variance programme.  The
inflation factor $\nu/(\nu-2)$ and the co-crash structure shrink the
solution's appetite for the high-beta equity blocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "estimation_scenarios": 4000, "nu": 5.0},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Number of t-distributed scenarios generated.",
                    "nu": "Degrees of freedom of the Student-t (lower = fatter tails)."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("nu", [3.0, 5.0, 8.0, 15.0]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def _t_scenarios(p, rng):
    """(S, K) multivariate-t scenario returns with the model's correlation structure."""
    S = int(p.estimation_scenarios)
    nu = float(p.nu)
    mu = _asset_inputs(p)[0]
    h = 1.0 / float(p.ppy)
    mu_h = mu * h
    S_h = _covariance(p) * h
    K = mu.size
    L = np.linalg.cholesky(S_h + 1e-12 * np.eye(K))
    z = rng.standard_normal((S, K))
    chi = rng.chisquare(nu, S)
    g = z / np.sqrt(chi / nu)[:, None]
    return mu_h[None, :] + g @ L.T


def simulate(p, rng):
    """Mean-variance on t-copula scenario moments vs equal weight."""
    R = _t_scenarios(p, rng)
    mu_s = R.mean(axis=0)
    S_s = np.cov(R, rowvar=False)
    K = mu_s.size
    gamma = float(p.risk_aversion)

    def f(w):
        return -float(w @ mu_s) + 0.5 * gamma * float(w @ S_s @ w)

    def g(w):
        return -mu_s + gamma * (S_s @ w)

    w = _slsqp_weights(f, g, K, 0.0, float(p.max_weight))
    return _outcome_paths(p, rng, w, {"sample_kurtosis_proxy": float(np.mean((R @ w) ** 4))})
''',
    ),
]
