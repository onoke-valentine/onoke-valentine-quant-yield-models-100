"""Portfolio Optimization — models 61 to 65.

Black-Litterman with explicit views, the two classic shrinkage estimators
(Ledoit-Wolf covariance, James-Stein means), Michaud's resampled efficiency
and Lopez de Prado's hierarchical risk parity.  The estimation-based models
all learn from a scenario sample drawn from the same one-factor universe, so
their benchmarks stay comparable with the rest of the collection.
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


def _mv_code(docstring: str) -> str:
    """Long-only mean-variance on caller-supplied annual (mu, Sigma) moments."""
    return r'''
def _mv_weights(p, mu, S):
    """Long-only mean-variance weights on annual moments (mu, S)."""
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    K = mu.size
    mu_h, S_h = np.asarray(mu, dtype=float) * h, np.asarray(S, dtype=float) * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))
'''


SPECS = [
    # ------------------------------------------------------------------ 61
    dict(
        index=61,
        family="portfolio",
        slug="black-litterman-explicit-views",
        title="Black-Litterman Portfolio with Explicit Views",
        summary="""The full Black-Litterman model with two absolute views — EM
equity outperforms its equilibrium return by two points, commodities
underperform by one and a half — whose confidence is encoded in the
Omega matrix.  Expected returns are the precision-weighted posterior between
the equilibrium prior and the views, and long-only mean-variance weights on
that posterior are benchmarked against the equal-weighted naive book on the
same scenarios.""",
        math=r"""
**Views.**  With prior $\boldsymbol{\pi} = \gamma\Sigma\mathbf{w}_{\mathrm{eq}}$
and view matrix $P$ (one row per view), the views state
$P\boldsymbol{\mu} = \mathbf{q} + \boldsymbol{\varepsilon}$,
$\boldsymbol{\varepsilon} \sim N(0, \Omega)$, with the Idzorek-style
confidence $\Omega = \tau\,\mathrm{diag}(P\Sigma P^{\top})$.

**Posterior.**  The Black-Litterman posterior expected returns are

$$
\boldsymbol{\mu}_{\mathrm{BL}}
 = \boldsymbol{\pi}
   + \tau\Sigma P^{\top}\big(P\,\tau\Sigma\,P^{\top} + \Omega\big)^{-1}
     \big(\mathbf{q} - P\boldsymbol{\pi}\big),
$$

a precision-weighted compromise: confident views move the posterior a long
way, diffuse views barely dent the prior.

**Allocation.**  Long-only mean-variance on the per-period posterior
moments $(h\,\boldsymbol{\mu}_{\mathrm{BL}},\, h\Sigma)$ under the shared
risk aversion and position caps, held over the horizon and compared with the
equal-weight benchmark on identical simulated shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "tau": 0.05, "view_edge_em": 0.02, "view_edge_cmd": -0.015},
        params_doc={**PF_DOC,
                    "risk_aversion": "Risk aversion used in the reverse optimisation and the allocation.",
                    "max_weight": "Long-only position cap per asset class.",
                    "tau": "Black-Litterman scaling of the prior covariance.",
                    "view_edge_em": "Absolute view: EM equity beats its equilibrium return by this annual amount.",
                    "view_edge_cmd": "Absolute view: commodities lag their equilibrium return by this annual amount."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("tau", [0.02, 0.05, 0.10, 0.20]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + _mv_code("") + r'''
def _views(p, S):
    """View matrix P and view vector q for the two absolute views."""
    K = S.shape[0]
    pi = float(p.risk_aversion) * (S @ np.full(K, 1.0 / K))
    P = np.zeros((2, K))
    P[0, 1] = 1.0                       # EM equity
    P[1, 4] = 1.0                       # commodities
    q = P @ pi + np.array([float(p.view_edge_em), float(p.view_edge_cmd)])
    return pi, P, q


def optimal_weights(p):
    """Long-only mean-variance weights on the Black-Litterman posterior."""
    S = _covariance(p)
    pi, P, q = _views(p, S)
    tau = float(p.tau)
    tS = tau * S
    Omega = np.diag(np.diag(P @ tS @ P.T))
    middle = P @ tS @ P.T + Omega
    mu_bl = pi + tS @ P.T @ np.linalg.solve(middle, q - P @ pi)
    return _mv_weights(p, mu_bl, S)


def simulate(p, rng):
    """Posterior-weights book vs equal weight on identical shocks."""
    w = optimal_weights(p)
    S = _covariance(p)
    pi, P, q = _views(p, S)
    tau = float(p.tau)
    tS = tau * S
    Omega = np.diag(np.diag(P @ tS @ P.T))
    mu_bl = pi + tS @ P.T @ np.linalg.solve(P @ tS @ P.T + Omega, q - P @ pi)
    return _outcome_paths(p, rng, w, {"posterior_dispersion": float(mu_bl.std())})
''',
    ),
    # ------------------------------------------------------------------ 62
    dict(
        index=62,
        family="portfolio",
        slug="ledoit-wolf-shrinkage-covariance",
        title="Ledoit-Wolf Shrinkage-Covariance Portfolio",
        summary="""Replaces the one-factor covariance with the Ledoit-Wolf
(2004) well-conditioned estimator learned from a scenario sample: the sample
covariance is shrunk towards a scaled-identity target with the
asymptotically optimal intensity, removing the estimation noise that makes
sample-covariance mean-variance portfolios unstable.  The shrunk covariance
then feeds the standard long-only mean-variance allocation, benchmarked
against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Estimator.**  From a scenario sample $\{\mathbf{R}_s\}$ with centred data
$X$, sample covariance $\hat{S} = X^{\top}X/S$ and average variance
$\bar{v} = \mathrm{tr}(\hat{S})/K$, the Ledoit-Wolf estimator shrinks towards
the scaled identity target $\bar{v}I$:

$$
\hat{S}_{\mathrm{LW}} \;=\; \delta\,\bar{v} I \;+\; (1 - \delta)\,\hat{S},
\qquad
\delta \;=\; \frac{\beta}{\gamma}\,\wedge\,1,
$$

where $\beta$ aggregates the sampling variation of the sample covariance
entries and $\gamma = \|\hat{S} - \bar{v}I\|_F^2 / K$ measures the dispersion
of the sample around the target; $\delta$ is chosen to minimise the expected
Frobenius loss, so the estimator is well-conditioned even in small samples.

**Allocation.**  The model's expected returns are combined with the annualised
shrunk covariance $\text{ppy}\,\hat{S}_{\mathrm{LW}}$ in the long-only
mean-variance programme; the weights are held over the horizon and the
realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40, "estimation_scenarios": 4000},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the covariance is estimated on."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("estimation_scenarios", [1000, 2000, 4000, 8000]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + _mv_code("") + r'''
def _ledoit_wolf(p, rng):
    """Ledoit-Wolf shrunk annual covariance (scaled-identity target) and the intensity."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    X = R - R.mean(axis=0)
    n, K = X.shape
    X2 = X ** 2
    emp = X.T @ X / n
    emp_trace = X2.sum(axis=0) / n
    mu = float(emp_trace.mean())
    beta_ = float((X2.T @ X2).sum())
    delta_ = float(((X.T @ X) ** 2).sum()) / (n * n)
    beta = 1.0 / (K * n) * (beta_ / n - delta_)
    delta = delta_ - 2.0 * mu * float(emp_trace.sum()) + K * mu ** 2
    delta /= K
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else max(0.0, min(1.0, beta / delta))
    S_lw = shrink * mu * np.eye(K) + (1.0 - shrink) * emp
    return S_lw * float(p.ppy), shrink


def simulate(p, rng):
    """Mean-variance on the shrunk covariance vs equal weight."""
    S_lw, shrink = _ledoit_wolf(p, rng)
    mu = _asset_inputs(p)[0]
    w = _mv_weights(p, mu, S_lw)
    return _outcome_paths(p, rng, w, {"shrinkage": shrink})
''',
    ),
    # ------------------------------------------------------------------ 63
    dict(
        index=63,
        family="portfolio",
        slug="james-stein-shrinkage-means",
        title="James-Stein Shrinkage-Means Portfolio",
        summary="""Shrinks the scenario-sample expected returns toward their grand
mean with the positive-part James-Stein factor before optimising: the
plug-in sample means are the noisiest input of mean-variance optimisation,
and the JS estimator provably dominates them in total squared error whenever
more than two assets are held.  The shrunk means feed the long-only
mean-variance rule, benchmarked against the equal-weighted naive book on the
same scenarios.""",
        math=r"""
**Estimator.**  With sample means $\hat{\mathbf{m}}$ from $S$ scenarios and
grand mean $\bar{m} = \mathbf{1}^{\top}\hat{\mathbf{m}}/K$, the positive-part
James-Stein estimator is

$$
\hat{\boldsymbol{\mu}}_{\mathrm{JS}}
 \;=\; \bar{m}\,\mathbf{1}
     + \max\!\Big(0,\; 1 - \frac{(K-2)\,\bar{\sigma}^2}
     {\|\hat{\mathbf{m}} - \bar{m}\mathbf{1}\|^2}\Big)
       \big(\hat{\mathbf{m}} - \bar{m}\mathbf{1}\big),
$$

where $\bar{\sigma}^2$ is the average sampling variance of the mean
estimates.  The shrinkage factor is a continuous version of "discard the
signal when it is weaker than the noise": dispersed, significant sample
differences survive almost intact while noise is flattened to the grand mean.

**Allocation.**  The annualised shrunk means
$\text{ppy}\,\hat{\boldsymbol{\mu}}_{\mathrm{JS}}$ replace the model's
expected returns in the long-only mean-variance programme; the weights are
held over the horizon and the realised Sharpe ratio is compared with the
equal-weight benchmark on identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40, "estimation_scenarios": 4000},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the means are estimated on."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("estimation_scenarios", [1000, 2000, 4000, 8000]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + _mv_code("") + r'''
def _james_stein(p, rng):
    """Positive-part James-Stein shrunk annual means and the shrinkage factor."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    S, K = R.shape
    m = R.mean(axis=0)
    X = R - m
    sig2 = float((X ** 2).mean(axis=0).mean()) / S     # average sampling variance of the means
    d2 = float(((m - m.mean()) ** 2).sum())
    c = max(0.0, 1.0 - (K - 2) * sig2 / max(d2, 1e-18))
    mu_js = m.mean() + c * (m - m.mean())
    return mu_js * float(p.ppy), c


def simulate(p, rng):
    """Mean-variance on James-Stein means vs equal weight."""
    mu_js, c = _james_stein(p, rng)
    w = _mv_weights(p, mu_js, _covariance(p))
    return _outcome_paths(p, rng, w, {"shrinkage_factor": c})
''',
    ),
    # ------------------------------------------------------------------ 64
    dict(
        index=64,
        family="portfolio",
        slug="resampled-efficiency-michaud",
        title="Resampled-Efficiency Portfolio (Michaud)",
        summary="""Michaud's answer to Markowitz error maximisation: bootstrap the
scenario sample, solve the long-only mean-variance programme on every
resample and average the resulting weights.  Averaging over estimation noise
produces a deliberately diversified book whose composition is stable, and
its risk-adjusted yield is benchmarked against the equal-weighted naive book
on the same scenarios.""",
        math=r"""
**Resampling.**  From a scenario sample of size $S$, draw $B$ bootstrap
samples $\{\mathbf{R}^{(b)}_s\}_{s=1}^{S}$ (with replacement) and solve on
each the long-only mean-variance programme

$$
\mathbf{w}^{(b)} = \arg\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\hat{\boldsymbol{\mu}}_b
 - \frac{\gamma}{2}\,\mathbf{w}^{\top}\hat{S}_b\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

with $(\hat{\boldsymbol{\mu}}_b, \hat{S}_b)$ the per-period sample moments of
resample $b$.

**Estimator.**  The resampled-efficient weights are the bootstrap average

$$
\mathbf{w}^{\mathrm{RE}} \;=\; \frac{1}{B}\sum_{b=1}^{B}\mathbf{w}^{(b)}.
$$

A single Markowitz solution is an extreme point that concentrates on the
luckiest sample estimates; averaging over resamples washes that extremeness
out, at the cost of a slight expected-return haircut traded for stability
and breadth.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "estimation_scenarios": 2500, "resamples": 40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of each bootstrap resample.",
                    "resamples": "Number of bootstrap resamples averaged over."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("resamples", [10, 20, 40, 80]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def optimal_weights(p, rng):
    """Bootstrap-averaged long-only mean-variance weights."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    S, K = R.shape
    gamma = float(p.risk_aversion)
    cap = float(p.max_weight)
    acc = np.zeros(K)
    for _ in range(int(p.resamples)):
        idx = rng.integers(0, S, S)
        Rb = R[idx]
        mu_b = Rb.mean(axis=0)
        S_b = np.cov(Rb, rowvar=False)

        def f(w, mu_b=mu_b, S_b=S_b):
            return -float(w @ mu_b) + 0.5 * gamma * float(w @ S_b @ w)

        def g(w, mu_b=mu_b, S_b=S_b):
            return -mu_b + gamma * (S_b @ w)

        acc = acc + _slsqp_weights(f, g, K, 0.0, cap)
    return acc / int(p.resamples)


def simulate(p, rng):
    """Resampled-efficient weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w, {"effective_n": float(1.0 / np.sum(w ** 2))})
''',
    ),
    # ------------------------------------------------------------------ 65
    dict(
        index=65,
        family="portfolio",
        slug="hierarchical-risk-parity",
        title="Hierarchical Risk Parity (Lopez de Prado)",
        summary="""Builds the portfolio top-down instead of inverting the
covariance: assets are ordered by correlation distance, the ordering is
turned into a quasi-diagonal matrix, and capital is split recursively
between the two halves of every cluster in inverse proportion to cluster
variance.  Correlation information enters only through the tree, which makes
the allocation robust to covariance estimation noise.  Benchmarked against
the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Step 1 — tree.**  From the scenario-sample correlation matrix $C$, define
the distance $d_{ij} = \sqrt{\tfrac{1}{2}(1 - C_{ij})}$ and build the
single-linkage dendrogram of the $K$ assets.

**Step 2 — quasi-diagonalisation.**  The dendrogram leaves define an ordering
$\mathcal{O}$ in which similar assets sit next to each other, so the
reordered covariance is nearly banded (largest entries near the diagonal).

**Step 3 — recursive bisection.**  Starting from the full ordering, split
every cluster in two along the ordering and allocate capital between the
halves by inverse cluster variance:

$$
\alpha \;=\; 1 - \frac{\sigma^2_1}{\sigma^2_1 + \sigma^2_2},
\qquad
\sigma^2_c \;=\; \mathbf{w}_c^{\top}\Sigma_c\mathbf{w}_c,
\quad
w_{c,k} \propto 1/\Sigma_{c,kk},
$$

recursing until every asset is its own cluster.

**Why it works.**  HRP never inverts $\Sigma$ and never uses expected
returns: the tree supplies the diversification structure and the bisection
supplies the risk budgeting, so small perturbations of the correlation
matrix move the weights only slightly — the property Markowitz
optimisation lacks.
""",
        defaults={**PF, "estimation_scenarios": 4000},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "estimation_scenarios": "Size of the scenario sample the correlation tree is estimated on."},
        imports="from scipy.cluster.hierarchy import linkage\nfrom scipy.spatial.distance import squareform",
        weights="long_only",
        risk_test=False,
        sweep=("estimation_scenarios", [1000, 2000, 4000, 8000]),
        code=PORT_CORE + SCENARIOS + PORT_SIM2 + r'''
def _quasi_order(link, K):
    """Leaf order of the dendrogram: similar assets end up adjacent."""
    def expand(node):
        if node < K:
            return [int(node)]
        return expand(int(link[node - K, 0])) + expand(int(link[node - K, 1]))
    return expand(int(link[-1, 0])) + expand(int(link[-1, 1]))


def _cluster_var(cov, items):
    """Variance of the inverse-variance portfolio of a cluster of assets."""
    sub = cov[np.ix_(items, items)]
    w = 1.0 / np.diag(sub)
    w = w / w.sum()
    return float(w @ sub @ w)


def _hrp_weights(p, rng):
    """Hierarchical risk parity weights from a scenario sample."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    cov = np.cov(R, rowvar=False)
    K = cov.shape[0]
    corr = np.corrcoef(R, rowvar=False)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = _quasi_order(link, K)

    w = np.zeros(K)
    w[:] = 1.0
    clusters = [list(order)]
    while clusters:
        nxt = []
        for items in clusters:
            if len(items) <= 1:
                continue
            half = len(items) // 2
            left, right = items[:half], items[half:]
            v1, v2 = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1.0 - v1 / max(v1 + v2, 1e-18)
            w[left] = w[left] * alpha
            w[right] = w[right] * (1.0 - alpha)
            nxt.extend([left, right])
        clusters = nxt
    return w / w.sum()


def simulate(p, rng):
    """HRP weights held over the horizon vs equal weight."""
    w = _hrp_weights(p, rng)
    return _outcome_paths(p, rng, w, {"effective_n": float(1.0 / np.sum(w ** 2))})
''',
    ),
]
