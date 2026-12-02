"""Portfolio Optimization — models 66 to 70.

Nested clustered optimisation, tracking-error-constrained outperformance,
the Rockafellar-Uryasev mean-CVaR linear programme, Young's minimax-loss
programme and mean-semivariance allocation.  The scenario-based programmes
are estimated on a sample drawn from the shared one-factor universe.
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

SPECS = [
    # ------------------------------------------------------------------ 66
    dict(
        index=66,
        family="portfolio",
        slug="nested-clustered-optimisation",
        title="Nested Clustered Optimisation (NCO)",
        summary="""Lopez de Prado's two-level diversification: assets are grouped
by correlation distance into two clusters, the minimum-variance programme is
solved *inside* each cluster, and capital is then split *between* clusters by
inverse cluster volatility.  The separation of intra- and inter-cluster risk
budgeting is what makes the machine-learning-era estimator dramatically more
stable than a single global optimisation.  Benchmarked against the
equal-weighted naive book on the same scenarios.""",
        math=r"""
**Intra-cluster allocation.**  Partition the $K$ assets into clusters
$\mathcal{C}_1, \mathcal{C}_2$ by single-linkage clustering of the
correlation distance $d_{ij} = \sqrt{\tfrac12(1 - C_{ij})}$.  Within cluster
$c$, solve the long-only minimum-variance programme on the cluster
sub-covariance:

$$
\mathbf{w}_c \;=\; \arg\min_{\mathbf{w}}\; \mathbf{w}^{\top}\Sigma_c\mathbf{w}
\quad\text{s.t.}\quad \sum_{k \in c} w_k = 1,\;\; w_k \ge 0,
$$

and record the cluster variance
$\sigma_c^2 = \mathbf{w}_c^{\top}\Sigma_c\mathbf{w}_c$.

**Inter-cluster allocation.**  Capital is split across clusters in inverse
proportion to cluster volatility, $b_c \propto 1/\sigma_c$ with
$\sum_c b_c = 1$, and the final weights are the nested composition
$w_k = b_c\,w_{c,k}$ for $k \in c$.

**Why nested.**  A global mean-variance solve treats every pairwise
covariance as equally reliable; the nested estimator only trusts the
correlation matrix enough to form clusters, budgets risk between them with a
robust inverse-vol rule, and optimises only within homogeneous blocks —
exactly where the covariance is best conditioned.
""",
        defaults={**PF, "estimation_scenarios": 4000},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "estimation_scenarios": "Size of the scenario sample the clusters are estimated on."},
        imports="from scipy.cluster.hierarchy import fcluster, linkage\nfrom scipy.optimize import minimize\nfrom scipy.spatial.distance import squareform",
        weights="long_only",
        risk_test=False,
        sweep=("estimation_scenarios", [1000, 2000, 4000, 8000]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _gmv(sub):
    """Long-only minimum-variance weights of one cluster."""
    n = sub.shape[0]
    if n == 1:
        return np.array([1.0])
    return _slsqp_weights(
        lambda w: float(w @ sub @ w), lambda w: 2.0 * (sub @ w), n, 0.0, 1.0
    )


def _nco_weights(p, rng):
    """Nested clustered optimisation: GMV inside clusters, inverse-vol across them."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    cov = np.cov(R, rowvar=False)
    corr = np.corrcoef(R, rowvar=False)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    labels = fcluster(link, t=2, criterion="maxclust")
    K = cov.shape[0]
    w = np.zeros(K)
    cluster_vols = {}
    members = {}
    for c in np.unique(labels):
        items = np.flatnonzero(labels == c)
        sub = cov[np.ix_(items, items)]
        wc = _gmv(sub)
        members[c] = (items, wc)
        cluster_vols[c] = float(np.sqrt(wc @ sub @ wc))
    total_inv = sum(1.0 / v for v in cluster_vols.values())
    for c, (items, wc) in members.items():
        b = (1.0 / cluster_vols[c]) / total_inv
        w[items] = b * wc
    return w / w.sum()


def simulate(p, rng):
    """NCO weights held over the horizon vs equal weight."""
    w = _nco_weights(p, rng)
    return _outcome_paths(p, rng, w, {"effective_n": float(1.0 / np.sum(w ** 2))})
''',
    ),
    # ------------------------------------------------------------------ 67
    dict(
        index=67,
        family="portfolio",
        slug="tracking-error-minimising-outperformance",
        title="Tracking-Error-Minimising Outperformance",
        summary="""The index-enhancer's programme: minimise the variance of the
gap to the equal-weight benchmark — tracking error — subject to delivering at
least a target excess expected return.  The solution is the closest
risk-managed departure from the naive book that still earns the required
edge, and its risk-adjusted yield is benchmarked against that same book on
the same scenarios.""",
        math=r"""
**Programme.**  With benchmark $\bar{\mathbf{w}} = \mathbf{1}/K$, per-period
moments $(\boldsymbol{\mu}_h, \Sigma_h)$ and required annual excess return
$e$, the tracking-error programme is

$$
\min_{\mathbf{w}}\; (\mathbf{w} - \bar{\mathbf{w}})^{\top}\Sigma_h
                     (\mathbf{w} - \bar{\mathbf{w}})
\quad\text{s.t.}\quad
(\mathbf{w} - \bar{\mathbf{w}})^{\top}\boldsymbol{\mu}_h \;\ge\; h\,e,
\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

The objective is the squared tracking error
$\mathrm{TE}^2 = \mathbb{E}[(r_t - r_t^{\mathrm{bench}})^2]$ of the active
return, so the solution is the *smallest* active risk that still delivers the
promised edge — the classical trade-off sold by enhanced-index mandates.

**Risk-adjusted yield.**  The weights are held over the horizon; the model's
annualised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks, and the active share of the book is reported as a
diagnostic.
""",
        defaults={**PF, "max_weight": 0.40, "excess_target": 0.01},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "excess_target": "Required annual expected excess return over the equal-weight benchmark."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("excess_target", [0.0, 0.01, 0.02, 0.03]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Minimum tracking error subject to a target excess expected return."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    mu_h, S_h = mu * h, S * h
    wb = np.full(K, 1.0 / K)
    target = float(p.excess_target) * h

    def f(w):
        d = w - wb
        return float(d @ S_h @ d)

    def g(w):
        return 2.0 * (S_h @ (w - wb))

    constraint = {
        "type": "ineq",
        "fun": lambda w: float((w - wb) @ mu_h) - target,
        "jac": lambda w: mu_h,
    }
    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight), constraints=[constraint])


def simulate(p, rng):
    """Tracking-error book held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w, {"tracking_error": float(np.sqrt(
        (w - np.full(w.size, 1.0 / w.size)) @ (_covariance(p) / float(p.ppy))
        @ (w - np.full(w.size, 1.0 / w.size))))})
''',
    ),
    # ------------------------------------------------------------------ 68
    dict(
        index=68,
        family="portfolio",
        slug="mean-cvar-rockafellar-uryasev",
        title="Mean-CVaR Portfolio (Rockafellar-Uryasev)",
        summary="""Minimises the 95% conditional value-at-risk of the one-period
return distribution subject to matching the benchmark's expected return, via
the Rockafellar-Uryasev linear programme: CVaR is represented by an
auxiliary variable plus scenario shortfall slacks, turning a coherent tail
risk measure into a linear program solved with HiGHS.  Benchmarked against
the equal-weighted naive book on the same scenarios.""",
        math=r"""
**CVaR representation.**  For a loss $L = -\mathbf{w}^{\top}\mathbf{R}$ and
level $\beta$, the Rockafellar-Uryasev identity gives

$$
\mathrm{CVaR}_{\beta}(\mathbf{w})
 = \min_{\alpha \in \mathbb{R}}\;
   \alpha + \frac{1}{(1-\beta)}\,
   \mathbb{E}\big[(L - \alpha)^{+}\big],
$$

and the minimiser $\alpha^{\ast}$ is the $\beta$-VaR.  On a scenario sample
$\{\mathbf{R}_s\}$ the expectation is a finite sum, so the whole tail measure
becomes linear in $(\mathbf{w}, \alpha, \mathbf{u})$ with slacks
$u_s \ge -( \mathbf{w}^{\top}\mathbf{R}_s) - \alpha$, $u_s \ge 0$.

**Programme.**

$$
\min_{\mathbf{w},\alpha,\mathbf{u}}\;
\alpha + \frac{1}{S(1-\beta)}\sum_{s=1}^{S} u_s
\quad\text{s.t.}\quad
u_s \ge -\mathbf{w}^{\top}\mathbf{R}_s - \alpha,\;\;
u_s \ge 0,\;\;
\bar{\mathbf{R}}^{\top}\mathbf{w} \ge \bar{R},
\;\; \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

where $\bar{\mathbf{R}}$ is the scenario mean vector and $\bar{R}$ the
benchmark's mean per-period return, so the tail-minimal book still matches
the naive book's expected yield.  Solved as a linear program with HiGHS.

**Risk-adjusted yield.**  The CVaR-minimal weights are held over the horizon
and the realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.
""",
        defaults={**PF, "estimation_scenarios": 2000, "cvar_beta": 0.95, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Number of scenarios in the CVaR linear programme.",
                    "cvar_beta": "Tail level of the conditional value-at-risk objective."},
        imports="from scipy.optimize import linprog",
        weights="long_only",
        risk_test=False,
        sweep=("cvar_beta", [0.90, 0.95, 0.975, 0.99]),
        code=PORT_CORE + SCENARIOS + PORT_SIM2 + r'''
def _cvar_programme(p, rng):
    """Solve the mean-CVaR LP; returns (weights, scenario matrix, estimated CVaR)."""
    S = int(p.estimation_scenarios)
    R = _scenario_returns(p, rng, S)
    beta = float(p.cvar_beta)
    cap = float(p.max_weight)
    K = R.shape[1]
    mu_s = R.mean(axis=0)
    target = float(R.mean())

    c = np.concatenate([np.zeros(K), [1.0], np.full(S, 1.0 / (S * (1.0 - beta)))])
    A_tail = np.hstack([-R, -np.ones((S, 1)), -np.eye(S)])
    b_tail = np.zeros(S)
    A_ret = np.hstack([-mu_s[None, :], [[0.0]], np.zeros((1, S))])
    b_ret = np.array([-target])
    A_ub = np.vstack([A_ret, A_tail])
    b_ub = np.concatenate([b_ret, b_tail])
    A_eq = np.concatenate([np.ones(K), [0.0], np.zeros(S)])[None, :]
    bounds = [(0.0, cap)] * K + [(None, None)] + [(0.0, None)] * S

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    if not res.success:
        return np.full(K, 1.0 / K), R, float("nan")
    w = np.clip(res.x[:K], 0.0, None)
    return w / w.sum(), R, float(res.fun)


def simulate(p, rng):
    """CVaR-minimal weights held over the horizon vs equal weight."""
    w, R, cvar_est = _cvar_programme(p, rng)
    return _outcome_paths(p, rng, w, {"estimated_cvar": cvar_est})
''',
    ),
    # ------------------------------------------------------------------ 69
    dict(
        index=69,
        family="portfolio",
        slug="minimax-loss-young",
        title="Minimax-Loss Portfolio (Young 1998)",
        summary="""Young's minimax model: maximise the scenario-expected return
subject to a hard bound on the worst one-period loss across every scenario —
a max-min programme that becomes a linear program because the maximum loss
is controlled by one scenario inequality per draw.  The result is the most
aggressive book that never loses more than the allowed amount in any sampled
month, benchmarked against the equal-weighted naive book on the same
scenarios.""",
        math=r"""
**Programme.**  On a scenario sample $\{\mathbf{R}_s\}_{s=1}^{S}$ with mean
vector $\bar{\mathbf{R}}$ and loss bound $M$, Young's minimax model is

$$
\max_{\mathbf{w}}\; \bar{\mathbf{R}}^{\top}\mathbf{w}
\quad\text{s.t.}\quad
\mathbf{w}^{\top}\mathbf{R}_s \;\ge\; -M
\;\;\forall s,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

equivalently the LP

$$
\min_{\mathbf{w}}\; -\bar{\mathbf{R}}^{\top}\mathbf{w}
\quad\text{s.t.}\quad
-\mathbf{R}\mathbf{w} \le M\,\mathbf{1},\qquad
\mathbf{1}^{\top}\mathbf{w} = 1,\;\; \mathbf{0} \le \mathbf{w} \le w_{\max}\mathbf{1}.
$$

**Interpretation.**  Whereas variance penalises dispersion symmetrically,
the minimax rule bounds the *left tail directly*: the book takes the
highest expected return compatible with surviving the worst sampled month
with a loss of at most $M$.  As $M$ tightens the solution migrates towards
cash-like assets; as it loosens it converges to the maximum-expected-return
vertex.
""",
        defaults={**PF, "estimation_scenarios": 2000, "max_loss": 0.05, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Number of scenarios constrained by the minimax bound.",
                    "max_loss": "Largest tolerated one-period loss in any sampled scenario."},
        imports="from scipy.optimize import linprog",
        weights="long_only",
        risk_test=False,
        sweep=("max_loss", [0.03, 0.05, 0.08, 0.12]),
        code=PORT_CORE + SCENARIOS + PORT_SIM2 + r'''
def _minimax_programme(p, rng):
    """Young's minimax LP; returns (weights, scenario matrix)."""
    S = int(p.estimation_scenarios)
    R = _scenario_returns(p, rng, S)
    M = float(p.max_loss)
    cap = float(p.max_weight)
    K = R.shape[1]
    res = linprog(
        c=-R.mean(axis=0),
        A_ub=-R, b_ub=np.full(S, M),
        A_eq=np.ones((1, K)), b_eq=[1.0],
        bounds=[(0.0, cap)] * K, method="highs",
    )
    if not res.success:
        return np.full(K, 1.0 / K), R
    w = np.clip(res.x, 0.0, None)
    return w / w.sum(), R


def simulate(p, rng):
    """Minimax-loss weights held over the horizon vs equal weight."""
    w, R = _minimax_programme(p, rng)
    worst = float((R @ w).min())
    return _outcome_paths(p, rng, w, {"worst_scenario_return": worst})
''',
    ),
    # ------------------------------------------------------------------ 70
    dict(
        index=70,
        family="portfolio",
        slug="mean-semivariance",
        title="Mean-Semivariance Portfolio",
        summary="""Markowitz's own preferred refinement: replace variance with
semivariance, the second moment of returns *below* the benchmark's expected
return.  Upside surprises carry no penalty, so the rule shapes the loss tail
deliberately — the mean-variance ancestor of Sortino and downside-risk
investing.  Solved with SLSQP on a scenario sample and benchmarked against
the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Semivariance.**  With a per-period target $\tau$ (the benchmark's mean
scenario return), the semivariance of a portfolio is

$$
\mathrm{SV}(\mathbf{w}) \;=\;
\mathbb{E}\big[\big(\tau - \mathbf{w}^{\top}\mathbf{R}\big)^{+}\!\big)^2\big]
\;=\; \mathbb{E}\big[\min(\mathbf{w}^{\top}\mathbf{R} - \tau,\, 0)^2\big],
$$

which charges only outcomes worse than the target.

**Programme.**  On a scenario sample,

$$
\min_{\mathbf{w}}\;
\frac{1}{S}\sum_{s=1}^{S}\min(\mathbf{w}^{\top}\mathbf{R}_s - \tau,\, 0)^2
\quad\text{s.t.}\quad
\bar{\mathbf{R}}^{\top}\mathbf{w} \ge \tau,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  The objective is convex and continuously differentiable
with gradient $\frac{2}{S}\sum_s \min(\mathbf{w}^{\top}\mathbf{R}_s - \tau, 0)\,\mathbf{R}_s$,
and the return floor keeps the tail-shaping from collapsing the book into
cash.

**Risk-adjusted yield.**  The semivariance-minimal weights are held over the
horizon and the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.
""",
        defaults={**PF, "estimation_scenarios": 2000, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the semivariance is estimated on."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("estimation_scenarios", [1000, 2000, 4000, 8000]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def optimal_weights(p, rng):
    """Semivariance-minimal weights with a benchmark-matching return floor."""
    S = int(p.estimation_scenarios)
    R = _scenario_returns(p, rng, S)
    K = R.shape[1]
    mu_s = R.mean(axis=0)
    target = float(R.mean())

    def f(w):
        x = R @ w - target
        return float(np.mean(np.minimum(x, 0.0) ** 2))

    def g(w):
        x = np.minimum(R @ w - target, 0.0)
        return 2.0 * (x[:, None] * R).mean(axis=0)

    constraint = {
        "type": "ineq",
        "fun": lambda w: float(mu_s @ w) - target,
        "jac": lambda w: mu_s,
    }
    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight), constraints=[constraint])


def simulate(p, rng):
    """Semivariance-minimal weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w)
''',
    ),
]
