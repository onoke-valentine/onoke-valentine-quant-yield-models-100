"""Portfolio Optimization — models 56 to 60.

Maximum diversification, the minimum-correlation algorithm, the Kelly
growth-optimal book and its fractional version, and the Black-Litterman
equilibrium prior.  Signal-free rules use the shared one-factor moments;
scenario-based rules (Kelly) estimate on a synthetic sample drawn from the
same model.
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
    # ------------------------------------------------------------------ 56
    dict(
        index=56,
        family="portfolio",
        slug="maximum-diversification",
        title="Maximum-Diversification Portfolio",
        summary="""Maximises the diversification ratio — the weighted average of
stand-alone asset volatilities divided by total portfolio volatility
(Christoffersen-Chou).  The rule captures the largest possible correlation
diversification benefit: it prefers assets whose risk cancels in the
portfolio even when their stand-alone risk is high.  Its risk-adjusted yield
is benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Diversification ratio.**  For weights $\mathbf{w}$ with volatilities
$\boldsymbol{\sigma} = \mathrm{diag}(\Sigma)^{1/2}$, the diversification
ratio is

$$
\mathrm{DR}(\mathbf{w}) \;=\;
\frac{\mathbf{w}^{\top}\boldsymbol{\sigma}}
     {\sqrt{\mathbf{w}^{\top}\Sigma\mathbf{w}}}
\;\ge\; 1,
$$

equal to 1 for a single asset and larger the more the holdings decorrelate.

**Allocation rule.**  Weights solve the fractional programme

$$
\max_{\mathbf{w}}\; \mathrm{DR}(\mathbf{w})
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

with SLSQP.  No expected returns enter the objective — like minimum variance
the rule is estimation-robust — but it rewards high-volatility assets whose
factor loadings differ, so it diversifies across risk sources rather than
minimising risk.

**Risk-adjusted yield.**  The weights are held over the horizon; the realised
annualised Sharpe ratio of $r_t = \mathbf{w}^{\top}\mathbf{R}_t$ is compared
with the equal-weight benchmark on identical simulated shocks.
""",
        defaults={**PF, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("max_weight", [0.20, 0.30, 0.40, 0.60]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Long-only weights maximising the diversification ratio."""
    vols = _asset_inputs(p)[1]
    S = _covariance(p)
    K = vols.size

    def neg_dr(w):
        var = max(float(w @ S @ w), 1e-18)
        return -float(w @ vols) / np.sqrt(var)

    return _slsqp_weights(neg_dr, None, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Maximum-diversification weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    vols = _asset_inputs(p)[1]
    dr = float(w @ vols) / max(np.sqrt(float(w @ _covariance(p) @ w)), 1e-12)
    return _outcome_paths(p, rng, w, {"diversification_ratio": dr})
''',
    ),
    # ------------------------------------------------------------------ 57
    dict(
        index=57,
        family="portfolio",
        slug="minimum-correlation-algorithm",
        title="Minimum-Correlation Algorithm (Varadi)",
        summary="""An iterative heuristic that builds a low-correlation book
without inverting the raw covariance: at each pass the correlation matrix is
reweighted by the current holdings, inverted, clipped to long-only and
renormalised, so assets that co-move with what is already owned are
penalised.  The fixed point is a diversified, estimation-light allocation
benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Algorithm.**  Start from the correlation matrix
$C = D^{-1/2}\Sigma D^{-1/2}$ with $D = \mathrm{diag}(\Sigma)$ and iterate,
for $i = 1, \dots, I$:

$$
\tilde{C}^{(i)} = C \circ \big(\mathbf{w}^{(i-1)}\mathbf{w}^{(i-1)\top}\big)
                 + \varepsilon I,
\qquad
\mathbf{v}^{(i)} = \max\!\big(\tilde{C}^{(i)-1}\mathbf{1},\, 0\big),
\qquad
\mathbf{w}^{(i)} = \mathbf{v}^{(i)} / \mathbf{1}^{\top}\mathbf{v}^{(i)},
$$

starting from $\mathbf{w}^{(0)} = \mathbf{1}/K$.  The elementwise product
$\circ$ scales every pairwise correlation by the product of the two current
weights, so co-movement between *held* assets dominates the inverse and the
next iterate flees it.

**Why it works.**  Inverting the raw correlation matrix (the classic
minimum-correlation heuristic) is dominated by estimation noise in small
cross-sections; the weight-scaled matrix concentrates the inversion on the
correlations that matter for the current book, and the clip-renormalise step
keeps every iterate long-only.

**Risk-adjusted yield.**  The final iterate is held over the horizon and its
annualised Sharpe ratio is compared with the equal-weight benchmark on
identical simulated shocks.
""",
        defaults={**PF, "mca_iterations": 5},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "mca_iterations": "Number of weight-scaled inversion passes."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("mca_iterations", [1, 3, 5, 10]),
        code=PORT_CORE + PORT_SIM2 + r'''
def optimal_weights(p):
    """Iterative minimum-correlation weights (Varadi-style weight scaling)."""
    S = _covariance(p)
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    K = S.shape[0]
    w = np.full(K, 1.0 / K)
    for _ in range(int(p.mca_iterations)):
        Cw = C * np.outer(w, w) + 1e-8 * np.eye(K)
        inv = np.linalg.pinv(Cw) @ np.ones(K)
        inv = np.clip(inv, 1e-8, None)
        w = inv / inv.sum()
    return w


def simulate(p, rng):
    """Minimum-correlation weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    S = _covariance(p)
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    return _outcome_paths(p, rng, w, {"avg_held_correlation": float(w @ C @ w)})
''',
    ),
    # ------------------------------------------------------------------ 58
    dict(
        index=58,
        family="portfolio",
        slug="kelly-growth-optimal",
        title="Kelly Growth-Optimal Portfolio",
        summary="""Maximises the expected logarithmic growth rate of wealth —
the Kelly (1956) criterion — directly on a scenario sample: weights maximise
the average of $\ln(1 + \mathbf{w}^{\top}\mathbf{R})$ over simulated monthly
returns, capped long-only.  Unlike mean-variance the objective punishes
large losses exponentially, and the realised risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Growth criterion.**  Reinvesting a fraction $\mathbf{w}$ of wealth every
period compounds at $G(\mathbf{w}) = \mathbb{E}\ln(1 + \mathbf{w}^{\top}\mathbf{R})$;
maximising $G$ maximises the long-run growth rate of wealth.  On a scenario
sample $\{\mathbf{R}_s\}_{s=1}^{S}$ drawn from the one-factor model,

$$
\max_{\mathbf{w}}\;
\frac{1}{S}\sum_{s=1}^{S}\ln\!\big(1 + \mathbf{w}^{\top}\mathbf{R}_s\big)
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

The objective is concave with gradient
$-\frac{1}{S}\sum_s \mathbf{R}_s / (1 + \mathbf{w}^{\top}\mathbf{R}_s)$,
so SLSQP converges reliably; the cap $w_{\max}$ tempers the full-Kelly
aggressiveness and keeps every scenario return above $-100\%$.

**Risk-adjusted yield.**  The estimated Kelly weights are held over the
simulated horizon; the annualised Sharpe ratio of
$r_t = \mathbf{w}^{\top}\mathbf{R}_t$ is compared with the equal-weight
benchmark on identical shocks.  Kelly maximises growth, not Sharpe, so its
volatility is visibly higher than the mean-variance book's.
""",
        defaults={**PF, "estimation_scenarios": 4000, "max_weight": 0.30},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Position cap tempering the full-Kelly solution.",
                    "estimation_scenarios": "Size of the scenario sample the log-growth objective is estimated on."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("max_weight", [0.15, 0.20, 0.30, 0.40]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def kelly_weights(p, R):
    """Weights maximising the scenario-average log growth rate."""
    K = R.shape[1]

    def f(w):
        return -np.log(np.maximum(1.0 + R @ w, 1e-9)).mean()

    def g(w):
        denom = np.maximum(1.0 + R @ w, 1e-9)
        return -(R / denom[:, None]).mean(axis=0)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Kelly weights estimated on a scenario sample, held over the horizon."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    w = kelly_weights(p, R)
    growth = float(np.log(np.maximum(1.0 + R @ w, 1e-9)).mean() * p.ppy)
    return _outcome_paths(p, rng, w, {"log_growth": growth})
''',
    ),
    # ------------------------------------------------------------------ 59
    dict(
        index=59,
        family="portfolio",
        slug="fractional-kelly",
        title="Fractional-Kelly Portfolio",
        summary="""Blends the full Kelly growth-optimal book with the cash-like
asset: the risky sleeve receives a fraction f of capital, the remainder earns
the cash return.  Half-Kelly and its neighbours cut the exponential growth
rate only marginally while removing most of the full-Kelly drawdown — the
classic practical answer to Kelly's aggressiveness.  Benchmarked against the
equal-weighted naive book on the same scenarios.""",
        math=r"""
**Fractional blending.**  Let $\mathbf{w}^{\ast}$ solve the capped Kelly
programme of the growth-optimal model and let $f \in (0, 1]$ be the Kelly
fraction.  The implemented book is

$$
\mathbf{w} \;=\; f\,\mathbf{w}^{\ast} + (1 - f)\,\mathbf{e}_{\text{cash}},
$$

where $\mathbf{e}_{\text{cash}}$ is the unit vector of the cash-like asset,
so the risky exposure is scaled by $f$ and the balance compounds at the cash
rate.

**Growth-drawdown trade-off.**  For small $f$ the growth rate is
approximately quadratic in $f$, $G(f) \approx f\,G^{\ast} -
\tfrac{1}{2}f(1-f)\,\sigma_g^2$, while drawdowns scale linearly with $f$:
half-Kelly retains roughly three-quarters of the growth with half the
variance.  The sensitivity sweep over $f$ exhibits exactly this curvature.

**Risk-adjusted yield.**  The blended weights are held over the horizon and
the annualised Sharpe ratio is compared with the equal-weight benchmark on
identical simulated shocks.
""",
        defaults={**PF, "estimation_scenarios": 4000, "max_weight": 0.30, "kelly_fraction": 0.5},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Position cap tempering the full-Kelly solution.",
                    "estimation_scenarios": "Size of the scenario sample the log-growth objective is estimated on.",
                    "kelly_fraction": "Fraction of capital in the risky Kelly sleeve (0.5 = half-Kelly)."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("kelly_fraction", [0.25, 0.50, 0.75, 1.0]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def kelly_weights(p, R):
    """Full-Kelly weights maximising the scenario-average log growth rate."""
    K = R.shape[1]

    def f(w):
        return -np.log(np.maximum(1.0 + R @ w, 1e-9)).mean()

    def g(w):
        denom = np.maximum(1.0 + R @ w, 1e-9)
        return -(R / denom[:, None]).mean(axis=0)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Kelly sleeve scaled to the chosen fraction, balance in the cash-like asset."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    wk = kelly_weights(p, R)
    f = float(p.kelly_fraction)
    w = f * wk
    w[-1] += 1.0 - f
    growth = float(np.log(np.maximum(1.0 + R @ w, 1e-9)).mean() * p.ppy)
    return _outcome_paths(p, rng, w, {"log_growth": growth, "kelly_fraction": f})
''',
    ),
    # ------------------------------------------------------------------ 60
    dict(
        index=60,
        family="portfolio",
        slug="black-litterman-equilibrium-prior",
        title="Black-Litterman Equilibrium-Prior Portfolio",
        summary="""Runs Black-Litterman with no explicit views: the prior expected
returns are the equilibrium returns implied by reverse-optimising the
equal-weight benchmark under the shared risk aversion, and the posterior
collapses to that prior.  Mean-variance weights are then computed on the
equilibrium returns — the standard, well-conditioned starting point of the
Black-Litterman machinery, benchmarked against the equal-weighted naive
book on the same scenarios.""",
        math=r"""
**Equilibrium prior.**  Reverse optimisation of a reference book
$\mathbf{w}_{\mathrm{eq}} = \mathbf{1}/K$ under risk aversion $\gamma$ gives
the equilibrium excess returns

$$
\boldsymbol{\pi} \;=\; \gamma\,\Sigma\,\mathbf{w}_{\mathrm{eq}}.
$$

**Posterior with no views.**  The Black-Litterman posterior is

$$
\boldsymbol{\mu}_{\mathrm{BL}}
 = \boldsymbol{\pi}
   + \tau\Sigma P^{\top}\big(P\,\tau\Sigma\,P^{\top} + \Omega\big)^{-1}
     \big(\mathbf{q} - P\boldsymbol{\pi}\big),
$$

which reduces to $\boldsymbol{\mu}_{\mathrm{BL}} = \boldsymbol{\pi}$ when the
view matrix $P$ is empty.  The point of the exercise: the prior alone already
produces sensible, stable weights, and any view set perturbs it gently
because the posterior is a precision-weighted average rather than a
plug-in estimate.

**Allocation.**  Long-only mean-variance on the per-period equilibrium
moments $(h\boldsymbol{\pi},\, h\Sigma)$:

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}(h\boldsymbol{\pi})
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}(h\Sigma)\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Risk aversion used both in the reverse optimisation and the allocation.",
                    "max_weight": "Long-only position cap per asset class."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("risk_aversion", [1.0, 2.0, 4.0, 8.0]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def equilibrium_returns(p):
    """Equilibrium excess returns implied by reverse-optimising the equal-weight book."""
    S = _covariance(p)
    K = S.shape[0]
    return float(p.risk_aversion) * (S @ np.full(K, 1.0 / K))


def optimal_weights(p):
    """Long-only mean-variance weights on the equilibrium prior."""
    S = _covariance(p)
    K = S.shape[0]
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    pi = equilibrium_returns(p)
    mu_h, S_h = pi * h, S * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Equilibrium-prior weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    pi = equilibrium_returns(p)
    return _outcome_paths(p, rng, w, {"pi_dispersion": float(pi.std())})
''',
    ),
]
