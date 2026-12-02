"""Portfolio Optimization — models 71 to 75.

Drawdown-control programmes (max-drawdown-constrained and conditional
drawdown-at-risk), the two tail-ratio rules (Omega, Rachev) and the
robust box-uncertainty allocation.  The drawdown and ratio models estimate on
simulated path or scenario samples drawn from the shared one-factor universe.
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


def _dd_helper() -> str:
    return r'''
def _path_max_drawdown(P, w):
    """Per-path maximum drawdown of weights ``w`` on paths P (S, T, K); negative values."""
    Rpath = np.einsum("ijk,k->ij", P, w)
    cum = np.cumprod(1.0 + Rpath, axis=1)
    peak = np.maximum.accumulate(cum, axis=1)
    return (cum / np.maximum(peak, 1e-12) - 1.0).min(axis=1)
'''


SPECS = [
    # ------------------------------------------------------------------ 71
    dict(
        index=71,
        family="portfolio",
        slug="max-drawdown-constrained",
        title="Max-Drawdown-Constrained Portfolio",
        summary="""Adds the constraint practitioners actually care about to the
mean-variance programme: the expected maximum drawdown of the book, measured
across a sample of simulated paths, may not exceed a fixed limit
(Chekhlov-Uryasev-Zabarankin).  The programme is solved with SLSQP, the
drawdown constraint entering as a nonlinear inequality, and the resulting
risk-adjusted yield is benchmarked against the equal-weighted naive book on
the same scenarios.""",
        math=r"""
**Drawdown.**  On a path of period returns $r_1, \dots, r_T$ with compounded
value $P_t = \prod_{s \le t}(1 + r_s)$, the maximum drawdown is

$$
\mathrm{MaxDD} \;=\; \min_{1 \le t \le T}\;
\frac{P_t}{\max_{s \le t} P_s} - 1 \;\le\; 0.
$$

For weights $\mathbf{w}$ on simulated asset paths
$\{P^{(j)}_{t,k}\}$ the expected maximum drawdown is the path average
$\widehat{\mathrm{MaxDD}}(\mathbf{w}) =
\frac{1}{J}\sum_j \mathrm{MaxDD}^{(j)}(\mathbf{w})$.

**Programme.**  With per-period moments $(\boldsymbol{\mu}_h, \Sigma_h)$ and
drawdown limit $D$,

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}\boldsymbol{\mu}_h
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad
\widehat{\mathrm{MaxDD}}(\mathbf{w}) \;\ge\; -D,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP, the drawdown inequality entering as a nonlinear constraint
evaluated on the path sample.  Tightening $D$ forces the book away from the
high-beta equity blocks exactly as a risk officer's limit would.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "estimation_paths": 800, "max_drawdown_limit": 0.10},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_paths": "Number of simulated paths the drawdown constraint is measured on.",
                    "max_drawdown_limit": "Largest tolerated expected maximum drawdown (fraction of capital)."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("max_drawdown_limit", [0.06, 0.08, 0.10, 0.15]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + _dd_helper() + r'''
def optimal_weights(p, rng):
    """Mean-variance weights subject to an expected maximum-drawdown limit."""
    P = _asset_paths(p, rng, int(p.estimation_paths))
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    mu_h, S_h = mu * h, S * h
    limit = float(p.max_drawdown_limit)

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    constraint = {"type": "ineq",
                  "fun": lambda w: float(_path_max_drawdown(P, w).mean()) + limit}
    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight), constraints=[constraint])


def simulate(p, rng):
    """Drawdown-constrained weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    P = _asset_paths(p, rng, int(p.estimation_paths))
    return _outcome_paths(p, rng, w, {"expected_maxdd": float(_path_max_drawdown(P, w).mean())})
''',
    ),
    # ------------------------------------------------------------------ 72
    dict(
        index=72,
        family="portfolio",
        slug="conditional-drawdown-at-risk",
        title="Conditional Drawdown-at-Risk Portfolio",
        summary="""Minimises the conditional drawdown-at-risk (CDaR) — the mean of
the worst 5% of simulated path drawdowns — subject to matching the benchmark's
expected return.  CDaR is the drawdown analogue of CVaR: a coherent, tail
sensitive risk measure that penalises the depth of the worst paths rather than
average dispersion.  Benchmarked against the equal-weighted naive book on the
same scenarios.""",
        math=r"""
**Measure.**  With per-path maximum drawdowns
$\mathrm{dd}_j(\mathbf{w})$, $j = 1, \dots, J$ (each $\le 0$), ordered
$\mathrm{dd}_{(1)} \le \dots \le \mathrm{dd}_{(J)}$, the conditional
drawdown-at-risk at level $\beta$ is the tail mean

$$
\mathrm{CDaR}_{\beta}(\mathbf{w}) \;=\;
\frac{1}{(1-\beta)J}\sum_{j=1}^{(1-\beta)J} \mathrm{dd}_{(j)}(\mathbf{w}),
$$

i.e. the average of the most severe $(1-\beta)$ fraction of drawdown
realisations.

**Programme.**  Subject to matching the benchmark's expected per-period
return $\tau = \bar{\mathbf{w}}^{\top}\boldsymbol{\mu}_h$,

$$
\min_{\mathbf{w}}\; \mathrm{CDaR}_{\beta}(\mathbf{w})
\quad\text{s.t.}\quad
\boldsymbol{\mu}_h^{\top}\mathbf{w} \ge \tau,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP on a simulated path sample.  Where variance is blind to the
*sequence* of returns, CDaR responds directly to the worst peak-to-trough
experiences, tilting the book towards assets with shallow drawdown profiles.
""",
        defaults={**PF, "estimation_paths": 800, "cdar_beta": 0.95, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_paths": "Number of simulated paths the drawdown tail is measured on.",
                    "cdar_beta": "Tail level of the conditional drawdown-at-risk objective."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("cdar_beta", [0.90, 0.95, 0.975, 0.99]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + _dd_helper() + r'''
def _cdar(P, w, beta):
    """Tail mean of the most severe (1 - beta) fraction of path drawdowns."""
    dd = np.sort(_path_max_drawdown(P, w))
    n_tail = max(1, int(round((1.0 - beta) * dd.size)))
    return float(dd[:n_tail].mean())


def optimal_weights(p, rng):
    """Weights minimising conditional drawdown-at-risk at a benchmark-matching return."""
    P = _asset_paths(p, rng, int(p.estimation_paths))
    mu = _asset_inputs(p)[0]
    K = mu.size
    h = 1.0 / float(p.ppy)
    mu_h = mu * h
    target = float(mu_h.mean())
    beta = float(p.cdar_beta)

    constraint = {"type": "ineq",
                  "fun": lambda w: float(mu_h @ w) - target,
                  "jac": lambda w: mu_h}
    return _slsqp_weights(
        lambda w: _cdar(P, w, beta), None, K, 0.0, float(p.max_weight),
        constraints=[constraint],
    )


def simulate(p, rng):
    """CDaR-minimal weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    P = _asset_paths(p, rng, int(p.estimation_paths))
    return _outcome_paths(p, rng, w, {"cdar_estimate": _cdar(P, w, float(p.cdar_beta))})
''',
    ),
    # ------------------------------------------------------------------ 73
    dict(
        index=73,
        family="portfolio",
        slug="omega-ratio",
        title="Omega-Ratio Portfolio",
        summary="""Maximises the Omega ratio — the probability-weighted gains
above a threshold divided by the probability-weighted losses below it
(Keating-Shadwick).  With the threshold set at the benchmark's expected
return, Omega rewards exactly the part of the distribution that beats the
naive book and punishes exactly the part that lags, using the whole
distribution rather than a variance proxy.  Benchmarked against the
equal-weighted naive book on the same scenarios.""",
        math=r"""
**Ratio.**  For threshold $L$ (per-period) and portfolio return
$r = \mathbf{w}^{\top}\mathbf{R}$,

$$
\Omega_L(\mathbf{w}) \;=\;
\frac{\mathbb{E}\big[(r - L)^{+}\big]}
     {\mathbb{E}\big[(L - r)^{+}\big]},
$$

the ratio of the expected excess over the threshold to the expected shortfall
below it.  $\Omega_L > 1$ means the book beats the threshold on average;
because both tails enter with their true probabilities, Omega is sensitive to
skewness and tail shape, not just variance.

**Programme.**  On a scenario sample with $L$ equal to the benchmark's mean
per-period return,

$$
\max_{\mathbf{w}}\;
\frac{\frac{1}{S}\sum_s (\mathbf{w}^{\top}\mathbf{R}_s - L)^{+}}
     {\frac{1}{S}\sum_s (L - \mathbf{w}^{\top}\mathbf{R}_s)^{+}}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved by minimising the negative ratio with SLSQP (the positive-part
functions make the objective locally smooth almost everywhere).
""",
        defaults={**PF, "estimation_scenarios": 2500, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the Omega ratio is estimated on."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("estimation_scenarios", [1000, 2500, 5000, 10000]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _omega(R, w, L):
    """Omega ratio of weights ``w`` on scenarios R at threshold L."""
    x = R @ w - L
    gains = float(np.mean(np.maximum(x, 0.0)))
    losses = float(np.mean(np.maximum(-x, 0.0)))
    return gains / max(losses, 1e-12)


def optimal_weights(p, rng):
    """Weights maximising the scenario Omega ratio at the benchmark threshold."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    K = R.shape[1]
    L = float(R.mean())
    return _slsqp_weights(
        lambda w: -_omega(R, w, L), None, K, 0.0, float(p.max_weight)
    )


def simulate(p, rng):
    """Omega-maximal weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 74
    dict(
        index=74,
        family="portfolio",
        slug="rachev-ratio",
        title="Rachev-Ratio Portfolio",
        summary="""Maximises the Rachev (reward-to-risk) ratio: the expected gain in
the best 5% of scenarios divided by the expected loss in the worst 5%.  Both
numerator and denominator are tail quantities, so the rule explicitly trades
right-tail upside against left-tail disaster and is a natural objective for
absolute-return mandates.  Benchmarked against the equal-weighted naive book
on the same scenarios.""",
        math=r"""
**Ratio.**  With scenario portfolio returns $r_s = \mathbf{w}^{\top}\mathbf{R}_s$
and tail level $\alpha$,

$$
\mathrm{Rachev}_{\alpha}(\mathbf{w}) \;=\;
\frac{\mathbb{E}\big[r_s \mid r_s \ge q_{1-\alpha}(r)\big]}
     {\mathbb{E}\big[-r_s \mid r_s \le q_{\alpha}(r)\big]},
$$

the average of the best $(1-\alpha)$ fraction of outcomes over the magnitude
of the average of the worst $\alpha$ fraction — a tail counterpart of the
Sharpe ratio in which dispersion is replaced by genuine tail expectations.

**Programme.**  On a scenario sample,

$$
\max_{\mathbf{w}}\; \mathrm{Rachev}_{\alpha}(\mathbf{w})
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved by minimising the negative ratio with SLSQP.  The objective is
scale-free in the scenario sample and directly rewards assets with fat right
tails and thin left tails — commodities and equity upside — while penalising
deep-loss exposures.
""",
        defaults={**PF, "estimation_scenarios": 2500, "rachev_alpha": 0.05, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the ratio is estimated on.",
                    "rachev_alpha": "Tail mass of both the gain and the loss tail."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("rachev_alpha", [0.025, 0.05, 0.10, 0.20]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _rachev(R, w, alpha):
    """Rachev ratio: mean of the best (1 - alpha) tail over the magnitude of the worst alpha tail."""
    x = np.sort(R @ w)
    S = x.size
    n_tail = max(1, int(round(alpha * S)))
    gains = float(x[-n_tail:].mean())
    losses = float(-x[:n_tail].mean())
    return gains / max(losses, 1e-12)


def optimal_weights(p, rng):
    """Weights maximising the scenario Rachev ratio."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    K = R.shape[1]
    alpha = float(p.rachev_alpha)
    return _slsqp_weights(
        lambda w: -_rachev(R, w, alpha), None, K, 0.0, float(p.max_weight)
    )


def simulate(p, rng):
    """Rachev-maximal weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 75
    dict(
        index=75,
        family="portfolio",
        slug="robust-box-uncertainty",
        title="Robust Portfolio with Box Uncertainty",
        summary="""Assumes every expected return is only known up to a symmetric
error band and optimises the worst case: the robust mean-variance programme
with box uncertainty collapses to mean-variance on returns shrunk by the
band half-width, an explicit hedge against estimation error.  Benchmarked
against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Uncertainty set.**  The true expected per-period return vector lies in the
box $\boldsymbol{\mu}_h + \boldsymbol{\delta}$ with
$|\delta_k| \le \varepsilon_h = h\,\varepsilon$ for every asset.

**Robust programme.**  Maximising the worst-case utility over the box,

$$
\max_{\mathbf{w}}\; \min_{|\delta_k| \le \varepsilon_h}
\big[(\boldsymbol{\mu}_h + \boldsymbol{\delta})^{\top}\mathbf{w}
      - \frac{\gamma}{2}\mathbf{w}^{\top}\Sigma_h\mathbf{w}\big]
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

For long-only weights the inner minimisation is solved at
$\delta_k = -\varepsilon_h$ (shrink every expected return by the full band),
so the robust programme is exactly the nominal mean-variance programme on the
shrunk means

$$
\boldsymbol{\mu}_h^{\mathrm{rob}} = \boldsymbol{\mu}_h - \varepsilon_h\mathbf{1},
$$

a uniformly more pessimistic prior that penalises concentration in
high-return assets — the Bertsimas-Sim view of robustness in its simplest
(box) form.

**Risk-adjusted yield.**  The robust weights are held over the horizon and
the realised Sharpe ratio is compared with the equal-weight benchmark on
identical simulated shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40, "mu_uncertainty": 0.02},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "mu_uncertainty": "Half-width of the expected-return error band (annual)."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("mu_uncertainty", [0.0, 0.01, 0.02, 0.04]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Worst-case mean-variance weights under box uncertainty of the means."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    eps_h = float(p.mu_uncertainty) * h
    mu_h = mu * h - eps_h          # worst case over the box for w >= 0
    S_h = S * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Robust box-uncertainty weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w, {"shrunk_return": float(
        w @ (_asset_inputs(p)[0] - float(p.mu_uncertainty)))})
''',
    ),
]
