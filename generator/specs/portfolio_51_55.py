"""Portfolio Optimization — models 51 to 55.

The first five models are the classical allocation rules on the shared
eight-asset universe of ``_common.PORTFOLIO``: Markowitz mean-variance, the
global minimum-variance book, the maximum-Sharpe tangency portfolio, equal
risk contribution (risk parity) and inverse-volatility weighting.  Every spec
prepends the shared fragments (asset inputs, bounded SLSQP solver, path
simulation) and contributes only its own mathematics.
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
)

PF = {**BASE, **PORTFOLIO}
PF_DOC = {**BASE_DOC, **PORTFOLIO_DOC}

SPECS = [
    # ------------------------------------------------------------------ 51
    dict(
        index=51,
        family="portfolio",
        slug="markowitz-mean-variance",
        title="Markowitz Mean-Variance Allocation",
        summary="""Allocates across eight asset classes with the Markowitz (1952)
mean-variance rule: expected returns and the one-factor covariance of the
universe are annualised, and long-only weights maximise expected return minus
a risk-aversion penalty on portfolio variance, subject to a per-asset cap.
The resulting risk-adjusted yield is benchmarked against the equal-weighted
naive book on the same simulated scenarios.""",
        math=r"""
**Per-period moments.**  With annual expected returns $\boldsymbol{\mu}$ and
the one-factor covariance
$\Sigma = \boldsymbol{\beta}\boldsymbol{\beta}^{\top}\sigma_f^2 + \mathrm{diag}(\mathbf{d})$
(where $\beta_k$ loads asset $k$ on the common market factor of volatility
$\sigma_f$ and $d_k$ is its idiosyncratic variance), the monthly moments used
by the optimiser are $\boldsymbol{\mu}_h = h\,\boldsymbol{\mu}$ and
$\Sigma_h = h\,\Sigma$ with $h = 1/\text{ppy}$.

**Allocation rule.**  Weights solve the long-only quadratic programme

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}\boldsymbol{\mu}_h
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  $\gamma$ is the risk aversion: $\gamma \to 0$ concentrates
in the highest-$\mu$ assets, larger $\gamma$ spreads risk towards the
minimum-variance book.

**Risk-adjusted yield.**  The model holds $\mathbf{w}$ for the whole horizon;
its period return is $r_t = \mathbf{w}^{\top}\mathbf{R}_t$ where
$\mathbf{R}_t$ is the vector of asset returns in period $t$, and the reported
Sharpe ratio of the annualised yield is compared with the equal-weight
benchmark $\bar{\mathbf{w}} = \mathbf{1}/K$ simulated on identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("risk_aversion", [1.0, 2.0, 4.0, 8.0]),
        code=MV_LONG_ONLY + PORT_CORE + PORT_SIM2 + r'''
def simulate(p, rng):
    """Long-only mean-variance weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    mu = _asset_inputs(p)[0]
    utility = float(w @ mu) - 0.5 * float(p.risk_aversion) * float(w @ _covariance(p) @ w)
    return _outcome_paths(p, rng, w, {"utility": utility})
''',
    ),
    # ------------------------------------------------------------------ 52
    dict(
        index=52,
        family="portfolio",
        slug="global-minimum-variance",
        title="Global Minimum-Variance Portfolio",
        summary="""Ignores expected returns entirely and minimises portfolio
variance: weights solve the long-only global minimum-variance problem on the
one-factor covariance of the eight-asset universe.  The rule is the
$\gamma \to \infty$ limit of mean-variance optimisation and is robust to
expected-return estimation error — its risk-adjusted yield comes purely from
diversification, benchmarked against the equal-weighted naive book.""",
        math=r"""
**Allocation rule.**  With the annual one-factor covariance $\Sigma$ of the
asset universe, weights solve

$$
\min_{\mathbf{w}}\; \mathbf{w}^{\top}\Sigma\,\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP (gradient $2\Sigma\mathbf{w}$).  No expected returns enter
the problem, which is why the rule is the estimation-error-robust limit of the
Markowitz problem: it is the left-most point of the constrained efficient
frontier.

**Risk-adjusted yield.**  The minimum-variance weights are held for the whole
horizon, $r_t = \mathbf{w}^{\top}\mathbf{R}_t$, and the annualised Sharpe
ratio is compared with the equal-weight benchmark on identical simulated
shocks.  Because the book tilts towards the low-volatility asset classes, its
yield is modest but its volatility — and therefore its Sharpe ratio — is
favourable.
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
    """Long-only global minimum-variance weights."""
    S = _covariance(p)
    K = S.shape[0]
    return _slsqp_weights(
        lambda w: float(w @ S @ w),
        lambda w: 2.0 * (S @ w),
        K, 0.0, float(p.max_weight),
    )


def simulate(p, rng):
    """Minimum-variance weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w, {"variance": float(w @ _covariance(p) @ w)})
''',
    ),
    # ------------------------------------------------------------------ 53
    dict(
        index=53,
        family="portfolio",
        slug="tangency-maximum-sharpe",
        title="Maximum-Sharpe Tangency Portfolio",
        summary="""Finds the long-only tangency portfolio: the constrained
allocation whose expected excess return per unit of volatility is highest.
Weights maximise the Sharpe ratio of the expected return directly, subject to
the per-asset cap, and the realised risk-adjusted yield is benchmarked
against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Allocation rule.**  With annual moments $(\boldsymbol{\mu}, \Sigma)$ of the
asset universe, weights solve the fractional programme

$$
\max_{\mathbf{w}}\;
\frac{\mathbf{w}^{\top}\boldsymbol{\mu}}{\sqrt{\mathbf{w}^{\top}\Sigma\mathbf{w}}}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

i.e. the Sharpe ratio of the *expected* one-year return.  The objective is
scale-invariant, so the budget constraint $\sum w_k = 1$ fixes the leverage;
the solution is the tangency point of the constrained efficient frontier.

**Risk-adjusted yield.**  The tangency weights are held for the whole horizon
and the *realised* annualised Sharpe ratio of $r_t = \mathbf{w}^{\top}\mathbf{R}_t$
is compared with the equal-weight benchmark on identical shocks — the
estimation-free test of whether maximising the plug-in Sharpe ratio survives
simulation.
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
    """Long-only weights maximising the expected Sharpe ratio."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size

    def neg_sharpe(w):
        var = max(float(w @ S @ w), 1e-18)
        return -float(w @ mu) / np.sqrt(var)

    return _slsqp_weights(neg_sharpe, None, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Tangency weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    mu = _asset_inputs(p)[0]
    expected_sharpe = float(w @ mu) / max(np.sqrt(float(w @ _covariance(p) @ w)), 1e-12)
    return _outcome_paths(p, rng, w, {"expected_sharpe": expected_sharpe})
''',
    ),
    # ------------------------------------------------------------------ 54
    dict(
        index=54,
        family="portfolio",
        slug="risk-parity-equal-risk-contribution",
        title="Risk Parity: Equal Risk Contribution",
        summary="""Allocates so that every asset class contributes the same share
of portfolio variance — the equal-risk-contribution (risk parity) rule of
Maillard-Roncalli-Teiletche.  Weights solve a log-barrier programme whose
first-order condition equates the risk contributions w_k times the marginal
variance (Sigma w)_k, giving a book whose risk is spread evenly across the
universe.  Its risk-adjusted yield is benchmarked against the equal-weighted
naive book on the same scenarios.""",
        math=r"""
**Risk contributions.**  The variance of a portfolio $\mathbf{w}$ under
covariance $\Sigma$ decomposes as
$\sigma_p^2 = \sum_k \mathrm{RC}_k$ with risk contributions
$\mathrm{RC}_k = w_k\,(\Sigma\mathbf{w})_k$.  Risk parity requires
$\mathrm{RC}_k = \sigma_p^2 / K$ for every asset.

**Allocation rule.**  The equal-risk-contribution weights are the normalised
solution of the convex log-barrier programme

$$
\min_{\mathbf{w} > 0}\; \frac{1}{2}\,\mathbf{w}^{\top}\Sigma\mathbf{w}
   - \frac{1}{K}\sum_{k=1}^{K}\ln w_k,
$$

because its first-order condition
$\Sigma\mathbf{w} = \frac{1}{K}\,\mathbf{1}/\mathbf{w}$ implies
$w_k(\Sigma\mathbf{w})_k = 1/K$ for all $k$: the risk contributions are equal
by construction.  The solution is rescaled to $\sum_k w_k = 1$ (risk
contributions are scale-invariant) and held for the whole horizon.

**Risk-adjusted yield.**  Realised period returns
$r_t = \mathbf{w}^{\top}\mathbf{R}_t$ are annualised into the reported Sharpe
ratio and compared with the equal-weight benchmark simulated on the same
shocks; risk parity typically beats equal weight because it under-weights the
high-beta equity blocks.
""",
        defaults={**PF},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility)."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("factor_vol", [0.10, 0.15, 0.20, 0.25]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Equal-risk-contribution weights via the log-barrier formulation."""
    S = _covariance(p)
    K = S.shape[0]

    def f(w):
        return 0.5 * float(w @ S @ w) - np.log(np.maximum(w, 1e-12)).sum() / K

    def g(w):
        return S @ w - 1.0 / (K * np.maximum(w, 1e-12))

    return _slsqp_weights(f, g, K, 1e-6, 10.0)


def simulate(p, rng):
    """Risk-parity weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    rc = w * (_covariance(p) @ w)
    rc = rc / max(rc.sum(), 1e-18)
    return _outcome_paths(p, rng, w, {"rc_dispersion": float(rc.std())})
''',
    ),
    # ------------------------------------------------------------------ 55
    dict(
        index=55,
        family="portfolio",
        slug="inverse-volatility",
        title="Inverse-Volatility Weighting",
        summary="""The simplest risk-based rule: each asset class receives a
weight proportional to the inverse of its volatility.  The book equalises the
*stand-alone* risk budget across assets (ignoring correlations), is fully
analytic — no optimiser, no estimation error beyond the volatilities — and
its risk-adjusted yield is benchmarked against the equal-weighted naive book
on the same simulated scenarios.""",
        math=r"""
**Allocation rule.**  With annual volatilities
$\sigma_k = \sqrt{\Sigma_{kk}}$ of the asset classes,

$$
w_k \;=\; \frac{1/\sigma_k}{\sum_{j=1}^{K} 1/\sigma_j},
$$

so every position carries the same stand-alone volatility contribution
$w_k\sigma_k = \text{const}$.  Correlations are deliberately ignored; the
rule is the analytic, estimation-robust limit of risk parity and of
minimum-variance weighting when the correlation structure is unknown.

**Risk-adjusted yield.**  The weights are held for the whole horizon,
$r_t = \mathbf{w}^{\top}\mathbf{R}_t$, and the annualised Sharpe ratio is
compared with the equal-weight benchmark on identical shocks.  Tilting away
from the high-volatility equity blocks towards bonds and cash typically
lowers yield but lowers volatility by more, raising the Sharpe ratio.
""",
        defaults={**PF},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility)."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("factor_vol", [0.10, 0.15, 0.20, 0.25]),
        code=PORT_CORE + PORT_SIM2 + r'''
def optimal_weights(p):
    """Weights proportional to inverse volatility."""
    vols = _asset_inputs(p)[1]
    w = 1.0 / np.maximum(vols, 1e-12)
    return w / w.sum()


def simulate(p, rng):
    """Inverse-volatility weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w, {"standalone_vol": float(w @ _asset_inputs(p)[1])})
''',
    ),
]
