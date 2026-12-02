"""Portfolio Optimization — models 86 to 90.

Regime-switching allocation, Kalman-filtered means, RiskMetrics EWMA
covariance, GARCH volatility scaling and transaction-cost-aware optimisation.
The state-space and volatility models are calibrated on a synthetic history
drawn from the shared one-factor universe; the regime model reacts to the
simulated paths themselves.
"""
from __future__ import annotations

from _common import (
    BASE,
    BASE_DOC,
    HISTORY,
    PORTFOLIO,
    PORTFOLIO_DOC,
    PORT_CORE,
    PORT_SIM2,
    QP_SLSQP,
)

PF = {**BASE, **PORTFOLIO}
PF_DOC = {**BASE_DOC, **PORTFOLIO_DOC}


def _gamma_mv() -> str:
    """Long-only mean-variance on the model moments at a caller-supplied risk aversion."""
    return r'''
def _mv_book(p, gamma):
    """Long-only mean-variance weights at risk aversion ``gamma`` on model moments."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    h = 1.0 / float(p.ppy)
    mu_h, S_h = mu * h, S * h
    K = mu.size

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def _gmv_book(p):
    """Long-only global minimum-variance weights."""
    S = _covariance(p)
    K = S.shape[0]
    return _slsqp_weights(
        lambda w: float(w @ S @ w), lambda w: 2.0 * (S @ w), K, 0.0, float(p.max_weight)
    )
'''


SPECS = [
    # ------------------------------------------------------------------ 86
    dict(
        index=86,
        family="portfolio",
        slug="regime-switching-allocation",
        title="Markov Regime-Switching Allocation",
        summary="""Two-regime allocation driven by realised volatility: while
the trailing volatility of the equal-weight market book stays below a
threshold the strategy holds the mean-variance risk-on book; above it, the
book flips to the minimum-variance risk-off allocation until calm returns.
Regimes are detected on the simulated paths themselves, so the allocation is
genuinely state dependent, and the path-wise risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Regime detection.**  With the equal-weight book's period returns
$\bar r_{t}$ observed on the path, the trailing volatility estimate is

$$
\hat\sigma_t \;=\; \sqrt{\text{ppy}\;
\frac{1}{n}\sum_{u=t-n+1}^{t} \bar r_u^2},
\qquad
\mathrm{regime}_t \;=\;
\begin{cases}
\text{bull}, & \hat\sigma_t \le \bar\sigma,\\
\text{bear}, & \hat\sigma_t > \bar\sigma,
\end{cases}
$$

a two-state Markov chain whose transitions are triggered by the volatility
threshold $\bar\sigma$ rather than by estimated transition probabilities.

**Allocation.**  In the bull regime the book holds the mean-variance weights
$\mathbf{w}_{\mathrm{MV}}(\gamma)$; in the bear regime it holds the
minimum-variance weights $\mathbf{w}_{\mathrm{GMV}}$:

$$
\mathbf{w}_t \;=\;
\mathbf{1}\{\mathrm{regime}_t = \text{bull}\}\,\mathbf{w}_{\mathrm{MV}}
 + \mathbf{1}\{\mathrm{regime}_t = \text{bear}\}\,\mathbf{w}_{\mathrm{GMV}},
\qquad
r_t \;=\; \mathbf{w}_t^{\top}\mathbf{R}_t.
$$

**Risk-adjusted yield.**  The switching book's period returns are collected
path-wise, annualised, and compared with the equal-weight benchmark on
identical shocks; the bull/bear split of time is reported as a diagnostic.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "regime_window": 6, "regime_vol_threshold": 0.15},
        params_doc={**PF_DOC,
                    "risk_aversion": "Risk aversion of the bull-regime mean-variance book.",
                    "max_weight": "Long-only position cap per asset class.",
                    "regime_window": "Length of the trailing volatility window, in periods.",
                    "regime_vol_threshold": "Annualised volatility level separating bull from bear."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("regime_vol_threshold", [0.10, 0.15, 0.20, 0.25]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + _gamma_mv() + r'''
def simulate(p, rng):
    """Path-wise regime switching between the MV and GMV books."""
    P = _asset_paths(p, rng, int(p.n_paths))
    S, T, K = P.shape
    w_bull = _mv_book(p, float(p.risk_aversion))
    w_bear = _gmv_book(p)
    rb_all = P.mean(axis=2)
    window = max(1, int(p.regime_window))
    threshold = float(p.regime_vol_threshold)

    W = np.empty((S, T, K))
    r = np.zeros((T, S))
    for t in range(T):
        lo = max(0, t - window)
        hist = rb_all[:, lo:t] if t > 0 else np.zeros((S, 1))
        vol = np.sqrt(float(p.ppy) * np.mean(hist ** 2, axis=1))
        bull = (vol <= threshold)[:, None]
        W[:, t, :] = np.where(bull, w_bull[None, :], w_bear[None, :])
        r[t] = np.einsum("sk,sk->s", P[:, t, :], W[:, t, :])

    bull_share = float(np.mean(np.all(np.isclose(W, w_bull[None, None, :]), axis=2)))
    return Outcome(
        r=r, rb=rb_all.T.copy(), w=w_bull.copy(),
        extra={"bull_share": bull_share},
    )
''',
    ),
    # ------------------------------------------------------------------ 87
    dict(
        index=87,
        family="portfolio",
        slug="kalman-filtered-means",
        title="Kalman-Filtered Expected Returns",
        summary="""Treats each asset's expected return as an unobserved random walk
observed through noisy monthly returns and estimates it with the Kalman
filter of a local-level state-space model.  The filtered means replace the
static model means in the long-only mean-variance programme, giving an
allocation that adapts to drifting return regimes instead of assuming them
constant.  Benchmarked against the equal-weighted naive book on the same
scenarios.""",
        math=r"""
**State-space model.**  For each asset $k$ the local-level model is

$$
m_{t,k} \;=\; m_{t-1,k} + \eta_{t,k}, \qquad \eta_{t,k} \sim N(0, q),
\qquad
R_{t,k} \;=\; m_{t,k} + \varepsilon_{t,k}, \qquad
\varepsilon_{t,k} \sim N(0, \sigma_k^2 h),
$$

with the observation variance fixed at the asset's model variance per period.

**Filter.**  The Kalman recursion over the synthetic history is

$$
P_{t|t-1} = P_{t-1} + q,\qquad
G_t = \frac{P_{t|t-1}}{P_{t|t-1} + \sigma_k^2 h},\qquad
m_t = m_{t-1} + G_t (R_t - m_{t-1}),\qquad
P_t = (1 - G_t) P_{t|t-1},
$$

vectorised across the $K$ assets.  The terminal filtered state
$\mathbf{m}_H$ is the estimate of the current per-period expected return;
annualising gives $\boldsymbol{\mu}^{\mathrm{KF}} = \text{ppy}\,\mathbf{m}_H$.

**Allocation.**  Long-only mean-variance on
$(\boldsymbol{\mu}^{\mathrm{KF}}, \Sigma)$ with the shared risk aversion and
caps; the realised Sharpe ratio is compared with the equal-weight benchmark
on identical simulated shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "lookback": 60, "state_var": 1e-05},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "lookback": "Length of the synthetic history the filter runs on, in months.",
                    "state_var": "Innovation variance q of the random-walk state."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("lookback", [12, 24, 36, 60]),
        code=PORT_CORE + QP_SLSQP + HISTORY + PORT_SIM2 + _gamma_mv() + r'''
def _kalman_means(p, rng):
    """Terminal Kalman-filtered expected returns (annual) of the local-level model."""
    R_hist = _history_returns(p, rng, int(p.lookback))
    mu, vols, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    K = mu.size
    obs_var = (vols ** 2) * h
    q = float(p.state_var)
    m = R_hist[0].copy()
    Pcov = np.ones(K)
    for t in range(1, R_hist.shape[0]):
        Pcov = Pcov + q
        gain = Pcov / (Pcov + obs_var)
        m = m + gain * (R_hist[t] - m)
        Pcov = (1.0 - gain) * Pcov
    return m * float(p.ppy)


def simulate(p, rng):
    """Mean-variance on Kalman-filtered means vs equal weight."""
    mu_kf = _kalman_means(p, rng)
    S = _covariance(p)
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    K = mu_kf.size
    mu_h, S_h = mu_kf * h, S * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    w = _slsqp_weights(f, g, K, 0.0, float(p.max_weight))
    return _outcome_paths(p, rng, w, {"kf_dispersion": float(mu_kf.std())})
''',
    ),
    # ------------------------------------------------------------------ 88
    dict(
        index=88,
        family="portfolio",
        slug="ewma-covariance-riskmetrics",
        title="EWMA-Covariance Portfolio (RiskMetrics)",
        summary="""Replaces the static covariance with the exponentially weighted
moving average estimator of RiskMetrics: each month's demeaned outer product
enters with geometrically decaying weight, so the risk model responds to
recent volatility while remaining a single scalar recursion.  The EWMA
covariance feeds the standard long-only mean-variance allocation, benchmarked
against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Estimator.**  With decay factor $\lambda$ and demeaned returns
$\mathbf{x}_t = \mathbf{R}_t - \boldsymbol{\mu}_h$, the EWMA covariance
recursion is

$$
\Sigma^{\mathrm{EWMA}}_t \;=\;
\lambda\,\Sigma^{\mathrm{EWMA}}_{t-1}
   + (1 - \lambda)\,\mathbf{x}_t\mathbf{x}_t^{\top},
$$

initialised at the sample covariance of the first observations.  The implied
weight of an observation $j$ periods old is
$(1-\lambda)\lambda^{j}$ — an exponential forgetting profile with effective
memory $1/(1-\lambda)$ periods, the J.P. Morgan RiskMetrics convention with
$\lambda = 0.94$ at the monthly horizon.

**Allocation.**  The model's expected returns are combined with the annualised
EWMA covariance $\text{ppy}\,\Sigma^{\mathrm{EWMA}}_H$ in the long-only
mean-variance programme.  When the synthetic history ends in a turbulent
stretch the EWMA covariance inflates the equity blocks and the solution
de-risks — volatility clustering enters the weights through the estimator.

**Risk-adjusted yield.**  The weights are held over the horizon and the
realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "lookback": 60, "ewma_lambda": 0.94},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "lookback": "Length of the synthetic history the recursion runs on, in months.",
                    "ewma_lambda": "RiskMetrics decay factor of the EWMA recursion."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("ewma_lambda", [0.90, 0.94, 0.97, 0.99]),
        code=PORT_CORE + QP_SLSQP + HISTORY + PORT_SIM2 + _gamma_mv() + r'''
def _ewma_cov(p, rng):
    """Annual EWMA covariance from the synthetic history (RiskMetrics recursion)."""
    R_hist = _history_returns(p, rng, int(p.lookback))
    mu = _asset_inputs(p)[0]
    h = 1.0 / float(p.ppy)
    lam = float(p.ewma_lambda)
    burn = min(20, R_hist.shape[0] - 1)
    S = np.cov(R_hist[:burn], rowvar=False)
    for t in range(burn, R_hist.shape[0]):
        x = R_hist[t] - mu * h
        S = lam * S + (1.0 - lam) * np.outer(x, x)
    return S * float(p.ppy)


def simulate(p, rng):
    """Mean-variance on the EWMA covariance vs equal weight."""
    S_ewma = _ewma_cov(p, rng)
    mu = _asset_inputs(p)[0]
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    K = mu.size
    mu_h, S_h = mu * h, S_ewma * h

    def f(w):
        return -float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)

    def g(w):
        return -mu_h + gamma * (S_h @ w)

    w = _slsqp_weights(f, g, K, 0.0, float(p.max_weight))
    return _outcome_paths(p, rng, w, {"ewma_vol": float(np.sqrt(w @ S_ewma @ w))})
''',
    ),
    # ------------------------------------------------------------------ 89
    dict(
        index=89,
        family="portfolio",
        slug="garch-volatility-scaling",
        title="GARCH Volatility-Scaling Portfolio",
        summary="""Forecasts each asset's next-month variance with a GARCH(1,1)
recursion fitted to the synthetic history and weights the book by inverse
forecast volatility.  Volatility clustering — quiet months breeding quiet
months, turbulence persisting — is exactly what GARCH captures, and the
resulting inverse-volatility book leans into calm assets and away from
recently turbulent ones.  Benchmarked against the equal-weighted naive book
on the same scenarios.""",
        math=r"""
**Recursion.**  With the sample variance $\tilde\sigma_k^2$ of the history as
the unconditional anchor and parameters $(\alpha, \beta)$ with
$\alpha + \beta < 1$, the GARCH(1,1) variance recursion per asset is

$$
\sigma^2_{t,k} \;=\;
(1 - \alpha - \beta)\,\tilde\sigma_k^2
   + \alpha\,R_{t-1,k}^2
   + \beta\,\sigma^2_{t-1,k},
$$

run over the synthetic history; the one-step forecast
$\sigma^2_{H+1,k}$ is the model's estimate of next month's variance.
Persistence $\alpha + \beta$ near one makes the forecast long-memory; the
unconditional term keeps it stationary.

**Allocation.**  The forecast annual volatilities
$\hat\sigma_k = \sqrt{\text{ppy}\,\sigma^2_{H+1,k}}$ feed the
inverse-volatility rule

$$
w_k \;=\; \frac{1/\hat\sigma_k}{\sum_j 1/\hat\sigma_j}.
$$

**Risk-adjusted yield.**  The scaled weights are held over the simulated
horizon and the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.
""",
        defaults={**PF, "lookback": 60, "garch_alpha": 0.10, "garch_beta": 0.85},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "lookback": "Length of the synthetic history the recursion runs on, in months.",
                    "garch_alpha": "ARCH coefficient: reaction to last month's squared return.",
                    "garch_beta": "GARCH coefficient: persistence of last month's variance."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("garch_beta", [0.80, 0.85, 0.90, 0.95]),
        code=PORT_CORE + HISTORY + PORT_SIM2 + r'''
def _garch_vols(p, rng):
    """One-step GARCH(1,1) variance forecasts per asset, annualised."""
    R_hist = _history_returns(p, rng, int(p.lookback))
    alpha = float(p.garch_alpha)
    beta = float(p.garch_beta)
    var0 = (R_hist ** 2).mean(axis=0)
    omega = (1.0 - alpha - beta) * var0
    sig2 = var0.copy()
    for t in range(1, R_hist.shape[0]):
        sig2 = omega + alpha * R_hist[t - 1] ** 2 + beta * sig2
    return np.sqrt(sig2 * float(p.ppy))


def simulate(p, rng):
    """Inverse GARCH-forecast-volatility weights held over the horizon."""
    vols = _garch_vols(p, rng)
    w = 1.0 / np.maximum(vols, 1e-12)
    w = w / w.sum()
    return _outcome_paths(p, rng, w, {"avg_forecast_vol": float(vols.mean())})
''',
    ),
    # ------------------------------------------------------------------ 90
    dict(
        index=90,
        family="portfolio",
        slug="transaction-cost-aware",
        title="Transaction-Cost-Aware Portfolio",
        summary="""Prices the trade into the objective: the mean-variance programme
is penalised by a linear transaction-cost term on the distance from the
inverse-volatility reference book, and the one-off cost of implementing the
solution is charged to the first simulated period.  The rule formalises the
trade-off between alpha and turnover that every real mandate faces.
Benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Reference book.**  The reference is the inverse-volatility allocation
$\mathbf{w}^{\mathrm{ref}}_k \propto 1/\sigma_k$ — the cheapest
well-diversified book to hold, so turnover is measured against it.

**Programme.**  With proportional cost $c$ per unit traded,

$$
\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\boldsymbol{\mu}_h
 - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
 - c\,\big\|\mathbf{w} - \mathbf{w}^{\mathrm{ref}}\big\|_1
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP; the $\ell_1$ term's subgradient
$c\,\mathrm{sign}(\mathbf{w} - \mathbf{w}^{\mathrm{ref}})$ makes the
solution sparse in its deviations — small expected-return advantages are not
worth trading on.

**Net-of-cost accounting.**  The strategy's first-period return is reduced by
the implementation cost,
$r_1 \;\mapsto\; r_1 - c\,\|\mathbf{w} - \mathbf{w}^{\mathrm{ref}}\|_1$,
so the reported yield, volatility and Sharpe ratio are *net* figures while
the equal-weight benchmark stays gross — the honest comparison.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40, "transaction_cost": 0.002},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion (higher = more diversified).",
                    "max_weight": "Long-only position cap per asset class.",
                    "transaction_cost": "Proportional cost per unit of turnover against the reference book."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("transaction_cost", [0.0, 0.001, 0.002, 0.005]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def _reference_weights(p):
    """Inverse-volatility reference book the turnover is measured against."""
    vols = _asset_inputs(p)[1]
    w = 1.0 / np.maximum(vols, 1e-12)
    return w / w.sum()


def optimal_weights(p):
    """Turnover-penalised mean-variance weights."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    gamma = float(p.risk_aversion)
    cost = float(p.transaction_cost)
    w_ref = _reference_weights(p)
    mu_h, S_h = mu * h, S * h

    def f(w):
        return (-float(w @ mu_h) + 0.5 * gamma * float(w @ S_h @ w)
                + cost * float(np.abs(w - w_ref).sum()))

    def g(w):
        return -mu_h + gamma * (S_h @ w) + cost * np.sign(w - w_ref)

    return _slsqp_weights(f, g, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Net-of-cost book: implementation cost charged to the first period."""
    w = optimal_weights(p)
    out = _outcome_paths(p, rng, w)
    turnover = float(np.abs(w - _reference_weights(p)).sum())
    cost = float(p.transaction_cost) * turnover
    r = out.r.copy()
    r[0] -= cost
    return Outcome(r=r, rb=out.rb, w=w,
                   extra={**out.extra, "turnover": turnover, "cost_drag": cost})
''',
    ),
]
