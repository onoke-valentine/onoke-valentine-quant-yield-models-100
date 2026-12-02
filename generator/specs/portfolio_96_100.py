"""Portfolio Optimization — models 96 to 100.

Expected-shortfall contribution parity, volatility-adaptive risk aversion,
Roy's safety-first rule, minimum tail-dependence allocation and the
collection's capstone: an ensemble that weights five classical optimisers by
their estimated Sharpe ratios.  All estimation happens on scenario samples of
the shared one-factor universe.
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


def _books() -> str:
    """The five member books of the ensemble (also reused by model 97)."""
    return r'''
def _mv_book(p, gamma):
    """Long-only mean-variance weights at risk aversion ``gamma``."""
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


def _erc_book(p):
    """Equal-risk-contribution weights via the log-barrier formulation."""
    S = _covariance(p)
    K = S.shape[0]

    def f(w):
        return 0.5 * float(w @ S @ w) - np.log(np.maximum(w, 1e-12)).sum() / K

    def g(w):
        return S @ w - 1.0 / (K * np.maximum(w, 1e-12))

    return _slsqp_weights(f, g, K, 1e-6, 10.0)


def _inverse_vol_book(p):
    """Weights proportional to inverse volatility."""
    vols = _asset_inputs(p)[1]
    w = 1.0 / np.maximum(vols, 1e-12)
    return w / w.sum()


def _max_div_book(p):
    """Long-only weights maximising the diversification ratio."""
    vols = _asset_inputs(p)[1]
    S = _covariance(p)
    K = vols.size

    def neg_dr(w):
        var = max(float(w @ S @ w), 1e-18)
        return -float(w @ vols) / np.sqrt(var)

    return _slsqp_weights(neg_dr, None, K, 0.0, float(p.max_weight))
'''


SPECS = [
    # ------------------------------------------------------------------ 96
    dict(
        index=96,
        family="portfolio",
        slug="expected-shortfall-contribution-parity",
        title="Expected-Shortfall Contribution Parity",
        summary="""Equalises contributions to the 95% expected shortfall instead of
to variance: each asset's share of the average tail loss is driven to 1/K by
minimising the squared dispersion of the scenario ES contributions.  Where
risk parity budgets *variance*, ES parity budgets *tail loss* — the quantity
regulators and risk committees actually constrain.  Benchmarked against the
equal-weighted naive book on the same scenarios.""",
        math=r"""
**Tail contributions.**  On a scenario sample, with portfolio losses
$\ell_s = -\mathbf{w}^{\top}\mathbf{R}_s$ and the $\beta$-VaR threshold
$v = q_{\beta}(\ell)$, the expected shortfall is the tail mean
$\mathrm{ES} = \mathbb{E}[\ell \mid \ell \ge v]$, and asset $k$'s
contribution is its share of the tail scenario losses:

$$
\mathrm{EC}_k(\mathbf{w}) \;=\;
w_k\,\mathbb{E}\big[R_k \mid \ell \ge v\big]
\quad\text{(a negative number: losses),}\qquad
\sum_k \mathrm{EC}_k = -\,\mathrm{ES}.
$$

**Programme.**  Weights minimise the squared dispersion of the
contributions around their equal share:

$$
\min_{\mathbf{w}}\;
\sum_{k=1}^{K}\Big(\mathrm{EC}_k(\mathbf{w})
   - \tfrac{1}{K}\textstyle\sum_j \mathrm{EC}_j(\mathbf{w})\Big)^2
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP from the inverse-volatility start.  At the optimum every
asset contributes the same amount to the *average tail loss*, so a single
name cannot dominate the crash scenarios — a stronger statement than equal
variance contributions when the left tail is what matters.
""",
        defaults={**PF, "estimation_scenarios": 2000, "es_beta": 0.95, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the tail contributions are estimated on.",
                    "es_beta": "Tail level of the expected-shortfall decomposition."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("es_beta", [0.90, 0.95, 0.975, 0.99]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _es_contributions(R, w, beta):
    """Expected shortfall and per-asset tail contributions of weights ``w``."""
    port = R @ w
    v = float(np.quantile(port, 1.0 - beta))
    mask = port <= v
    if not mask.any():
        mask = port <= port.min()
    tail = R[mask]
    contrib = w * tail.mean(axis=0)
    return float(-port[mask].mean()), contrib


def optimal_weights(p, rng):
    """Weights equalising the scenario expected-shortfall contributions."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    beta = float(p.es_beta)
    K = R.shape[1]

    def f(w):
        _, contrib = _es_contributions(R, w, beta)
        return float(((contrib - contrib.mean()) ** 2).sum())

    x0 = 1.0 / np.maximum(_asset_inputs(p)[1], 1e-12)
    x0 = x0 / x0.sum()
    return _slsqp_weights(f, None, K, 0.0, float(p.max_weight), x0=x0)


def simulate(p, rng):
    """ES-parity weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 97
    dict(
        index=97,
        family="portfolio",
        slug="dynamic-risk-aversion",
        title="Dynamic Risk-Aversion Allocation",
        summary="""Lets the risk aversion itself move with the market: the
trailing volatility of the equal-weight book scales the mean-variance penalty
exponentially, so the book de-risks automatically when turbulence rises and
re-riskens when it fades — a volatility-responsive version of the
mean-variance rule executed path-wise on the simulated scenarios.
Benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Adaptive risk aversion.**  With the trailing volatility
$\hat\sigma_t$ of the equal-weight book (window $n$) and a normalising level
$\bar\sigma$ (the first-year realised volatility of the same book), the
period risk aversion is

$$
\gamma_t \;=\; \gamma_0
\left(\frac{\hat\sigma_t}{\bar\sigma}\right)^{\!\kappa},
$$

quantised to the dyadic grid
$\gamma_0 \cdot \{1/4, 1/2, 1, 2, 4\}$ so that only five mean-variance
solves are needed per run.  The sensitivity exponent $\kappa$ controls how
violently the book de-risks: $\kappa = 0$ recovers the static
mean-variance allocation.

**Allocation.**  Each period the book holds the mean-variance weights of the
prevailing quantised risk aversion,

$$
\mathbf{w}_t \;=\;
\arg\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\boldsymbol{\mu}_h
 - \frac{\gamma_t}{2}\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\; 0 \le w_k \le w_{\max},
\qquad
r_t \;=\; \mathbf{w}_t^{\top}\mathbf{R}_t,
$$

so the realised strategy is a volatility-timed sequence of static
mean-variance books rather than one fixed book.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "vol_window": 6, "gamma_sensitivity": 2.0},
        params_doc={**PF_DOC,
                    "risk_aversion": "Base risk aversion gamma_0 at the normalising volatility level.",
                    "max_weight": "Long-only position cap per asset class.",
                    "vol_window": "Length of the trailing volatility window, in periods.",
                    "gamma_sensitivity": "Exponent kappa of the volatility scaling of risk aversion."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("gamma_sensitivity", [0.0, 1.0, 2.0, 3.0]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + _books() + r'''
def simulate(p, rng):
    """Path-wise allocation with volatility-scaled risk aversion."""
    P = _asset_paths(p, rng, int(p.n_paths))
    S, T, K = P.shape
    gamma0 = float(p.risk_aversion)
    kappa = float(p.gamma_sensitivity)
    window = max(1, int(p.vol_window))
    rb_all = P.mean(axis=2)
    vol_bar = float(np.sqrt(float(p.ppy) * np.mean(rb_all[:, :12] ** 2)))

    grid = gamma0 * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    books = np.array([_mv_book(p, g) for g in grid])

    W = np.empty((S, T, K))
    r = np.zeros((T, S))
    for t in range(T):
        lo = max(0, t - window)
        hist = rb_all[:, lo:t] if t > 0 else np.zeros((S, 1))
        vol = np.sqrt(float(p.ppy) * np.mean(hist ** 2, axis=1))
        gamma_t = gamma0 * (vol / max(vol_bar, 1e-12)) ** kappa
        idx = np.argmin(np.abs(gamma_t[:, None] - grid[None, :]), axis=1)
        W[:, t, :] = books[idx]
        r[t] = np.einsum("sk,sk->s", P[:, t, :], W[:, t, :])

    return Outcome(
        r=r, rb=rb_all.T.copy(), w=books[2].copy(),
        extra={"base_gamma": float(gamma0)},
    )
''',
    ),
    # ------------------------------------------------------------------ 98
    dict(
        index=98,
        family="portfolio",
        slug="roy-safety-first",
        title="Roy Safety-First Portfolio",
        summary="""Implements Roy's (1952) safety-first criterion — the rule
Markowitz himself called the more defensible twin of his own: maximise the
standardised distance between expected return and a disaster floor,
$(\boldsymbol{\mu}^{\top}\mathbf{w} - R_{\min})/
\sqrt{\mathbf{w}^{\top}\Sigma\mathbf{w}}$.  Under normality this minimises
the probability of falling below the floor.  Benchmarked against the
equal-weighted naive book on the same scenarios.""",
        math=r"""
**Criterion.**  With a per-period disaster floor $R_{\min}$, Roy's
safety-first ratio is the standardised excess return

$$
\mathrm{SFR}(\mathbf{w}) \;=\;
\frac{\boldsymbol{\mu}_h^{\top}\mathbf{w} - R_{\min,h}}
     {\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}}},
\qquad R_{\min,h} = h\,R_{\min},
$$

and for Gaussian returns
$\Pr(\mathbf{w}^{\top}\mathbf{R} < R_{\min,h})
 = \Phi\big({-}\,\mathrm{SFR}(\mathbf{w})\big)$,
so maximising SFR *is* minimising the disaster probability.

**Programme.**

$$
\max_{\mathbf{w}}\;
\frac{\boldsymbol{\mu}_h^{\top}\mathbf{w} - R_{\min,h}}
     {\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}}}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  With $R_{\min} = 0$ the rule coincides with the
maximum-Sharpe tangency portfolio; a positive disaster floor tilts the
solution towards assets with reliably positive floors, trading Sharpe for
safety — the sensitivity sweep over $R_{\min}$ exhibits the tilt.
""",
        defaults={**PF, "max_weight": 0.40, "minimum_return": 0.05},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "minimum_return": "Annual disaster floor the safety-first ratio refers to."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("minimum_return", [0.0, 0.03, 0.05, 0.08]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Weights maximising Roy's safety-first ratio at the disaster floor."""
    mu = _asset_inputs(p)[0]
    S = _covariance(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    mu_h, S_h = mu * h, S * h
    r_min = float(p.minimum_return) * h

    def neg_sfr(w):
        var = max(float(w @ S_h @ w), 1e-18)
        return -(float(w @ mu_h) - r_min) / np.sqrt(var)

    return _slsqp_weights(neg_sfr, None, K, 0.0, float(p.max_weight))


def simulate(p, rng):
    """Safety-first weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    return _outcome_paths(p, rng, w)
''',
    ),
    # ------------------------------------------------------------------ 99
    dict(
        index=99,
        family="portfolio",
        slug="minimum-tail-dependence",
        title="Minimum Tail-Dependence Portfolio",
        summary="""Minimises exposure to assets that crash *together*: the
scenario sample yields a matrix of joint tail-event probabilities — how often
each pair of assets lands in its own bottom decile in the same month — and
weights minimise the quadratic form w'Tw of that tail-dependence matrix under
the usual budget and cap constraints.  The rule diversifies crash risk
directly, not variance.  Benchmarked against the equal-weighted naive book
on the same scenarios.""",
        math=r"""
**Tail-dependence matrix.**  On the scenario sample, mark each asset's tail
events $T_{s,k} = \mathbf{1}\{R_{s,k} \le q_{\alpha}(R_k)\}$ (its own
$\alpha$-quantile) and define the joint tail probability

$$
\mathcal{T}_{jk} \;=\;
\Pr\big(T_{j} \cap T_{k}\big)
\;=\; \frac{1}{S}\sum_{s=1}^{S} T_{s,j}\,T_{s,k},
$$

symmetric with diagonal
$\mathcal{T}_{kk} = \alpha$.  Large off-diagonal entries flag pairs whose
crashes arrive together — the co-movement that kills diversified books in
exactly the states where diversification is needed.

**Programme.**

$$
\min_{\mathbf{w}}\; \mathbf{w}^{\top}\mathcal{T}\mathbf{w}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP (gradient $2\mathcal{T}\mathbf{w}$).  The objective is the
variance of the portfolio's *tail-event exposure* — a quadratic form in
crash co-occurrence rather than in return covariance — so the solution
systematically avoids clusters of assets that share disaster scenarios.
""",
        defaults={**PF, "estimation_scenarios": 3000, "tail_quantile": 0.10, "max_weight": 0.40},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the tail matrix is estimated on.",
                    "tail_quantile": "Alpha of each asset's own tail-event definition."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("tail_quantile", [0.05, 0.10, 0.20, 0.30]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + r'''
def _tail_matrix(p, rng):
    """Joint tail-event probability matrix of the asset classes."""
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    alpha = float(p.tail_quantile)
    quantiles = np.quantile(R, alpha, axis=0)
    tail = R <= quantiles[None, :]
    T = np.einsum("si,sj->ij", tail, tail) / tail.shape[0]
    T = 0.5 * (T + T.T)
    return T + 1e-8 * np.eye(T.shape[0])


def optimal_weights(p, rng):
    """Weights minimising the tail co-occurrence quadratic form."""
    T = _tail_matrix(p, rng)
    K = T.shape[0]
    return _slsqp_weights(
        lambda w: float(w @ T @ w), lambda w: 2.0 * (T @ w), K, 0.0, float(p.max_weight)
    )


def simulate(p, rng):
    """Minimum tail-dependence weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    T = _tail_matrix(p, rng)
    return _outcome_paths(p, rng, w, {"tail_exposure": float(w @ T @ w)})
''',
    ),
    # ------------------------------------------------------------------ 100
    dict(
        index=100,
        family="portfolio",
        slug="ensemble-of-optimisers",
        title="Ensemble of Optimisers",
        summary="""The collection's capstone: five classical allocation rules —
mean-variance, minimum variance, risk parity, inverse volatility and maximum
diversification — are each solved, scored by their Sharpe ratio on a scenario
sample, and blended with softmax weights at a chosen temperature.  Ensembling
decorrelated allocation rules is the portfolio analogue of model averaging:
no single rule dominates every universe, and the blend inherits their
collective stability.  Benchmarked against the equal-weighted naive book on
the same scenarios.""",
        math=r"""
**Members.**  Solve the five member books on the shared moments:
$\mathbf{w}^{\mathrm{MV}}$ (mean-variance at $\gamma$),
$\mathbf{w}^{\mathrm{GMV}}$ (minimum variance),
$\mathbf{w}^{\mathrm{ERC}}$ (risk parity),
$\mathbf{w}^{\mathrm{IV}}$ (inverse volatility) and
$\mathbf{w}^{\mathrm{MD}}$ (maximum diversification).

**Scoring.**  On the scenario sample $R$ each member's estimated Sharpe
ratio is

$$
\widehat{\mathrm{Sh}}_m \;=\;
\frac{\frac{1}{S}\sum_s \mathbf{w}_m^{\top}\mathbf{R}_s}
     {\mathrm{sd}_s\big(\mathbf{w}_m^{\top}\mathbf{R}_s\big)},
$$

and the blend coefficients are the softmax at temperature $\tau$:

$$
b_m \;=\;
\frac{e^{\widehat{\mathrm{Sh}}_m/\tau}}
     {\sum_{m'} e^{\widehat{\mathrm{Sh}}_{m'}/\tau}},
\qquad
\mathbf{w}^{\mathrm{ens}} \;=\; \sum_m b_m\,\mathbf{w}_m.
$$

**Temperature.**  $\tau \to 0$ selects the single best-scoring rule (with
all its estimation risk); $\tau \to \infty$ averages the members equally.
Intermediate temperatures trade the two — the sensitivity sweep over $\tau$
shows the blend sharpening.  Because every member is long-only and sums to
one, so is the ensemble; its realised Sharpe ratio is compared with the
equal-weight benchmark on identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "estimation_scenarios": 3000, "temperature": 0.25},
        params_doc={**PF_DOC,
                    "risk_aversion": "Risk aversion of the mean-variance ensemble member.",
                    "max_weight": "Long-only position cap per asset class.",
                    "estimation_scenarios": "Size of the scenario sample the members are scored on.",
                    "temperature": "Softmax temperature of the Sharpe scoring."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("temperature", [0.10, 0.25, 0.50, 1.00]),
        code=PORT_CORE + QP_SLSQP + SCENARIOS + PORT_SIM2 + _books() + r'''
def optimal_weights(p, rng):
    """Softmax-Sharpe blend of the five member allocation rules."""
    members = np.array([
        _mv_book(p, float(p.risk_aversion)),
        _gmv_book(p),
        _erc_book(p),
        _inverse_vol_book(p),
        _max_div_book(p),
    ])
    R = _scenario_returns(p, rng, int(p.estimation_scenarios))
    scores = []
    for w in members:
        port = R @ w
        scores.append(float(port.mean() / max(port.std(), 1e-12)))
    scores = np.array(scores)
    tau = max(float(p.temperature), 1e-9)
    b = np.exp((scores - scores.max()) / tau)
    b = b / b.sum()
    return members.T @ b


def simulate(p, rng):
    """Ensemble weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w, {"effective_n": float(1.0 / max(np.sum(w ** 2), 1e-12))})
''',
    ),
]
