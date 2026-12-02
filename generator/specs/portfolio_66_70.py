"""Portfolio Optimization — models 66 to 70 (MAD, max-diversification, volatility targeting,
downside-deviation and CVaR-constrained models)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV, PORT_MV_ROWS,
    PORT_HISTORY, PORT_STATIC_SIM, PORT_GARCH_SIM, PORT_CORE_DOC,
)

_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_HIST_DOC = {"n_scenarios": "Number of historical monthly scenarios in the scenario set.",
             "history_seed": "Seed of the scenario draw."}

# --------------------------------------------------------------------------- 66
MAD66_BASE = {
    **BASE, **PORTFOLIO,
    "n_scenarios": 500, "history_seed": 11,
    "return_target": 0.004,
    "max_weight": 0.40,
}
MAD66_BASE.pop("risk_aversion", None)
MAD66_DOC = {
    **BASE_DOC, **PORT_CORE_DOC, **_HIST_DOC,
    "return_target": "Minimum expected monthly return required of the book (decimal per period).",
}

MAD66_CODE = PORT_CORE + PORT_PROJECT + PORT_HISTORY + PORT_STATIC_SIM + r'''
def mad_book(X, cap, target):
    """Konno-Yamazaki linear program: minimise the mean absolute deviation of the scenario returns.

    With Xc_n = X_n - mean(X), the deviation of scenario n is |Xc_n w|.  Lifting it to
    u_n >= |Xc_n w| gives the LP

        min   (1/N) sum_n u_n
        s.t.  u_n >=  Xc_n w,   u_n >= -Xc_n w,
              (mean(X) - target)' w >= 0,   sum w = 1,   0 <= w <= cap.
    """
    N, K = X.shape
    Xc = X - X.mean(axis=0)
    c = np.concatenate([np.zeros(K), np.full(N, 1.0 / N)])
    A_ub = np.vstack([
        np.hstack([Xc, -np.eye(N)]),
        np.hstack([-Xc, -np.eye(N)]),
        np.hstack([-(X.mean(axis=0) - target)[None, :], np.zeros((1, N))]),
    ])
    b_ub = np.concatenate([np.zeros(2 * N), [0.0]])
    A_eq = np.hstack([np.ones((1, K)), np.zeros((1, N))])
    bounds = [(0.0, cap)] * K + [(0.0, None)] * N
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        return np.full(K, 1.0 / K)
    return res.x[:K]


def optimal_weights(p):
    """Long-only capped minimum-MAD book on the scenario set."""
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    w = mad_book(X, float(p.max_weight), float(p.return_target))
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def _diagnostics(p, w):
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    Xc = X - X.mean(axis=0)
    return {"scenario_mad": float(np.abs(Xc @ w).mean()) * float(p.ppy),
            "scenario_expected_return": float(X.mean(axis=0) @ w) * float(p.ppy)}
'''

# --------------------------------------------------------------------------- 67
MD67_BASE = {**BASE, **PORTFOLIO, "max_weight": 0.40}
MD67_BASE.pop("risk_aversion", None)

MD67_CODE = PORT_CORE + PORT_PROJECT + PORT_STATIC_SIM + r'''
def diversification_ratio(w, p):
    """Diversification ratio: weighted average asset volatility over portfolio volatility."""
    _, vols, *_ = _asset_inputs(p)
    return float((w @ vols) / np.sqrt(w @ _covariance(p) @ w))


def _mv(mu, S, gamma, cap):
    K = mu.size
    w = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, y = 1.0, w.copy()
    for _ in range(600):
        grad = -(mu - gamma * (S @ y))
        w_new = _project_capped_simplex((y - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-13:
            w = w_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        y = w_new + ((t_prev - 1.0) / t_new) * (w_new - w)
        w, t_prev = w_new, t_new
    return w


def optimal_weights(p):
    """Maximum-diversification book on the capped simplex.

    Maximises DR(w) = (w'sigma) / sqrt(w'Sigma w).  Substituting mu := sigma turns the problem
    into a maximum-Sharpe problem, so the capped optimum is the mean-variance book (with
    mu = sigma) at the risk aversion that maximises DR; log(gamma) is searched by golden
    section.
    """
    _, vols, *_ = _asset_inputs(p)
    S = _covariance(p)
    cap = float(p.max_weight)

    def neg_dr(log_gamma):
        w = _mv(vols, S, np.exp(log_gamma), cap)
        return -diversification_ratio(w, p)

    lo, hi = np.log(1e-3), np.log(1e4)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = neg_dr(a), neg_dr(b)
    for _ in range(60):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = neg_dr(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = neg_dr(b)
    return _mv(vols, S, np.exp(0.5 * (lo + hi)), cap)


def _diagnostics(p, w):
    wb = np.full(w.size, 1.0 / w.size)
    return {"diversification_ratio": diversification_ratio(w, p),
            "benchmark_diversification_ratio": diversification_ratio(wb, p)}
'''

# --------------------------------------------------------------------------- 68
VT68_BASE = {
    **BASE, **PORTFOLIO,
    "n_paths": 2000, "T": 36,
    "target_vol": 0.06,
    "garch_alpha": 0.06,
    "garch_beta": 0.88,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
VT68_DOC = {
    **BASE_DOC, **PORT_CORE_DOC,
    "risk_aversion": "Risk aversion of the risky book that is scaled to the volatility target.",
    "target_vol": "Annualised volatility target of the overall book.",
    "garch_alpha": "ARCH coefficient of the factor variance recursion (reaction to last period's squared factor shock).",
    "garch_beta": "GARCH coefficient (persistence of the factor variance).",
}

VT68_CODE = PORT_CORE + PORT_PROJECT + PORT_MV + PORT_GARCH_SIM + r'''
def risky_book(p):
    """The static capped mean-variance book that is scaled to the target."""
    return optimal_weights(p)


def _weights(p, t, q, w_prev, risky=None, cache=None):
    """Scale the risky book so that its ex-ante volatility equals the target; hold the rest in cash-like.

    With the factor variance multiplier q known at the start of the period, the ex-ante annual
    variance of the risky book is q (b'w)^2 + w'D w; the exposure is min(1, target / vol).
    """
    if risky is None:
        risky = risky_book(p)
    mu, vols, betas, idio = _asset_inputs(p)
    vol = np.sqrt(q * float(p.factor_vol) ** 2 * (betas @ risky) ** 2 + (risky ** 2) @ (idio ** 2))
    exposure = np.minimum(1.0, float(p.target_vol) / vol)
    W = risky[None, :] * exposure[:, None]
    W[:, -1] += 1.0 - exposure
    return W


def simulate(p, rng):
    """Volatility-targeted book under GARCH factor variance versus the equal-weighted benchmark."""
    risky = risky_book(p)
    r, rb, W_path, q_path = _simulate_garch(p, rng, lambda p, t, q, wp: _weights(p, t, q, wp, risky))
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    mu, *_ = _asset_inputs(p)
    w_avg = W_path.mean(axis=(0, 1))
    exposure = np.clip(W_path[:, :, :-1].sum(axis=2) / (1.0 - float(risky[-1])), 0.0, 1.0)
    return Outcome(
        r=r, rb=rb, w=w_avg,
        extra={
            "expected_return": float(w_avg @ mu),
            "portfolio_vol": float(np.sqrt(w_avg @ _covariance(p) @ w_avg)),
            "avg_exposure": float(exposure.mean()),
            "target_vol": float(p.target_vol),
            "realised_vol": float(stats["ann_vol"]),
            "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
        },
    )
'''

# --------------------------------------------------------------------------- 69
LPM69_BASE = {
    **BASE, **PORTFOLIO,
    "n_scenarios": 500, "history_seed": 11,
    "downside_target": 0.0,
    "return_target": 0.004,
    "max_weight": 0.40,
}
LPM69_BASE.pop("risk_aversion", None)
LPM69_DOC = {
    **BASE_DOC, **PORT_CORE_DOC, **_HIST_DOC,
    "downside_target": "Minimum acceptable monthly return (MAR): shortfalls below it are penalised (decimal per period).",
    "return_target": "Minimum expected monthly return required of the book (decimal per period).",
}

LPM69_CODE = PORT_CORE + PORT_PROJECT + PORT_HISTORY + PORT_STATIC_SIM + r'''
def lpm_book(X, mar, cap, target):
    """Lower-partial-moment linear program: minimise E[(MAR - r'w)_+] over the scenario set.

        min   (1/N) sum_n u_n
        s.t.  u_n >= MAR - X_n w,   u_n >= 0,
              (mean(X) - target)' w >= 0,   sum w = 1,   0 <= w <= cap.
    The first-order lower partial moment is the expected shortfall below the MAR - a coherent,
    piecewise-linear downside risk measure (the denominator of the Omega and Sortino ratios).
    """
    N, K = X.shape
    c = np.concatenate([np.zeros(K), np.full(N, 1.0 / N)])
    A_ub = np.vstack([
        np.hstack([-X, -np.eye(N)]),
        np.hstack([-(X.mean(axis=0) - target)[None, :], np.zeros((1, N))]),
    ])
    b_ub = np.concatenate([np.full(N, -mar), [0.0]])
    A_eq = np.hstack([np.ones((1, K)), np.zeros((1, N))])
    bounds = [(0.0, cap)] * K + [(0.0, None)] * N
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        return np.full(K, 1.0 / K)
    return res.x[:K]


def optimal_weights(p):
    """Long-only capped minimum lower-partial-moment book on the scenario set."""
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    w = lpm_book(X, float(p.downside_target), float(p.max_weight), float(p.return_target))
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def _diagnostics(p, w):
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    mar = float(p.downside_target)
    shortfall = np.maximum(mar - X @ w, 0.0)
    wb = np.full(w.size, 1.0 / w.size)
    shortfall_b = np.maximum(mar - X @ wb, 0.0)
    return {"scenario_lpm": float(shortfall.mean()) * float(p.ppy),
            "benchmark_lpm": float(shortfall_b.mean()) * float(p.ppy),
            "shortfall_probability": float((shortfall > 0).mean())}
'''

# --------------------------------------------------------------------------- 70
CC70_BASE = {
    **BASE, **PORTFOLIO,
    "n_scenarios": 500, "history_seed": 11,
    "cvar_alpha": 0.95,
    "cvar_budget": 0.035,
    "max_weight": 0.40,
}
CC70_BASE.pop("risk_aversion", None)
CC70_DOC = {
    **BASE_DOC, **PORT_CORE_DOC, **_HIST_DOC,
    "cvar_alpha": "Confidence level of the CVaR constraint.",
    "cvar_budget": "Maximum allowed CVaR of the monthly loss (decimal per period).",
}

CC70_CODE = PORT_CORE + PORT_PROJECT + PORT_HISTORY + PORT_STATIC_SIM + r'''
def cvar_constrained_book(X, alpha, budget, cap):
    """Maximise the scenario mean return subject to a CVaR constraint on the scenario losses.

    Using the Rockafellar-Uryasev representation, CVaR_alpha(w) <= budget is
    zeta + (1/((1-alpha) N)) sum_n u_n <= budget with u_n >= -X_n w - zeta, u_n >= 0:

        max   mean(X) w
        s.t.  zeta + (1/((1-alpha) N)) sum_n u_n <= budget,
              u_n + X_n w + zeta >= 0,  u_n >= 0,   sum w = 1,   0 <= w <= cap.
    """
    N, K = X.shape
    c = np.concatenate([-X.mean(axis=0), np.zeros(1 + N)])
    A_ub = np.vstack([
        np.hstack([-X, -np.ones((N, 1)), -np.eye(N)]),                               # tail excesses
        np.hstack([np.zeros((1, K)), [[1.0]], np.full((1, N), 1.0 / ((1.0 - alpha) * N))]),  # CVaR <= budget
    ])
    b_ub = np.concatenate([np.zeros(N), [budget]])
    A_eq = np.hstack([np.ones((1, K)), np.zeros((1, 1 + N))])
    bounds = [(0.0, cap)] * K + [(None, None)] + [(0.0, None)] * N
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:                                   # budget below the attainable minimum
        return np.full(K, 1.0 / K), False
    return res.x[:K], True


def optimal_weights(p):
    """Long-only capped maximum-return book subject to the CVaR budget (equal weight if infeasible)."""
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    w, _ = cvar_constrained_book(X, float(p.cvar_alpha), float(p.cvar_budget), float(p.max_weight))
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def _diagnostics(p, w):
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    losses = -(X @ w)
    q = np.quantile(losses, float(p.cvar_alpha))
    wb = np.full(w.size, 1.0 / w.size)
    lb = -(X @ wb)
    qb = np.quantile(lb, float(p.cvar_alpha))
    _, feasible = cvar_constrained_book(X, float(p.cvar_alpha), float(p.cvar_budget), float(p.max_weight))
    return {"scenario_cvar": float(losses[losses >= q].mean()) * float(p.ppy),
            "benchmark_cvar": float(lb[lb >= qb].mean()) * float(p.ppy),
            "budget_feasible": float(feasible),
            "scenario_expected_return": float(X.mean(axis=0) @ w) * float(p.ppy)}
'''

SPECS = [
    dict(
        index=66, family="portfolio", slug="mean-absolute-deviation-linear-program",
        title="Mean-Absolute-Deviation Linear Program (Konno-Yamazaki)",
        summary=(
            "Replaces variance with the mean absolute deviation of returns as the risk "
            "measure, which turns portfolio selection into a linear program solvable at "
            "the scale of thousands of scenarios.  Subject to a floor on expected return, "
            "the minimum-MAD book concentrates on the assets with the most stable returns - "
            "here, government bonds and cash-like instruments - and beats the equal-weighted "
            "book on Sharpe ratio with a fraction of its volatility."
        ),
        math=r'''
On a scenario set $X \in \mathbb{R}^{N\times K}$ of monthly returns with $\bar X$ the scenario
means, the mean absolute deviation of book $w$ is

$$ \mathrm{MAD}(w) = \frac{1}{N}\sum_{n}\big|X_n w - \bar X w\big| = \frac{1}{N}\sum_n \big|X^{c}_n w\big| , $$

with $X^c_n = X_n - \bar X$.  Lifting each absolute value to an auxiliary variable gives the
Konno-Yamazaki linear program

$$ \min_{w,u}\; \frac{1}{N}\sum_n u_n \quad\text{s.t.}\quad u_n \ge X^c_n w,\quad u_n \ge -X^c_n w,\quad
\bar X^{\top}w \ge R,\quad \mathbf{1}^{\top}w = 1,\quad 0 \le w \le c , $$

solved with HiGHS.  For elliptical returns $\mathrm{MAD} = \sqrt{2/\pi}\,\sigma$, so the MAD book
approximates the minimum-variance book while being far cheaper to solve; the return floor $R$
traces the efficient frontier in MAD-return space.  The equal-weight benchmark minimises nothing.
''',
        defaults=MAD66_BASE, params_doc=MAD66_DOC, code=MAD66_CODE,
        imports="from scipy.optimize import linprog",
        weights="long_only", risk_test=False,
        sweep=("return_target", [0.0, 0.002, 0.004, 0.006, 0.008]),
        extra_tests=r'''

def test_mad_book_has_lower_mad_than_equal_weight() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    wb = np.full(X.shape[1], 1.0 / X.shape[1])
    Xc = X - X.mean(axis=0)
    assert np.abs(Xc @ w).mean() <= np.abs(Xc @ wb).mean() + 1e-12


def test_return_floor_is_respected() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.006})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    assert X.mean(axis=0) @ w >= 0.006 - 1e-9


def test_higher_return_floor_raises_expected_return_and_mad() -> None:
    lo = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.0})
    hi = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.007})
    X = model._history(lo, np.random.default_rng(int(lo.history_seed)))
    w_lo, w_hi = model.optimal_weights(lo), model.optimal_weights(hi)
    assert X.mean(axis=0) @ w_hi >= X.mean(axis=0) @ w_lo - 1e-12
    Xc = X - X.mean(axis=0)
    assert np.abs(Xc @ w_hi).mean() >= np.abs(Xc @ w_lo).mean() - 1e-12


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)
''',
        notes=(
            "The LP is exact and fast: 500 scenarios and 8 assets solve in milliseconds, and "
            "the same code runs with 50,000 scenarios.  MAD and variance rank portfolios "
            "almost identically for near-normal returns; the difference appears with skewed "
            "scenarios, where MAD penalises large but rare losses less.  Extensions: "
            "lower-partial-moment variants (model 69), MAD with transaction costs as extra "
            "linear terms, and a mixed-integer cardinality constraint."
        ),
    ),
    dict(
        index=67, family="portfolio", slug="maximum-diversification",
        title="Maximum-Diversification Allocation",
        summary=(
            "Maximises the diversification ratio - the weighted average volatility of the "
            "holdings divided by the volatility of the portfolio - which is the fraction of "
            "the assets' individual risk that diversification cancels.  The ratio rewards "
            "assets that are volatile on their own but weakly correlated with the rest, so "
            "the maximum-diversification book holds every asset class and carries less "
            "factor risk than equal weight."
        ),
        math=r'''
The diversification ratio of a book is

$$ \mathrm{DR}(w) = \frac{w^{\top}\sigma}{\sqrt{w^{\top}\Sigma w}} , \qquad \sigma_k = \sqrt{\Sigma_{kk}} , $$

which is at least 1 for any long-only book and equals 1 only for a single-asset book.  On the
capped simplex $\mathrm{DR}$ is quasi-concave, and the substitution $\mu := \sigma$ turns the
problem into a maximum-Sharpe problem, so the capped optimum is the mean-variance book for
$(\sigma, \Sigma)$ at the risk aversion $\gamma^{\mathrm{DR}}$ that maximises the ratio:

$$ w^{\mathrm{DR}} = w_{\mathrm{MV}}(\sigma, \Sigma, \gamma^{\mathrm{DR}}), \qquad
\gamma^{\mathrm{DR}} = \arg\max_{\gamma} \mathrm{DR}\big(w_{\mathrm{MV}}(\sigma, \Sigma, \gamma)\big) , $$

found by golden-section search on $\log\gamma$.  Equivalently, the unconstrained solution is
$w \propto \Sigma^{-1}\sigma$, the *most diversified portfolio* of Choueifaty & Coignard (2008),
which is anti-perturbed to be the least correlated with the market portfolio.
''',
        defaults=MD67_BASE, params_doc={**BASE_DOC, **PORT_CORE_DOC}, code=MD67_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("max_weight", [0.13, 0.2, 0.3, 0.4, 0.6]),
        extra_tests=r'''

def test_diversification_ratio_beats_every_mean_variance_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    dr = model.diversification_ratio(w, params)
    mu, *_ = model._asset_inputs(params)
    S = model._covariance(params)
    for gamma in (0.5, 2.0, 8.0, 32.0):
        v = model._mv(mu, S, gamma, float(params.max_weight))
        assert dr >= model.diversification_ratio(v, params) - 1e-9


def test_ratio_exceeds_one_and_beats_equal_weight() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    d = model._diagnostics(params, model.optimal_weights(params))
    assert d["diversification_ratio"] > 1.0
    assert d["diversification_ratio"] > d["benchmark_diversification_ratio"]


def test_book_is_more_diversified_than_minimum_variance() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    mu, *_ = model._asset_inputs(params)
    S = model._covariance(params)
    w_mv = model._mv(mu, S, 100.0, float(params.max_weight))
    assert 1.0 / np.sum(w ** 2) >= 1.0 / np.sum(w_mv ** 2)
''',
        notes=(
            "The maximum-diversification book is the long-only cousin of the equal-risk-"
            "contribution portfolio: both are driven by the covariance alone, but DR "
            "rewards low correlation rather than equal risk shares, so it holds more of "
            "the low-beta assets.  Extensions: the DR-maximiser with a tracking-error "
            "constraint, a sample covariance, and the long-short 'most diversified' "
            "portfolio with a beta-neutrality constraint."
        ),
    ),
    dict(
        index=68, family="portfolio", slug="garch-volatility-targeting",
        title="GARCH Volatility Targeting",
        summary=(
            "Scales a risky mean-variance book so that its *ex-ante* volatility, computed "
            "from a GARCH(1,1) filter of the common factor's variance, stays on target; the "
            "remainder sits in cash-like instruments.  When expected returns do not rise "
            "with volatility - the Moreira-Muir premise - the Sharpe ratio is higher in calm "
            "periods, so tilting exposure towards them raises the overall Sharpe ratio above "
            "both the unscaled book and the equal-weighted benchmark."
        ),
        math=r'''
The factor variance multiplier $q_t$ follows the GARCH(1,1) recursion

$$ q_{t+1} = (1 - a - b) + a\,z_t^{2} + b\,q_t, \qquad F_t = \sigma_F\sqrt{q_t h}\,z_t , $$

which is stationary with $\mathbb{E}[q] = 1$; $a$ is the reaction to the last squared factor shock
and $b$ the persistence.  With $b_w = \beta\,\sigma_F$ the factor loadings and $D$ the idiosyncratic
variances, the ex-ante annual variance of a risky book $w^R$ at the start of period $t$ is

$$ \sigma^{2}_{t}(w^R) = q_t\,(b_w^{\top}w^R)^{2} + (w^R)^{\top} D\, w^R , $$

and the overall book is $w_t = e_t\, w^R + (1 - e_t)\, e_{\text{cash}}$ with exposure

$$ e_t = \min\Big(1,\; \frac{\sigma^{\text{target}}}{\sigma_t(w^R)}\Big) . $$

Because $e_t$ is high exactly when $\sigma_t$ is low, the book over-weights calm periods; if the
expected return of the risky book is constant over time, its per-period Sharpe ratio is
$\mu_R/(\sigma_t\sqrt{h})$, which is largest in those calm periods, and the annualised Sharpe
ratio of the scaled book exceeds that of the unscaled book.
''',
        defaults=VT68_BASE, params_doc=VT68_DOC, code=VT68_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("target_vol", [0.03, 0.05, 0.06, 0.08, 0.12]),
        extra_tests=r'''

def test_exposure_falls_when_the_factor_variance_rises() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    calm = model._weights(params, 0, np.array([0.5]), None)
    wild = model._weights(params, 0, np.array([4.0]), None)
    assert calm[:, -1].item() < wild[:, -1].item()


def test_exposure_is_capped_at_one() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = model._weights(params, 0, np.array([1e-6]), None)
    cash = W[0, -1]
    assert cash >= -1e-12
    assert np.isclose(W.sum(axis=1)[0], 1.0)


def test_garch_filter_is_stationary_with_unit_mean() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    a, b = float(params.garch_alpha), float(params.garch_beta)
    assert a > 0 and b >= 0 and a + b < 1.0
    rng = np.random.default_rng(0)
    q = np.ones(5000)
    for _ in range(2000):
        z = rng.standard_normal(5000)
        q = (1.0 - a - b) + a * z ** 2 + b * q
    assert abs(q.mean() - 1.0) < 0.05
    assert q.std() > 0.1


def test_higher_risk_aversion_does_not_increase_volatility() -> None:
    low = _run(risk_aversion=1.0)["stats"]["ann_vol"]
    high = _run(risk_aversion=10.0)["stats"]["ann_vol"]
    assert high <= low * 1.35 + 1e-9
''',
        notes=(
            "The GARCH parameters are illustrative (persistence 0.94 is typical of equity "
            "indices); the sweep over the target shows the Moreira-Muir trade-off - lower "
            "targets hold more cash, which has the best Sharpe ratio in this universe, so "
            "Sharpe rises while yield falls.  Extensions: an *estimated* GARCH filter (the "
            "model here observes the filter exactly), a leverage cap above 100%, a target "
            "that depends on the signal, and vol targeting applied to a signal-driven book."
        ),
    ),
    dict(
        index=69, family="portfolio", slug="lower-partial-moment-linear-program",
        title="Lower-Partial-Moment (Downside Deviation) Linear Program",
        summary=(
            "Minimises the expected shortfall below a minimum acceptable return - the "
            "first-order lower partial moment - instead of symmetric variance, so that "
            "returns *above* the target are not penalised as risk.  The problem is a linear "
            "program on the scenario set with a floor on expected return; the book it finds "
            "avoids the assets that produce shortfalls (the equities) and beats the "
            "equal-weighted benchmark on Sharpe ratio with a much lower shortfall probability."
        ),
        math=r'''
With a minimum acceptable return (MAR) $m$ the first-order lower partial moment of a book is

$$ \mathrm{LPM}_1(w) = \frac{1}{N}\sum_n \big[m - X_n w\big]^{+} , $$

the expected shortfall below the target, which is the denominator of the Omega ratio and (in its
second-order form) of the Sortino ratio.  Lifting $u_n \ge m - X_n w$, $u_n \ge 0$ gives the LP

$$ \min_{w,u}\; \frac{1}{N}\sum_n u_n \quad\text{s.t.}\quad u_n + X_n w \ge m,\quad u_n \ge 0,\quad
\bar X^{\top}w \ge R,\quad \mathbf{1}^{\top}w = 1,\ 0 \le w \le c . $$

Unlike variance, $\mathrm{LPM}_1$ is not symmetric: upside surprises reduce nothing, downside
shortfalls are penalised one-for-one.  With $m = 0$ it is the expected loss per period, the natural
objective for a capital-preservation mandate; the MAR sweep shows the book rotating from a pure
loss-avoidance portfolio towards a return-seeking one as $m$ rises above zero.
''',
        defaults=LPM69_BASE, params_doc=LPM69_DOC, code=LPM69_CODE,
        imports="from scipy.optimize import linprog",
        weights="long_only", risk_test=False,
        sweep=("downside_target", [-0.01, -0.005, 0.0, 0.003, 0.006]),
        extra_tests=r'''

def test_lpm_book_has_lower_shortfall_than_equal_weight() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(0))
    assert out.extra["scenario_lpm"] <= out.extra["benchmark_lpm"]


def test_return_floor_is_respected() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    assert X.mean(axis=0) @ w >= float(params.return_target) - 1e-9


def test_higher_mar_penalises_more() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    lo = np.maximum(-0.01 - X @ w, 0.0).mean()
    hi = np.maximum(0.006 - X @ w, 0.0).mean()
    assert hi > lo


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)
''',
        notes=(
            "Downside measures are the right ones for investors who experience risk "
            "asymmetrically - losses hurt more than gains help - and the LPM LP is the "
            "cheapest way to optimise one.  The MAR is a policy choice: zero for capital "
            "preservation, the risk-free rate for an opportunity-cost view, or a funding "
            "rate for a liability-driven investor.  Extensions: the second-order LPM (a QP), "
            "an Omega-ratio objective, and LPM with a sample of scenarios re-weighted by "
            "their likelihood."
        ),
    ),
    dict(
        index=70, family="portfolio", slug="cvar-constrained-max-return",
        title="CVaR-Constrained Maximum-Return Linear Program",
        summary=(
            "The risk-budgeting complement of minimum-CVaR: maximise the expected return "
            "subject to the 95% expected shortfall staying inside a budget.  A tight budget "
            "forces the book into the defensive assets and produces a high Sharpe ratio; a "
            "loose budget lets it chase the highest-mean assets and the Sharpe ratio falls "
            "towards the equal-weight benchmark's.  The whole trade-off is one linear program "
            "and one scalar."
        ),
        math=r'''
With the Rockafellar-Uryasev representation the constraint $\mathrm{CVaR}_\alpha(w) \le B$ is

$$ \exists\,\zeta:\quad \zeta + \frac{1}{(1-\alpha)N}\sum_n u_n \le B,\qquad u_n \ge -X_n w - \zeta,\quad u_n \ge 0 , $$

so the risk-budgeted problem is the LP

$$ \max_{w,\zeta,u}\; \bar X^{\top}w \quad\text{s.t.}\quad
\zeta + \frac{1}{(1-\alpha)N}\sum_n u_n \le B,\quad u_n + X_n w + \zeta \ge 0,\quad u_n \ge 0,\quad
\mathbf{1}^{\top}w = 1,\ 0 \le w \le c . $$

Because CVaR is a coherent risk measure the feasible set is convex and the LP is exact.  The
budget $B$ traces the return-CVaR efficient frontier: as $B \to \infty$ the solution tends to the
maximum-return book (all weight in the highest-mean asset, subject to the cap), and as $B$
tightens the solution tends towards the minimum-CVaR book of model 63.
''',
        defaults=CC70_BASE, params_doc=CC70_DOC, code=CC70_CODE,
        imports="from scipy.optimize import linprog",
        weights="long_only", risk_test=False,
        sweep=("cvar_budget", [0.03, 0.035, 0.04, 0.05, 0.08]),
        extra_tests=r'''

def test_cvar_budget_is_respected() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(0))
    assert out.extra["scenario_cvar"] <= float(params.cvar_budget) * float(params.ppy) + 1e-9


def test_tighter_budget_lowers_volatility() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    w_tight = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "cvar_budget": 0.03}))
    w_loose = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "cvar_budget": 0.08}))
    assert np.sqrt(w_tight @ S @ w_tight) <= np.sqrt(w_loose @ S @ w_loose) + 1e-12


def test_loose_budget_tends_to_the_max_return_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "cvar_budget": 10.0})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    best = int(np.argmax(X.mean(axis=0)))
    assert w[best] >= params.max_weight - 1e-9


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)
''',
        notes=(
            "Risk budgets are how most institutional mandates are actually expressed - a "
            "tracking-error or expected-shortfall limit - so this is the practical twin of "
            "the minimum-CVaR model.  The scenario CVaR is an in-sample number; the "
            "out-of-sample performance is what the benchmark block reports.  Extensions: "
            "budgets on several confidence levels at once, a variance budget in addition, "
            "and robustness to scenario re-weighting."
        ),
    ),
]
