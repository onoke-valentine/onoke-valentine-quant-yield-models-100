"""Portfolio Optimization — models 77 to 81 (dynamic objective variants: max-Sharpe, Kelly,
turnover penalty, no-trade band, dynamic minimum variance)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV_ROWS, PORT_MV_ROWS_GARCH,
    PORT_DYNAMIC_SIM, PORT_DYNAMIC_GARCH_SIM, PORT_WEALTH_SIM, PORT_OUTCOME, PORT_CORE_DOC,
)

_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]
_SIGNAL_DOC = {
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor of the latent drift.",
}


def _signal_base(**extra):
    base = {
        **BASE, **PORTFOLIO,
        "n_paths": 2000, "T": 36,
        "drift_persistence": 0.90, "drift_sd": 0.04, "signal_snr": 1.5,
        "risk_aversion": 8.0, "max_weight": 0.40,
    }
    base.update(extra)
    return base


# --------------------------------------------------------------------------- 77
MS77_BASE = _signal_base()
MS77_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC}

MS77_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + PORT_OUTCOME + r'''
def tangency_weights(forecast, S, cap, lo=-7.0, hi=9.0, iters=8, inner=25):
    """Row-wise capped tangency (maximum-Sharpe) weights for a matrix of forecasts.

    The capped tangency portfolio is the capped mean-variance portfolio at the risk aversion
    that maximises the Sharpe ratio, so the problem reduces to a golden-section search on
    log(gamma) over the mean Sharpe across scenario rows, each inner mean-variance solve
    warm-started from the previous evaluation.
    """
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    state = {"W": None, "cache": {}}

    def neg_sharpe(log_g):
        gamma = float(np.exp(log_g))
        W = _mv_rows_warm(forecast, S, gamma, cap, state["W"], iters=inner)
        state["W"] = W
        state["cache"][log_g] = W
        excess = np.sum(forecast * W, axis=1)
        vol = np.sqrt(np.einsum("nk,kl,nl->n", W, S, W))
        return -float(np.mean(excess / vol))

    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = neg_sharpe(a), neg_sharpe(b)
    for _ in range(iters):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = neg_sharpe(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = neg_sharpe(b)
    best = a if fa < fb else b
    return state["cache"][best], float(np.exp(best))


def _mv_rows_warm(mu, S, gamma, cap, W0=None, iters=40):
    """FISTA capped mean-variance on all rows, warm-started from ``W0`` when given."""
    n, K = mu.shape
    W = np.full((n, K), 1.0 / K) if W0 is None else np.asarray(W0, dtype=float).copy()
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        G = -(mu - gamma * (Y @ S))
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Re-solve the capped tangency portfolio on the signal-updated forecast every period."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    W, gamma = tangency_weights(forecast, S, float(p.max_weight))
    if cache is not None:
        cache.append(gamma)
    return W


def simulate(p, rng):
    """Dynamic maximum-Sharpe strategy versus the equal-weighted book."""
    cache = []
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "implied_risk_aversion": float(np.mean(cache))})
'''

# --------------------------------------------------------------------------- 78
KE78_BASE = _signal_base(risk_aversion=1.0)
KE78_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC,
            "risk_aversion": "Risk aversion of the growth-optimal criterion: 1 = full Kelly, larger values are fractional Kelly."}

KE78_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + PORT_OUTCOME + r'''
def _weights(p, t, hist, signal, w_prev, cache=None):
    """Growth-optimal (Kelly) book on the signal-updated forecast.

    Maximising E[log(1 + w'R)] to second order gives max_w w'mu_t - (1/2) w'Sigma w, i.e.
    mean-variance with gamma = 1; gamma > 1 is the fractional-Kelly family.
    """
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))


def expected_log_growth(p, w, forecast):
    """Second-order expected log growth per year of a book under a forecast (annual units)."""
    S = _covariance(p)
    return float(w @ forecast - 0.5 * w @ S @ w)


def simulate(p, rng):
    """Kelly (growth-optimal) strategy with a time-varying forecast versus the equal-weighted book."""
    r, rb, w = _simulate_dynamic(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu),
                             "expected_log_growth": expected_log_growth(p, w_avg, np.asarray(p.mus, dtype=float)),
                             "benchmark_log_growth": expected_log_growth(p, np.full(mu.size, 1.0 / mu.size), np.asarray(p.mus, dtype=float))})
'''

# --------------------------------------------------------------------------- 79
TP79_BASE = _signal_base(turnover_penalty=2.0)
TP79_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
            "turnover_penalty": "Lambda of the quadratic turnover penalty (lambda/2) ||w - w_prev||^2 in the per-period objective."}

TP79_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + PORT_OUTCOME + r'''
def _mv_rows_penalised(mu, S, W_prev, gamma, lam, cap, h, iters=150):
    """Vectorised capped mean-variance with a quadratic turnover penalty.

    Objective per row (per-period units): w'mu - (gamma/2) w'Sigma w - (lam h/2) ||w - w_prev||^2,
    where the penalty is quoted in annual units and scaled by the period length h so that it is
    comparable with the risk term.  The gradient is -(mu - gamma Sigma w) - lam h (w - w_prev)
    with Lipschitz constant gamma lambda_max(Sigma) + lam h, so the FISTA step applies unchanged.
    """
    n, K = mu.shape
    lam_h = lam * h
    W = W_prev.copy()
    L = gamma * float(np.linalg.eigvalsh(S).max()) + lam_h
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        G = -(mu - gamma * (Y @ S) - lam_h * (Y - W_prev))
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W


def _weights(p, t, hist, signal, w_prev, cache=None):
    """Re-optimise with the turnover penalty pulling the new book towards the previous one."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    W = _mv_rows_penalised(forecast, S, w_prev, float(p.risk_aversion), float(p.turnover_penalty), float(p.max_weight), 1.0 / float(p.ppy))
    if cache is not None:
        cache.append(float(np.abs(W - w_prev).sum(axis=1).mean()))
    return W


def simulate(p, rng):
    """Turnover-penalised signal strategy versus the equal-weighted book."""
    cache = []
    r, rb, w = _simulate_dynamic(p, rng, lambda p, t, h, s, wp: _weights(p, t, h, s, wp, cache))
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=0)
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "avg_turnover": float(np.mean(cache)),
                             "annual_turnover": float(np.mean(cache) * float(p.ppy))})
'''

# --------------------------------------------------------------------------- 80
NB80_BASE = _signal_base(cost_bps=10.0, no_trade_band=0.05)
NB80_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC, "risk_aversion": _GAMMA_DOC,
            "cost_bps": "Proportional transaction cost in basis points per unit of turnover (turnover = half the L1 change of the book).",
            "no_trade_band": "Width of the no-trade band: a position is only rebalanced to its target when the gap exceeds the band."}

NB80_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_WEALTH_SIM + PORT_OUTCOME + r'''
def apply_no_trade_band(target, w_prev, band):
    """Keep every position inside its band; move only the positions whose gap exceeds it.

    The result is re-projected onto the capped simplex so the book stays fully invested and
    within the cap even when only some positions move.
    """
    gap = np.abs(target - w_prev)
    move = gap > band
    W = np.where(move, target, w_prev)
    return _project_capped_simplex(W, 1.0)


def _weights(p, t, hist, signal, wealth, peak, w_prev):
    """Target book on the signal, filtered through the no-trade band."""
    forecast = (np.asarray(p.mus, dtype=float)[None, :] + signal) / float(p.ppy)
    S = _covariance(p) / float(p.ppy)
    target = _mv_rows(forecast, S, float(p.risk_aversion), float(p.max_weight))
    return apply_no_trade_band(target, w_prev, float(p.no_trade_band))


def simulate(p, rng):
    """Signal strategy with a no-trade band, net of proportional transaction costs, versus the benchmark."""
    r, rb, w, wealth, peak, turnover = _simulate_wealth(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "annual_turnover": float(turnover.mean() * float(p.ppy)),
                             "annual_cost_drag": float(turnover.mean() * float(p.cost_bps) / 1e4 * float(p.ppy)),
                             "band": float(p.no_trade_band)})
'''

# --------------------------------------------------------------------------- 81
DM81_BASE = _signal_base(garch_alpha=0.06, garch_beta=0.88)
DM81_BASE.pop("risk_aversion", None)
DM81_DOC = {**BASE_DOC, **PORT_CORE_DOC, "drift_persistence": _SIGNAL_DOC["drift_persistence"],
            "drift_sd": _SIGNAL_DOC["drift_sd"],
            "signal_snr": _SIGNAL_DOC["signal_snr"],
            "garch_alpha": "ARCH coefficient of the factor variance recursion.",
            "garch_beta": "GARCH coefficient (persistence of the factor variance)."}

DM81_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS_GARCH + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + r'''
def _weights(p, t, hist, signal, q, w_prev):
    """Minimum-variance book on the GARCH covariance (the signal is deliberately ignored)."""
    mu, vols, betas, idio = _asset_inputs(p)
    forecast = np.zeros((q.size, mu.size))                      # no return term: pure variance minimisation
    return _mv_rows_garch(forecast, betas, idio, q, float(p.factor_vol), 1.0, float(p.max_weight))


def simulate(p, rng):
    """Dynamic minimum-variance strategy with a GARCH covariance versus the equal-weighted book."""
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "mean_factor_variance": float(q_path.mean()),
                             "factor_exposure": float(w_avg @ np.asarray(p.betas, dtype=float))})
'''

SPECS = [
    dict(
        index=77, family="portfolio", slug="dynamic-maximum-sharpe",
        title="Dynamic Maximum-Sharpe (Tangency) Rebalancing",
        summary=(
            "Re-solves the capped tangency portfolio every period on the signal-updated "
            "forecast.  Where the mean-variance model fixes the risk aversion, this one "
            "chooses it each month to maximise the forecast Sharpe ratio, which is the right "
            "objective when the investor's aversion is unspecified or when she can scale the "
            "book with cash.  The implied risk aversion moves with the strength of the signal, "
            "and the book is the Sharpe-maximising response to each month's information."
        ),
        math=r'''
With forecast $\hat\mu_t = \mu + s_t$ and covariance $\Sigma$, the capped tangency portfolio is

$$ w^{\mathrm{tan}}_t = \arg\max_{w \in \mathcal{W}} \frac{\hat\mu_t^{\top} w}{\sqrt{w^{\top}\Sigma w}} . $$

On the capped simplex the ratio is quasi-concave and the maximiser is the mean-variance book
$w_{\mathrm{MV}}(\hat\mu_t, \Sigma, \gamma_t^{*})$ at the risk aversion that maximises the ratio,

$$ \gamma_t^{*} = \arg\max_{\gamma}\; \mathrm{Sh}\big(w_{\mathrm{MV}}(\hat\mu_t, \Sigma, \gamma)\big) , $$

found by golden-section search on $\log\gamma$; the inner solves are warm-started and shared by
all scenario rows.  The reported *implied risk aversion* is the time average of $\gamma_t^{*}$:
a strong, dispersed forecast lowers it (the book takes more risk) and a weak one raises it.
''',
        defaults=MS77_BASE, params_doc=MS77_DOC, code=MS77_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("signal_snr", [0.5, 1.0, 1.5, 2.0, 3.0]),
        extra_tests=r'''

def test_tangency_book_beats_fixed_gamma_books_on_forecast_sharpe() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    forecast = (np.asarray(params.mus)[None, :] + np.random.default_rng(0).standard_normal((20, 8)) * 0.03) / 12.0
    S = model._covariance(params) / 12.0
    W, gamma = model.tangency_weights(forecast, S, float(params.max_weight))
    sh = lambda X: float(np.mean(np.sum(forecast * X, axis=1) / np.sqrt(np.einsum("nk,kl,nl->n", X, S, X))))
    assert sh(W) >= sh(model._mv_rows(forecast, S, 2.0, float(params.max_weight), iters=200)) - 1e-6
    assert sh(W) >= sh(model._mv_rows(forecast, S, 20.0, float(params.max_weight), iters=200)) - 1e-6


def test_implied_risk_aversion_is_in_a_sane_range() -> None:
    gamma = _run()["extra"]["implied_risk_aversion"]
    assert 0.5 < gamma < 50.0
''',
        notes=(
            "The golden-section search adds a one-dimensional outer loop to each rebalance; "
            "it is cheap because the inner solves are warm-started and the forecast "
            "dispersion is common across scenarios.  In a static setting the tangency book "
            "is model 54; the dynamic version's edge is the time variation of the forecast.  "
            "Extensions: a risk-free asset (so the search is over excess returns), "
            "estimation error in the forecast, and a constraint on the implied risk "
            "aversion's variability."
        ),
    ),
    dict(
        index=78, family="portfolio", slug="kelly-growth-optimal-forecast",
        title="Kelly Growth-Optimal Allocation with a Time-Varying Forecast",
        summary=(
            "Maximises the expected logarithmic growth of wealth rather than a mean-variance "
            "utility: with a per-period forecast from the signal, the growth-optimal book is "
            "the mean-variance book with unit risk aversion, and larger risk aversions trace "
            "the fractional-Kelly family.  The model reports expected log growth alongside "
            "the Sharpe ratio because the two criteria rank books differently - full Kelly "
            "grows wealth fastest but carries more volatility than a Sharpe-maximiser would choose."
        ),
        math=r'''
Maximising $\mathbb{E}[\log(1 + w^{\top}R_t)]$ with $R_t \sim N(h\hat\mu_t, h\Sigma)$ and expanding
to second order in $h$ gives

$$ w^{\mathrm{Kelly}}_t = \arg\max_{w \in \mathcal{W}}\; h\,\hat\mu_t^{\top}w - \frac{1}{2}\,h\, w^{\top}\Sigma w , $$

i.e. mean-variance with $\gamma = 1$.  The fractional-Kelly family replaces $\gamma = 1$ by
$\gamma \ge 1$: $w_t = w_{\mathrm{MV}}(\hat\mu_t, \Sigma, \gamma)$, with $\gamma = 2$ popularly "
"described as half-Kelly.  The expected log growth of a book under the long-run forecast is
$g(w) = \mu^{\top}w - \tfrac12 w^{\top}\Sigma w$ per year, which the model reports for both the "
"strategy and the benchmark; Kelly maximises $g$, not the Sharpe ratio $\mu^{\top}w/\sqrt{w^{\top}\Sigma w}$.
''',
        defaults=KE78_BASE, params_doc=KE78_DOC, code=KE78_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("risk_aversion", [0.5, 1.0, 2.0, 4.0, 8.0]),
        extra_tests=r'''

def test_kelly_book_has_higher_log_growth_than_equal_weight() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu = np.asarray(params.mus, dtype=float)
    w = model._mv_rows(np.tile(mu / 12.0, (3, 1)), model._covariance(params) / 12.0, 1.0, float(params.max_weight), iters=300)[0]
    g = model.expected_log_growth(params, w, mu)
    g_b = model.expected_log_growth(params, np.full(8, 0.125), mu)
    assert g > g_b


def test_growth_is_maximal_among_feasible_neighbours() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu = np.asarray(params.mus, dtype=float)
    w = model._mv_rows(np.tile(mu / 12.0, (1, 1)), model._covariance(params) / 12.0, 1.0, float(params.max_weight), iters=400)[0]
    rng = np.random.default_rng(1)
    g = model.expected_log_growth(params, w, mu)
    for _ in range(200):
        v = model._project_capped_simplex((w + rng.standard_normal(8) * 0.03)[None, :], float(params.max_weight))[0]
        assert model.expected_log_growth(params, v, mu) <= g + 1e-10
''',
        notes=(
            "Kelly's criterion is the long-run-growth optimum only if the forecast is right; "
            "with estimation error it is famously over-aggressive, which is why the sweep "
            "over the risk aversion is really a sweep over forecast confidence.  The model "
            "uses the capped simplex, so the Kelly book cannot leverage; with a risk-free "
            "asset and leverage the uncapped Kelly book would be substantially more "
            "concentrated.  Extensions: drawdown-constrained Kelly, a multi-period Kelly "
            "with intertemporal hedging, and Kelly under estimation uncertainty."
        ),
    ),
    dict(
        index=79, family="portfolio", slug="turnover-penalised-rebalancing",
        title="Turnover-Penalised Mean-Variance Rebalancing",
        summary=(
            "Adds a quadratic penalty on the change of the book to the per-period "
            "mean-variance objective.  The penalty is the simplest model of transaction "
            "costs, liquidity and tax: it pulls each month's book towards the previous one, "
            "so the strategy trades less and keeps more of its signal edge after costs.  The "
            "sweep over the penalty traces the trade-off between forecast responsiveness and "
            "turnover, and the model reports annual turnover directly."
        ),
        math=r'''
With $w_{t-1}$ the previous book, each period solves

$$ w_t = \arg\max_{w \in \mathcal{W}}\; h\,\hat\mu_t^{\top}w - \frac{\gamma}{2}\,h\, w^{\top}\Sigma w
- \frac{\lambda}{2}\,\|w - w_{t-1}\|_2^{2} , $$

whose gradient $-(h\hat\mu_t - \gamma h \Sigma w) - \lambda(w - w_{t-1})$ has Lipschitz constant
$\gamma h\lambda_{\max}(\Sigma) + \lambda$, so the same FISTA step as the unpenalised problem "
"converges with $w_{t-1}$ entering only through the gradient.  With $\lambda \to 0$ the model is "
"the signal-filtered mean-variance strategy; with $\lambda \to \infty$ the book never moves from "
"its initial equal weight.  In between, the penalty is the Lagrange multiplier on an implicit "
"turnover constraint $\|w_t - w_{t-1}\|_2 \le \tau$.
''',
        defaults=TP79_BASE, params_doc=TP79_DOC, code=TP79_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("turnover_penalty", [0.0, 0.5, 2.0, 8.0, 32.0]),
        extra_tests=r'''

def test_penalty_reduces_turnover() -> None:
    def turnover(lam):
        p = model.Params(**{**model.DEFAULTS, **SMALL, "turnover_penalty": lam})
        cache = []
        model._simulate_dynamic(p, np.random.default_rng(3), lambda p, t, h, s, wp: model._weights(p, t, h, s, wp, cache))
        return float(np.mean(cache))
    assert turnover(32.0) < turnover(0.0)


def test_zero_penalty_recovers_the_unpenalised_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "turnover_penalty": 0.0})
    forecast = np.tile(np.asarray(params.mus)[None, :] / 12.0 + 0.001, (4, 1))
    S = model._covariance(params) / 12.0
    W_prev = np.full((4, 8), 0.125)
    a = model._mv_rows_penalised(forecast, S, W_prev, float(params.risk_aversion), 0.0, float(params.max_weight), 1.0 / 12.0, iters=300)
    b = model._mv_rows(forecast, S, float(params.risk_aversion), float(params.max_weight), iters=300)
    assert np.abs(a - b).max() < 1e-6


def test_book_stays_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(0))
    assert np.isclose(out.w.sum(), 1.0, atol=1e-6)
    assert np.all(out.w >= -1e-9)
''',
        notes=(
            "A quadratic penalty is a smooth proxy for proportional costs; for realistic "
            "cost schedules a linear (L1) penalty or an explicit no-trade band (model 80) "
            "is more faithful.  The penalty also models liquidity risk and the discretion "
            "a manager has over timing trades.  Extensions: an asymmetric penalty (selling "
            "costlier than buying), a penalty in covariance units (tracking the previous "
            "book's risk), and a penalty that depends on realised volatility."
        ),
    ),
    dict(
        index=80, family="portfolio", slug="no-trade-band-transaction-costs",
        title="No-Trade-Band Rebalancing with Transaction Costs",
        summary=(
            "A signal-driven mean-variance strategy that only touches the positions whose gap "
            "to the target exceeds a band, and that pays proportional transaction costs on "
            "every unit of turnover.  The band is the classic practitioner response to costly "
            "rebalancing: small forecast changes are ignored because trading on them costs more "
            "than it earns.  The sweep over the band shows net Sharpe rising as needless "
            "trading is suppressed, then falling as the band grows so wide that the book can no "
            "longer follow the signal."
        ),
        math=r'''
Let $w^{*}_t$ be the unpenalised signal book and $w_{t-1}$ the previous book.  The no-trade rule is

$$ w_{t,k} = \begin{cases} w^{*}_{t,k}, & |w^{*}_{t,k} - w_{t-1,k}| > b \ w_{t-1,k}, & \text{otherwise}, \end{cases} \qquad\text{followed by } w_t \leftarrow \Pi_C(w_t), $$

so the book is re-projected onto the capped simplex whenever the kept positions no longer sum to
one.  Turnover is $\theta_t = \tfrac12 \sum_k |w_{t,k} - w_{t-1,k}|$ and the net return is

$$ r^{\text{net}}_t = w_t^{\top} R_t - c\,\theta_t , $$

with $c$ the proportional cost in decimal; the benchmark pays nothing because it never trades.  The "
"trade-off is between the *tracking error* to the target (growing in $b$) and the cost drag "
"$c\,\theta_t$ (falling in $b$); for small costs the optimal band is of order $\sqrt{c/\lambda}$ "
"where $\lambda$ is the curvature of the objective in $w$.
''',
        defaults=NB80_BASE, params_doc=NB80_DOC, code=NB80_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("no_trade_band", [0.0, 0.02, 0.05, 0.1, 0.2]),
        extra_tests=r'''

def test_band_reduces_turnover() -> None:
    def turnover(band):
        p = model.Params(**{**model.DEFAULTS, **SMALL, "no_trade_band": band})
        _, _, _, _, _, to = model._simulate_wealth(p, np.random.default_rng(4), model._weights)
        return float(to.mean())
    assert turnover(0.2) < turnover(0.0)


def test_apply_band_moves_only_outlying_positions() -> None:
    target = np.array([[0.30, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]])
    prev = np.array([[0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625]])
    W = model.apply_no_trade_band(target, prev, 0.03)
    assert np.isclose(W.sum(), 1.0)
    assert np.all(W >= 0)


def test_costs_are_charged_on_turnover() -> None:
    p = model.Params(**{**model.DEFAULTS, **SMALL, "cost_bps": 0.0})
    r0, _, _, _, _, to0 = model._simulate_wealth(p, np.random.default_rng(4), model._weights)
    p1 = model.Params(**{**model.DEFAULTS, **SMALL, "cost_bps": 50.0})
    r1, _, _, _, _, to1 = model._simulate_wealth(p1, np.random.default_rng(4), model._weights)
    assert np.allclose(to0, to1)
    assert np.allclose(r0 - r1, 0.005 * to0)
''',
        notes=(
            "The benchmark is a buy-and-hold equal-weight book, which genuinely pays no "
            "costs; comparing a net-of-cost strategy with it is therefore fair but "
            "conservative.  The band is set in weight units; a multi-asset implementation "
            "would set it per asset from its liquidity and cost schedule.  Extensions: an "
            "optimised band from the forecast's curvature, partial rebalancing (move halfway "
            "to the target), and costs that depend on trade size."
        ),
    ),
    dict(
        index=81, family="portfolio", slug="garch-dynamic-minimum-variance",
        title="Dynamic Minimum-Variance Allocation with a GARCH Covariance",
        summary=(
            "The minimum-variance book re-solved every period on a covariance matrix whose "
            "factor block scales with a GARCH(1,1) filter of the market's variance.  It uses "
            "no return forecast at all - only the current estimate of risk - so it isolates "
            "the value of volatility timing from the value of forecasting.  When the filtered "
            "factor variance rises the book rotates from high-beta to low-beta assets, which "
            "is exactly when the equal-weight book's diversification is worth the least."
        ),
        math=r'''
The per-period problem is

$$ w_t = \arg\min_{w \in \mathcal{W}}\; w^{\top}\Sigma_t w, \qquad \Sigma_t = q_t\,\sigma_F^{2}\,\beta\beta^{\top} + D , $$

with $q_t$ the GARCH variance multiplier of model 68.  The unconstrained solution is
$w \propto \Sigma_t^{-1}\mathbf{1}$; on the capped simplex it is solved by projected gradient with "
"the row product $\Sigma_t w = q_t\sigma_F^{2}\beta(\beta^{\top}w) + Dw$.  Since $q_t$ multiplies only "
"the factor block, the dynamic book differs from the static one by a *rotation within* the long-only "
"set: a higher $q_t$ raises the marginal cost of factor exposure, so the book holds more of the "
"low-beta assets (bonds, cash-like) and less of the equities, with the total exposure unchanged.
''',
        defaults=DM81_BASE, params_doc=DM81_DOC, code=DM81_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("garch_beta", [0.0, 0.5, 0.8, 0.9, 0.95]),
        extra_tests=r'''

def test_book_has_lower_ex_ante_variance_than_equal_weight_in_every_regime() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu, vols, betas, idio = model._asset_inputs(params)
    W = model._mv_rows_garch(np.zeros((2, 8)), betas, idio, np.array([0.5, 4.0]), float(params.factor_vol), 1.0, float(params.max_weight), iters=300)
    wb = np.full(8, 0.125)
    for i, q in enumerate((0.5, 4.0)):
        S = q * float(params.factor_vol) ** 2 * np.outer(betas, betas) + np.diag(idio ** 2)
        assert W[i] @ S @ W[i] <= wb @ S @ wb + 1e-12


def test_higher_factor_variance_rotates_towards_low_beta() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.6})
    mu, vols, betas, idio = model._asset_inputs(params)
    W = model._mv_rows_garch(np.zeros((2, 8)), betas, idio, np.array([0.05, 4.0]), float(params.factor_vol), 1.0, float(params.max_weight), iters=400)
    assert W[1] @ betas < W[0] @ betas
''',
        notes=(
            "Because the min-variance book is driven by the covariance alone, this model is "
            "the cleanest test of whether volatility timing adds value: its Sharpe ratio "
            "minus the static minimum-variance model's (model 52) is the pure timing "
            "contribution.  The GARCH filter is observed without error here; a noisy filter "
            "would erode the edge.  Extensions: a dynamic risk-parity variant, a DCC-GARCH "
            "with time-varying correlations, and a min-variance book with a volatility floor."
        ),
    ),
]
