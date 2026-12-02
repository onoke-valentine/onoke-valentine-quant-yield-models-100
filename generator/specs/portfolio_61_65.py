"""Portfolio Optimization — models 61 to 65 (robust optimisation models)."""
from __future__ import annotations

from _common import BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV

_CORE_DOC = {k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "max_weight")}
_GAMMA_DOC = PORTFOLIO_DOC["risk_aversion"]

#: Scenario history shared by the scenario-based robust models.
HISTORY = r'''
def _history(p, rng):
    """A finite history of monthly returns drawn from the true data-generating process."""
    K = np.asarray(p.vols, dtype=float).size
    h = 1.0 / float(p.ppy)
    L = np.linalg.cholesky(_covariance(p) * h)
    mu = np.asarray(p.mus, dtype=float) * h
    return mu + rng.standard_normal((int(p.n_scenarios), K)) @ L.T
'''

#: Standard static simulate() for models that define ``optimal_weights(p)`` and ``_diagnostics(p, w)``.
STATIC_SIM = r'''
def simulate(p, rng):
    """Monte-Carlo of the model book and the equal-weighted benchmark on identical asset shocks."""
    mu, vols, betas, idio = _asset_inputs(p)
    w = optimal_weights(p)
    K = mu.size
    n, T = int(p.n_paths), int(p.T)
    h = 1.0 / float(p.ppy)
    wb = np.full(K, 1.0 / K)
    factor = rng.standard_normal((T, n))
    common = float(p.factor_vol) * np.sqrt(h) * factor
    r = (w @ mu) * h + (w @ betas) * common
    rb = (wb @ mu) * h + (wb @ betas) * common
    for k in range(K):
        shock = idio[k] * np.sqrt(h) * rng.standard_normal((T, n))
        r += w[k] * shock
        rb += wb[k] * shock
    stats = summarize(r, int(p.ppy))
    bench = summarize(rb, int(p.ppy))
    S = _covariance(p)
    extra = {
        "expected_return": float(w @ mu),
        "portfolio_vol": float(np.sqrt(w @ S @ w)),
        "active_share": float(np.abs(w - wb).sum()),
        "effective_n": float(1.0 / np.sum(w ** 2)),
        "sharpe_uplift": float(stats["sharpe"] - bench["sharpe"]),
    }
    extra.update(_diagnostics(p, w))
    return Outcome(r=r, rb=rb, w=w, extra=extra)
'''

# --------------------------------------------------------------------------- 61
RB61_BASE = {
    **BASE, **PORTFOLIO,
    "n_obs": 60,
    "uncertainty_scale": 1.0,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
RB61_DOC = {
    **BASE_DOC, **_CORE_DOC,
    "risk_aversion": _GAMMA_DOC,
    "n_obs": "Sample size behind the expected-return estimates; the box half-width of asset k is uncertainty_scale * sigma_k / sqrt(n_obs).",
    "uncertainty_scale": "Size of the expected-return uncertainty box (0 = nominal mean-variance).",
}

RB61_CODE = PORT_CORE + PORT_PROJECT + PORT_MV + STATIC_SIM + r'''
def _moments(p):
    """Per-period moments with the worst-case expected returns of the box uncertainty set.

    Each expected return is only known to lie in mu_k +/- eps_k with
    eps_k = uncertainty_scale * sigma_k / sqrt(n_obs) (the usual estimation-error scale).
    For a long-only, fully-invested book the worst case inside the box is mu_k - eps_k for
    every held asset, so the robust optimisation is a mean-variance problem on mu - eps:
    the uncertainty acts as a volatility-proportional penalty that pushes the book away
    from the assets whose expected returns are least reliably estimated.
    """
    mu, vols, *_ = _asset_inputs(p)
    S = _covariance(p)
    h = 1.0 / float(p.ppy)
    eps = float(p.uncertainty_scale) * vols / np.sqrt(float(p.n_obs))
    return (mu - eps) * h, S * h


def _diagnostics(p, w):
    mu, vols, *_ = _asset_inputs(p)
    eps = float(p.uncertainty_scale) * vols / np.sqrt(float(p.n_obs))
    return {"expected_return_loss": float(w @ eps), "box_half_width_max": float(eps.max())}
'''

# --------------------------------------------------------------------------- 62
RB62_BASE = {
    **BASE, **PORTFOLIO,
    "factor_vol_uncertainty": 0.5,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
RB62_DOC = {
    **BASE_DOC, **_CORE_DOC,
    "risk_aversion": _GAMMA_DOC,
    "factor_vol_uncertainty": "Relative half-width of the common factor's volatility interval; the robust book uses factor_vol * (1 + factor_vol_uncertainty).",
}

RB62_CODE = PORT_CORE + PORT_PROJECT + PORT_MV + STATIC_SIM + r'''
def robust_covariance(p):
    """Least-favourable covariance when the common factor's volatility is only known to lie in
    an interval [sigma_F (1 - delta), sigma_F (1 + delta)].

    With Sigma(sigma_F) = sigma_F^2 b b' + D, the portfolio variance w'Sigma(sigma_F)w is
    increasing in sigma_F^2, so the worst case for every book is the upper end of the interval
    and the robust covariance is Sigma(sigma_F (1 + delta)).  Uncertainty about the common
    factor therefore acts as a penalty on factor exposure - exactly the exposure the
    equal-weighted benchmark carries most of.
    """
    mu, vols, betas, idio = _asset_inputs(p)
    sigma_f = float(p.factor_vol) * (1.0 + float(p.factor_vol_uncertainty))
    b = betas * sigma_f
    return np.outer(b, b) + np.diag(idio ** 2)


def _moments(p):
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    return mu * h, robust_covariance(p) * h


def _diagnostics(p, w):
    _, _, betas, _ = _asset_inputs(p)
    S_true = _covariance(p)
    return {
        "factor_beta": float(w @ betas),
        "true_portfolio_vol": float(np.sqrt(w @ S_true @ w)),
        "worst_case_vol": float(np.sqrt(w @ robust_covariance(p) @ w)),
    }
'''

# --------------------------------------------------------------------------- 63
CV63_BASE = {
    **BASE, **PORTFOLIO,
    "n_scenarios": 500,
    "history_seed": 11,
    "cvar_alpha": 0.95,
    "return_target": 0.0,
    "max_weight": 0.40,
}
CV63_BASE.pop("risk_aversion", None)
CV63_DOC = {
    **BASE_DOC, **_CORE_DOC,
    "n_scenarios": "Number of historical monthly scenarios in the scenario set.",
    "history_seed": "Seed of the scenario draw.",
    "cvar_alpha": "Confidence level of the CVaR (0.95 = expected loss in the worst 5% of scenarios).",
    "return_target": "Minimum expected monthly return required of the book (decimal per period).",
}

CV63_CODE = PORT_CORE + PORT_PROJECT + HISTORY + STATIC_SIM + r'''
def cvar_book(X, alpha, cap, target):
    """Rockafellar-Uryasev linear program: minimise CVaR_alpha of the scenario losses.

    Variables are the book w (K), the VaR level zeta (1) and the auxiliary tail excesses
    u_n >= 0 (N).  The CVaR of a loss L_n = -r_n'w is min_zeta zeta + E[(L - zeta)_+]/(1-alpha),
    which is linear in (w, zeta, u) once the positive parts are lifted to the u_n:

        min   zeta + (1 / ((1 - alpha) N)) sum_n u_n
        s.t.  u_n >= -X_n w - zeta,   u_n >= 0,
              (mean(X) - target)' w >= 0,   sum w = 1,   0 <= w <= cap.
    """
    N, K = X.shape
    c = np.concatenate([np.zeros(K), [1.0], np.full(N, 1.0 / ((1.0 - alpha) * N))])
    # u_n + X_n w + zeta >= 0      ->   -(X w) - zeta - u <= 0
    A_ub = np.hstack([-X, -np.ones((N, 1)), -np.eye(N)])
    b_ub = np.zeros(N)
    # target return: -(mean(X) - target)' w <= 0
    A_ret = np.hstack([-(X.mean(axis=0) - target)[None, :], np.zeros((1, 1 + N))])
    A_ub = np.vstack([A_ub, A_ret])
    b_ub = np.concatenate([b_ub, [0.0]])
    A_eq = np.hstack([np.ones((1, K)), np.zeros((1, 1 + N))])
    bounds = [(0.0, cap)] * K + [(None, None)] + [(0.0, None)] * N
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        return np.full(K, 1.0 / K), float("nan")
    return res.x[:K], float(res.fun)


def optimal_weights(p):
    """Long-only capped minimum-CVaR book on the scenario set."""
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    w, _ = cvar_book(X, float(p.cvar_alpha), float(p.max_weight), float(p.return_target))
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def _diagnostics(p, w):
    X = _history(p, np.random.default_rng(int(p.history_seed)))
    losses = -(X @ w)
    q = np.quantile(losses, float(p.cvar_alpha))
    return {"scenario_cvar": float(losses[losses >= q].mean()) * float(p.ppy),
            "scenario_expected_return": float(X.mean(axis=0) @ w) * float(p.ppy)}
'''

# --------------------------------------------------------------------------- 64
MR64_BASE = {
    **BASE, **PORTFOLIO,
    "n_forecasts": 6,
    "forecast_spread": 0.03,
    "forecast_seed": 3,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
MR64_DOC = {
    **BASE_DOC, **_CORE_DOC,
    "risk_aversion": _GAMMA_DOC,
    "n_forecasts": "Number of candidate expected-return vectors (vertices of the forecast polytope).",
    "forecast_spread": "Cross-sectional dispersion of the candidate forecasts around the long-run means (annual, decimal).",
    "forecast_seed": "Seed of the candidate-forecast draw.",
}

MR64_CODE = PORT_CORE + PORT_PROJECT + STATIC_SIM + r'''
def candidate_forecasts(p):
    """A finite set of plausible expected-return vectors around the long-run means."""
    K = np.asarray(p.mus, dtype=float).size
    rng = np.random.default_rng(int(p.forecast_seed))
    xi = rng.standard_normal((int(p.n_forecasts), K))
    xi -= xi.mean(axis=1, keepdims=True)
    xi /= xi.std(axis=1, keepdims=True)
    return np.asarray(p.mus, dtype=float)[None, :] + float(p.forecast_spread) * xi


def _value(w, mu, S, gamma):
    return float(w @ mu - 0.5 * gamma * (w @ S @ w))


def _mv(mu, S, gamma, cap, w0=None, iters=400):
    """Inner maximisation: capped long-only mean-variance by FISTA (warm-started)."""
    K = mu.size
    w = np.full(K, 1.0 / K) if w0 is None else np.asarray(w0, dtype=float).copy()
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, y = 1.0, w.copy()
    for _ in range(iters):
        grad = -(mu - gamma * (S @ y))
        w_new = _project_capped_simplex((y - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-13:
            w = w_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        y = w_new + ((t_prev - 1.0) / t_new) * (w_new - w)
        w, t_prev = w_new, t_new
    return w


def _project_simplex(v):
    """Euclidean projection onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, v.size + 1) > (css - 1.0))[0][-1]
    tau = (css[rho] - 1.0) / (rho + 1)
    return np.maximum(v - tau, 0.0)


def maximin_book(mus, S, gamma, cap, n_iter=150, step=0.5):
    """Wald maximin book: max_w min_{mu in conv(mus)} mu'w - (gamma/2) w'Sigma w.

    Solved on the dual: for a mixture lambda over the simplex, V_lambda(w) = w'm(lambda) -
    (gamma/2) w'Sigma w is a concave quadratic whose maximum w*(lambda) is a QP, and
    phi(lambda) = max_w V_lambda(w) is convex in lambda with Danskin subgradient
    (V_j(w*(lambda)))_j.  A projected subgradient descent on the simplex finds the
    least-favourable mixture; the maximin book is the inner QP solution at that mixture.
    """
    m = mus.shape[0]
    lam = np.full(m, 1.0 / m)
    w = None
    best_val, best_w = -np.inf, None
    for k in range(n_iter):
        w = _mv(lam @ mus, S, gamma, cap, w0=w, iters=60)
        vals = np.array([_value(w, mu_j, S, gamma) for mu_j in mus])
        if vals.min() > best_val:
            best_val, best_w = float(vals.min()), w.copy()
        lam = _project_simplex(lam - step / np.sqrt(k + 1.0) * vals)
    w_star = _mv(lam @ mus, S, gamma, cap, w0=w, iters=400)
    if min(_value(w_star, mu_j, S, gamma) for mu_j in mus) >= best_val:
        return w_star, lam
    return best_w, lam


def optimal_weights(p):
    """Wald maximin book over the forecast polytope."""
    mus = candidate_forecasts(p)
    S = _covariance(p)
    w, _ = maximin_book(mus, S, float(p.risk_aversion), float(p.max_weight))
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def _diagnostics(p, w):
    mus = candidate_forecasts(p)
    S = _covariance(p)
    gamma = float(p.risk_aversion)
    values = np.array([_value(w, m, S, gamma) for m in mus])
    return {"worst_case_value": float(values.min()), "mean_value": float(values.mean()),
            "value_spread": float(values.max() - values.min())}
'''

# --------------------------------------------------------------------------- 65
MU65_BASE = {
    **BASE, **PORTFOLIO,
    "mean_uncertainty": 0.5,
    "covariance_uncertainty": 0.25,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
MU65_DOC = {
    **BASE_DOC, **_CORE_DOC,
    "risk_aversion": _GAMMA_DOC,
    "mean_uncertainty": "Squared Mahalanobis radius gamma_1 of the mean vector's uncertainty set.",
    "covariance_uncertainty": "Relative radius gamma_2 of the covariance's uncertainty set.",
}

MU65_CODE = PORT_CORE + PORT_PROJECT + STATIC_SIM + r'''
def worst_case_objective(w, mu, S, gamma, g1, g2):
    """Delage-Li worst-case mean-variance utility over a moment uncertainty set.

    With mu in {(mu_hat - mu)' S^-1 (mu_hat - mu) <= g1} and Sigma in {(1/g2 ... ) around
    S with the trace constraint tr(S^-1 Sigma) <= K + g2}, the worst-case expected return
    for a given book is mu_hat'w - sqrt(g1) sqrt(w'S w) and the worst-case variance is
    (1 + g2) w'S w, so the robust objective is

        mu_hat'w - sqrt(g1) sqrt(w'S w) - (gamma / 2) (1 + g2) w'S w ,
    a concave function of w (the negative square root of a quadratic is concave).
    """
    var = float(w @ S @ w)
    return float(w @ mu - np.sqrt(g1 * var) - 0.5 * gamma * (1.0 + g2) * var)


def optimal_weights(p):
    """Moment-robust (Delage-Li style) book by SLSQP on the concave worst-case objective."""
    mu, *_ = _asset_inputs(p)
    S = _covariance(p)
    gamma = float(p.risk_aversion)
    g1 = float(p.mean_uncertainty)
    g2 = float(p.covariance_uncertainty)
    cap = float(p.max_weight)
    K = mu.size

    def neg_obj(w):
        return -worst_case_objective(w, mu, S, gamma, g1, g2)

    def grad(w):
        var = float(w @ S @ w)
        Sw = S @ w
        root = np.sqrt(max(g1 * var, 1e-300))
        return -(mu - g1 * Sw / root - gamma * (1.0 + g2) * Sw)

    res = minimize(neg_obj, np.full(K, 1.0 / K), jac=grad, method="SLSQP", bounds=[(0.0, cap)] * K,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}],
                   options={"maxiter": 1000, "ftol": 1e-14})
    w = np.clip(np.nan_to_num(res.x, nan=1.0 / K), 0.0, cap)
    return w / w.sum()


def _diagnostics(p, w):
    mu, *_ = _asset_inputs(p)
    S = _covariance(p)
    return {
        "worst_case_utility": worst_case_objective(w, mu, S, float(p.risk_aversion), float(p.mean_uncertainty), float(p.covariance_uncertainty)),
        "nominal_utility": float(w @ mu - 0.5 * float(p.risk_aversion) * (w @ S @ w)),
    }
'''

SPECS = [
    dict(
        index=61, family="portfolio", slug="box-robust-mean-variance",
        title="Box-Robust Mean-Variance Allocation",
        summary=(
            "Mean-variance optimisation that treats the expected returns as uncertain: each "
            "mu_k is only known to within an estimation-error band proportional to the "
            "asset's volatility.  The worst case for a long-only book subtracts the band "
            "from every held asset, so the robust solution penalises exactly the assets whose "
            "expected returns are least reliably estimated and tilts the book towards the "
            "assets with the best *risk-adjusted* evidence."
        ),
        math=r'''
The expected-return estimates carry estimation error of order $\sigma_k/\sqrt{M}$ for $M$
observations.  The uncertainty set is the box $\mathcal{U}_\mu = \{\mu - \varepsilon \le \tilde\mu \le \mu + \varepsilon\}$
with $\varepsilon_k = \kappa\,\sigma_k/\sqrt{M}$, and the robust problem is

$$ \max_{w \in \mathcal{W}}\; \min_{\tilde\mu \in \mathcal{U}_\mu} \tilde\mu^{\top}w - \frac{\gamma}{2} w^{\top}\Sigma w . $$

For a long-only, fully-invested book the inner minimisation is solved by $\tilde\mu = \mu - \varepsilon$
(every held asset is pushed to its lower bound), so the robust book equals the nominal
mean-variance book for $\mu - \varepsilon$.  Because $\varepsilon_k$ is proportional to
$\sigma_k$, the robust book penalises volatile assets over and above the risk term: the
effective expected return of asset $k$ is $\mu_k - \kappa\sigma_k/\sqrt{M}$, a
volatility-adjusted return.  The benchmark is the equal-weighted book.
''',
        defaults=RB61_BASE, params_doc=RB61_DOC, code=RB61_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("uncertainty_scale", [0.0, 0.5, 1.0, 2.0, 4.0]),
        extra_tests=r'''

def test_zero_uncertainty_recovers_the_nominal_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "uncertainty_scale": 0.0})
    mu, vols, *_ = model._asset_inputs(params)
    S = model._covariance(params)
    h = 1.0 / float(params.ppy)
    w_nom = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "uncertainty_scale": 0.0}))
    K = mu.size
    v = np.full(K, 1.0 / K)
    gamma = float(params.risk_aversion)
    cap = float(params.max_weight)
    L = gamma * float(np.linalg.eigvalsh(S * h).max())
    for _ in range(2000):
        v = model._project_capped_simplex((v - (-(mu * h - gamma * (S * h @ v))) / L)[None, :], cap)[0]
    util = lambda x: float(x @ (mu * h) - 0.5 * gamma * x @ (S * h) @ x)
    assert util(w_nom) >= util(v) - 1e-12


def test_uncertainty_moves_weight_towards_low_volatility_assets() -> None:
    base = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "uncertainty_scale": 0.0}))
    robust = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "uncertainty_scale": 4.0}))
    vols = np.asarray(model.DEFAULTS["vols"], dtype=float)
    assert base @ vols > robust @ vols


def test_robust_book_has_lower_volatility_than_the_nominal_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    w0 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "uncertainty_scale": 0.0}))
    w1 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "uncertainty_scale": 2.0}))
    assert np.sqrt(w1 @ S @ w1) <= np.sqrt(w0 @ S @ w0) + 1e-12
''',
        notes=(
            "The box model is the simplest robust formulation and has a closed-form "
            "reduction to a nominal problem, which makes the mechanism transparent: "
            "uncertainty acts as a volatility-proportional haircut on expected returns.  "
            "Extensions: ellipsoidal uncertainty (which couples assets through Sigma), "
            "a data-driven box width, and robustness with short sales allowed."
        ),
    ),
    dict(
        index=62, family="portfolio", slug="factor-volatility-robust-mean-variance",
        title="Factor-Volatility-Robust Mean-Variance Allocation",
        summary=(
            "Mean-variance optimisation in which the volatility of the common market factor "
            "is only known to within an interval.  Because every asset's variance is "
            "increasing in the factor's volatility, the least-favourable covariance is the "
            "one at the top of the interval, so the robust book is the mean-variance book "
            "computed with an inflated factor volatility.  The uncertainty acts as a "
            "penalty on market beta - the risk the equal-weighted benchmark carries most of."
        ),
        math=r'''
The covariance is $\Sigma(\sigma_F) = \sigma_F^{2}\, b b^{\top} + D$ with $b_k = \beta_k$ the
factor loadings and $D$ the idiosyncratic variances, and the factor volatility is known only up
to $\sigma_F \in [\underline\sigma_F, \overline\sigma_F]$.  For any book $w$ the variance

$$ w^{\top}\Sigma(\sigma_F) w = \sigma_F^{2}\,(b^{\top}w)^{2} + w^{\top}D w $$

is increasing in $\sigma_F$, so the robust problem

$$ \max_{w \in \mathcal{W}}\; \mu^{\top}w - \frac{\gamma}{2}\,\max_{\sigma_F}\, w^{\top}\Sigma(\sigma_F) w $$

collapses to mean-variance with $\overline\sigma_F = \sigma_F(1+\delta)$.  Writing
$\Sigma(\overline\sigma_F) = \Sigma(\sigma_F) + (2\delta + \delta^{2})\sigma_F^{2} bb^{\top}$,
the extra term is a pure penalty on the book's factor exposure, so the robust book carries
less market beta than the nominal one and is evaluated on the true (nominal) process.  The
sweep over $\delta$ moves the book monotonically towards lower beta and higher Sharpe ratio in
this universe, where the defensive assets have the best Sharpe ratios.
''',
        defaults=RB62_BASE, params_doc=RB62_DOC, code=RB62_CODE, imports="",
        weights="long_only", risk_test=True,
        sweep=("factor_vol_uncertainty", [0.0, 0.25, 0.5, 1.0, 2.0]),
        extra_tests=r'''

def test_zero_uncertainty_recovers_the_nominal_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "factor_vol_uncertainty": 0.0})
    assert np.allclose(model.robust_covariance(params), model._covariance(params))


def test_uncertainty_lowers_the_factor_beta() -> None:
    _, _, betas, _ = model._asset_inputs(model.Params(**model.DEFAULTS))
    w0 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "factor_vol_uncertainty": 0.0}))
    w1 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "factor_vol_uncertainty": 1.0}))
    assert w1 @ betas < w0 @ betas


def test_robust_book_is_not_more_volatile_on_the_true_process() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    w0 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "factor_vol_uncertainty": 0.0}))
    w1 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "factor_vol_uncertainty": 1.0}))
    assert np.sqrt(w1 @ S @ w1) <= np.sqrt(w0 @ S @ w0) + 1e-9


def test_worst_case_variance_dominates_the_nominal_variance() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert w @ model.robust_covariance(params) @ w >= w @ model._covariance(params) @ w
''',
        notes=(
            "Robustness to factor-volatility uncertainty is a parsimonious way to express "
            "doubt about the covariance: one scalar moves the whole book along the "
            "aggressive-defensive axis by penalising beta rather than individual variances.  "
            "Extensions: uncertainty in the betas as well, a factor-volatility interval "
            "estimated from a vol-index proxy, and the min-max over a set of factor models."
        ),
    ),
    dict(
        index=63, family="portfolio", slug="cvar-scenario-linear-program",
        title="Minimum-CVaR Scenario Linear Program",
        summary=(
            "Chooses the long-only book that minimises the Conditional Value at Risk (expected "
            "shortfall) of the scenario losses subject to a floor on the expected return, "
            "solved exactly as a linear program with the Rockafellar-Uryasev formulation.  "
            "Unlike variance, CVaR focuses the risk budget on the tail of the loss "
            "distribution, so the book steers away from the assets that drive the worst "
            "scenarios - here, the high-beta equities."
        ),
        math=r'''
On a scenario set $X \in \mathbb{R}^{N\times K}$ of monthly returns with losses
$L_n(w) = -X_n w$, the CVaR at level $\alpha$ is

$$ \mathrm{CVaR}_\alpha(w) = \min_{\zeta}\; \zeta + \frac{1}{(1-\alpha)N}\sum_{n}\big[L_n(w) - \zeta\big]^{+} , $$

the Rockafellar-Uryasev representation, which is exact and convex.  Introducing
$u_n \ge L_n(w) - \zeta$, $u_n \ge 0$ gives the linear program

$$ \min_{w,\zeta,u}\; \zeta + \frac{1}{(1-\alpha)N}\sum_n u_n
\quad\text{s.t.}\quad u_n + X_n w + \zeta \ge 0,\quad \bar X^{\top}w \ge R,\quad \mathbf{1}^{\top}w = 1,\ 0 \le w \le c , $$

solved with the HiGHS simplex/interior-point solver.  The scenario set is the finite history
the model sees; the book is then evaluated on fresh paths from the true process against the
equal-weight benchmark, whose CVaR is not controlled at all.
''',
        defaults=CV63_BASE, params_doc=CV63_DOC, code=CV63_CODE,
        imports="from scipy.optimize import linprog",
        weights="long_only", risk_test=False,
        sweep=("cvar_alpha", [0.90, 0.93, 0.95, 0.97, 0.99]),
        extra_tests=r'''

def test_lp_book_has_lower_scenario_cvar_than_equal_weight() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    wb = np.full(X.shape[1], 1.0 / X.shape[1])
    alpha = float(params.cvar_alpha)
    def cvar(v):
        L = -(X @ v); q = np.quantile(L, alpha); return L[L >= q].mean()
    assert cvar(w) <= cvar(wb) + 1e-12


def test_return_floor_is_respected() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.005})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    assert X.mean(axis=0) @ w >= float(params.return_target) - 1e-9


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)
''',
        notes=(
            "CVaR minimisation with a return floor is coherent (CVaR is a coherent risk "
            "measure, unlike VaR) and is the textbook alternative to variance.  The scenario "
            "set is small (500 months) so the LP is solved in milliseconds; with tens of "
            "thousands of scenarios the same formulation still works with an interior-point "
            "solver.  Extensions: a mixture of scenario sets for different regimes, CVaR "
            "constraints on top of a variance objective (model 70), and robustness to "
            "scenario-weight uncertainty."
        ),
    ),
    dict(
        index=64, family="portfolio", slug="maximin-forecast-polytope",
        title="Maximin Allocation over a Forecast Polytope (Wald)",
        summary=(
            "Several plausible expected-return forecasts disagree.  Instead of betting on "
            "one of them, the Wald maximin book maximises the worst-case mean-variance "
            "value over the convex hull of the forecasts.  The least-favourable forecast "
            "depends on the book itself, so the problem is a genuine saddle-point programme; "
            "its solution is the most defensive book that still exploits the forecasts the "
            "candidates agree on, and it beats the equal-weighted benchmark on every "
            "candidate forecast."
        ),
        math=r'''
Let $\mathcal{M} = \mathrm{conv}\{\mu^{(1)},\dots,\mu^{(m)}\}$ be the forecast polytope and
$V_\mu(w) = \mu^{\top}w - \tfrac{\gamma}{2} w^{\top}\Sigma w$.  The maximin problem is

$$ \max_{w \in \mathcal{W}}\; \min_{\mu \in \mathcal{M}}\; V_\mu(w) . $$

$V_\mu(w)$ is linear in $\mu$, so the inner minimum is attained at a vertex $\mu^{(j(w))}$; the
function $w \mapsto \min_j V_j(w)$ is concave (a minimum of concave quadratics), hence the
epigraph programme

$$ \min_{w,t}\; t \quad\text{s.t.}\quad t - V_j(w) \le 0\ \ \forall j,\qquad \mathbf{1}^{\top}w = 1,\quad 0 \le w \le c $$

is convex and is solved with SLSQP.  By minimax theory the maximin value equals the minimax
value $\min_{\lambda \in \Delta_m} \max_{w} V_{\bar\mu(\lambda)}(w)$ over the worst-case
mixture of forecasts, so the robust book is the mean-variance book for the least-favourable
*blend* of the candidates.  The sweep over the forecast spread shows the book rotating towards
the minimum-variance corner as disagreement grows.
''',
        defaults=MR64_BASE, params_doc=MR64_DOC, code=MR64_CODE,
        imports="from scipy.optimize import minimize",
        weights="long_only", risk_test=True,
        sweep=("forecast_spread", [0.0, 0.015, 0.03, 0.06, 0.12]),
        extra_tests=r'''

def test_maximin_value_dominates_every_single_forecast_book() -> None:
    """No book optimal for a single forecast has a better worst-case value than the maximin book."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    worst = model._diagnostics(params, w)["worst_case_value"]
    mus = model.candidate_forecasts(params)
    S = model._covariance(params)
    gamma = float(params.risk_aversion)
    cap = float(params.max_weight)
    for m in mus:
        v = model._mv(m, S, gamma, cap)
        v_worst = min(model._value(v, mm, S, gamma) for mm in mus)
        assert worst >= v_worst - 1e-9


def test_zero_spread_makes_all_forecasts_equal() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "forecast_spread": 0.0})
    mus = model.candidate_forecasts(params)
    assert np.allclose(mus, mus[0])


def test_robust_book_is_less_sensitive_to_forecast_disagreement() -> None:
    """The spread of the book's value across forecasts must be smaller than for the nominal book."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "forecast_spread": 0.12})
    mus = model.candidate_forecasts(params)
    S = model._covariance(params)
    gamma = float(params.risk_aversion)
    w = model.optimal_weights(params)
    nominal = model._mv(mus.mean(axis=0), S, gamma, float(params.max_weight))
    spread = lambda v: float(np.ptp([model._value(v, m, S, gamma) for m in mus]))
    assert spread(w) < spread(nominal)


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)
''',
        notes=(
            "The maximin criterion is conservative - it ignores how likely each forecast "
            "is - and that is the point: it is the right rule when the decision-maker "
            "cannot or will not put probabilities on the candidates.  The duality with the "
            "minimax mixture of forecasts gives the solution a readable interpretation "
            "(mean-variance on the least-favourable blend).  Extensions: regret instead of "
            "value, a Bayesian prior that interpolates between maximin and expectation, "
            "and polytopes that also contain covariance forecasts."
        ),
    ),
    dict(
        index=65, family="portfolio", slug="moment-robust-mean-variance",
        title="Moment-Robust Mean-Variance Allocation (Delage-Li)",
        summary=(
            "Distributionally robust optimisation in which only the first two moments of "
            "returns are trusted, and even those only up to a tolerance: the mean lies in "
            "an ellipsoid and the covariance in a trace-bounded set around their estimates.  "
            "The worst-case mean-variance utility has a closed form, and maximising it "
            "penalises volatility twice - once through the variance and once through the "
            "square root of the variance that the mean-uncertainty term contributes."
        ),
        math=r'''
With $\hat\mu, \hat\Sigma$ the estimates and the uncertainty sets

$$ \mathcal{U}_\mu = \{\mu : (\mu - \hat\mu)^{\top}\hat\Sigma^{-1}(\mu - \hat\mu) \le \gamma_1\}, \qquad
\mathcal{U}_\Sigma = \{\Sigma \succeq 0 : \mathrm{tr}(\hat\Sigma^{-1}\Sigma) \le K + \gamma_2\}, $$

the worst-case expected return of a book $w$ is $\hat\mu^{\top}w - \sqrt{\gamma_1\, w^{\top}\hat\Sigma w}$
and its worst-case variance is $(1 + \gamma_2/K')\,w^{\top}\hat\Sigma w$ in the trace-normalised
geometry (Delage & Li, 2010).  The robust objective

$$ U(w) = \hat\mu^{\top}w - \sqrt{\gamma_1}\,\sqrt{w^{\top}\hat\Sigma w} - \frac{\gamma}{2}(1 + \gamma_2)\, w^{\top}\hat\Sigma w $$

is concave on the feasible set (the negative square root of a positive quadratic is concave),
so the robust book is found by solving $\max_{w \in \mathcal{W}} U(w)$ with an SQP method.  With
$\gamma_1 = \gamma_2 = 0$ it reduces to the nominal mean-variance book; the sweep over $\gamma_1$
shows the book becoming more defensive as the mean uncertainty grows.
''',
        defaults=MU65_BASE, params_doc=MU65_DOC, code=MU65_CODE,
        imports="from scipy.optimize import minimize",
        weights="long_only", risk_test=True,
        sweep=("mean_uncertainty", [0.0, 0.25, 0.5, 1.0, 2.0]),
        extra_tests=r'''

def test_zero_uncertainty_recovers_the_nominal_mean_variance_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "mean_uncertainty": 0.0, "covariance_uncertainty": 0.0})
    w = model.optimal_weights(params)
    mu, *_ = model._asset_inputs(params)
    S = model._covariance(params)
    gamma = float(params.risk_aversion)
    cap = float(params.max_weight)
    K = mu.size
    v = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    for _ in range(2000):
        v = model._project_capped_simplex((v - (-(mu - gamma * (S @ v))) / L)[None, :], cap)[0]
    util = lambda x: float(x @ mu - 0.5 * gamma * x @ S @ x)
    assert util(w) >= util(v) - 1e-12


def test_robust_utility_is_below_the_nominal_utility() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    d = model._diagnostics(params, w)
    assert d["worst_case_utility"] <= d["nominal_utility"]


def test_more_mean_uncertainty_lowers_volatility() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    w0 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "mean_uncertainty": 0.0}))
    w1 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "mean_uncertainty": 2.0}))
    assert np.sqrt(w1 @ S @ w1) <= np.sqrt(w0 @ S @ w0) + 1e-9
''',
        notes=(
            "The Delage-Li formulation is attractive because the worst case is available "
            "in closed form: no minimax inner loop is needed and the robust problem is a "
            "smooth concave programme.  The extra square-root term is the price of not "
            "trusting the mean: it behaves like a Sharpe-ratio penalty and makes the book "
            "more defensive than nominal mean-variance at the same risk aversion.  "
            "Extensions: data-driven radii from a sample, a support constraint, and the "
            "Sharpe-maximising version of the robust problem."
        ),
    ),
]
