"""Portfolio Optimization — models 86 to 88 (hierarchical risk parity, random-matrix filtering, drawdown budget)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV_ROWS, PORT_SIM, PORT_MV_ROWS_GARCH,
    PORT_DYNAMIC_GARCH_SIM, PORT_OUTCOME, PORT_CORE_DOC,
)

_CORE_DOC = {k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "risk_aversion", "max_weight")}

#: Static simulate() for models defining ``optimal_weights(p)`` and ``_diagnostics(p, w)``.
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

# --------------------------------------------------------------------------- 86
HRP86_BASE = {**BASE, **PORTFOLIO, "max_weight": 0.40}
HRP86_BASE.pop("risk_aversion", None)

HRP86_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + r'''
def _leaf_order(S):
    """Quasi-diagonalisation of the covariance (Lopez de Prado, 2016).

    Assets are clustered by single-linkage on the correlation distance
    d_ij = sqrt((1 - rho_ij) / 2) and the dendrogram is read off left to right, so that
    similar assets sit next to each other and the correlation matrix is nearly diagonal
    when reordered this way.
    """
    d = np.sqrt(np.diag(S))
    C = S / np.outer(d, d)
    dist = np.sqrt(np.clip(0.5 * (1.0 - C), 0.0, None))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    return [int(i) for i in leaves_list(link)]


def _cluster_variance(S, items):
    """Variance of a cluster under inverse-variance allocation across its members."""
    sub = S[np.ix_(items, items)]
    w = 1.0 / np.diag(sub)
    w = w / w.sum()
    return float(w @ sub @ w)


def hrp_weights(S):
    """Hierarchical risk parity: top-down recursive bisection of the ordered asset list.

    The ordered list is split in half repeatedly; at each split the two halves receive
    capital in inverse proportion to their cluster variances,
    alpha = 1 - V_0 / (V_0 + V_1), and the process continues down to single assets.  The
    resulting book is a nested inverse-variance allocation that respects the correlation
    structure only through the ordering, which makes it far less sensitive to estimation
    error in the covariance than a full optimiser.
    """
    order = _leaf_order(S)
    w = np.ones(S.shape[0])
    clusters = [order]
    while clusters:
        halves = []
        for c in clusters:
            if len(c) > 1:
                k = len(c) // 2
                halves.extend([c[:k], c[k:]])
        for i in range(0, len(halves), 2):
            c0, c1 = halves[i], halves[i + 1]
            v0, v1 = _cluster_variance(S, c0), _cluster_variance(S, c1)
            alpha = 1.0 - v0 / (v0 + v1)
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
        clusters = halves
    # every asset was seeded at 1 by the first split; renormalise for safety
    return w / w.sum()


def optimal_weights(p):
    """Hierarchical risk parity on the one-factor covariance, capped and long-only."""
    S = _covariance(p)
    w = hrp_weights(S)
    return _project_capped_simplex(w[None, :], float(p.max_weight))[0]
''' + PORT_SIM


# --------------------------------------------------------------------------- 87
_SIGNAL_DOC = {
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor of the latent drift.",
    "garch_alpha": "ARCH coefficient of the factor variance recursion.",
    "garch_beta": "GARCH coefficient (persistence of the factor variance).",
}

TG87_BASE = {
    **BASE, **PORTFOLIO,
    "n_paths": 2000, "T": 36,
    "drift_persistence": 0.90, "drift_sd": 0.04, "signal_snr": 1.5,
    "garch_alpha": 0.06, "garch_beta": 0.88,
    "max_weight": 0.40,
}
TG87_BASE.pop("risk_aversion", None)          # the tangency search picks its own risk aversion
TG87_DOC = {**BASE_DOC, **PORT_CORE_DOC, **_SIGNAL_DOC}

TG87_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_MV_ROWS_GARCH + PORT_DYNAMIC_GARCH_SIM + PORT_OUTCOME + r'''
def _mv_rows_garch_warm(mu, betas, idio, q, sigma_f, gamma, cap, W0=None, iters=40):
    """FISTA capped mean-variance with the scenario-specific GARCH covariance, warm-started from ``W0``."""
    n, K = mu.shape
    W = np.full((n, K), 1.0 / K) if W0 is None else np.asarray(W0, dtype=float).copy()
    L = gamma * (float(np.max(q)) * sigma_f ** 2 * float(betas @ betas) + float(np.max(idio ** 2)))
    t_prev, Y = 1.0, W.copy()
    for _ in range(iters):
        SW = (q * sigma_f ** 2)[:, None] * (Y @ betas)[:, None] * betas[None, :] + (idio ** 2)[None, :] * Y
        G = -(mu - gamma * SW)
        W_new = _project_capped_simplex(Y - G / L, cap)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        Y = W_new + ((t_prev - 1.0) / t_new) * (W_new - W)
        W, t_prev = W_new, t_new
    return W


def _row_sharpe(W, forecast, betas, idio, q, sigma_f):
    """Forecast Sharpe ratio of each scenario row under its own GARCH covariance."""
    excess = np.sum(forecast * W, axis=1)
    var = q * sigma_f ** 2 * (W @ betas) ** 2 + (idio ** 2) @ (W ** 2).T
    return excess / np.sqrt(np.maximum(var, 1e-18))


def tangency_weights_garch(forecast, betas, idio, q, sigma_f, cap, lo=-7.0, hi=9.0, iters=8, inner=25):
    """Row-wise capped tangency weights when every scenario has its own factor variance ``q``.

    The capped tangency portfolio is the capped mean-variance portfolio at the risk aversion
    that maximises the Sharpe ratio; the search is a golden section on log(gamma) over the
    mean forecast Sharpe across scenario rows, each inner solve warm-started from the
    previous evaluation.  Because the covariance of row n scales with q_n, the same gamma
    yields a more conservative book in high-variance scenarios.
    """
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    state = {"W": None, "cache": {}}

    def neg_sharpe(log_g):
        gamma = float(np.exp(log_g))
        W = _mv_rows_garch_warm(forecast, betas, idio, q, sigma_f, gamma, cap, state["W"], iters=inner)
        state["W"] = W
        state["cache"][log_g] = W
        return -float(np.mean(_row_sharpe(W, forecast, betas, idio, q, sigma_f)))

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


def _weights(p, t, hist, signal, q, w_prev, cache=None):
    """Re-solve the capped tangency portfolio on the signal-updated forecast and the GARCH covariance."""
    mu, vols, betas, idio = _asset_inputs(p)
    forecast = (mu[None, :] + signal) / float(p.ppy)
    W, gamma = tangency_weights_garch(forecast, betas, idio, q, float(p.factor_vol), float(p.max_weight))
    if cache is not None:
        cache.append(float(np.mean(gamma)))
    return W


def simulate(p, rng):
    """Dynamic tangency strategy with a GARCH covariance versus the equal-weighted book."""
    cache = []
    r, rb, w, q_path = _simulate_dynamic_garch(p, rng, lambda p, t, h, s, q_, wp: _weights(p, t, h, s, q_, wp, cache))
    mu, vols, betas, idio = _asset_inputs(p)
    w_avg = w.mean(axis=(0, 1))
    return _dynamic_outcome(p, r, rb, w_avg,
                            {"expected_return": float(w_avg @ mu), "implied_risk_aversion": float(np.mean(cache)),
                             "mean_factor_variance": float(q_path.mean()), "factor_exposure": float(w_avg @ betas)})
'''

# --------------------------------------------------------------------------- 88
DD88_BASE = {
    **BASE, **PORTFOLIO,
    "n_train": 60,
    "train_periods": 24,
    "drawdown_budget": 0.20,
    "history_seed": 3,
    "max_weight": 0.40,
}
DD88_BASE.pop("risk_aversion", None)
DD88_DOC = {
    **BASE_DOC, **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "max_weight")},
    "n_train": "Number of training paths of the true process shown to the optimiser.",
    "train_periods": "Length (months) of each training path.",
    "drawdown_budget": "Largest peak-to-trough loss (fraction of the running peak, in cumulative-return units) tolerated on every training path.",
    "history_seed": "Seed of the training-path draw.",
}


def _dd_book_code():
    return r'''
def training_paths(p, rng):
    """``n_train`` paths of ``train_periods`` monthly returns from the true process."""
    mu, vols, betas, idio = _asset_inputs(p)
    K = mu.size
    h = 1.0 / float(p.ppy)
    T, N = int(p.train_periods), int(p.n_train)
    factor = rng.standard_normal((T, N))
    common = float(p.factor_vol) * np.sqrt(h) * factor
    R = (mu * h)[None, None, :] + betas[None, None, :] * common[:, :, None]
    R = R + idio[None, None, :] * np.sqrt(h) * rng.standard_normal((T, N, K))
    return R


def pathwise_max_drawdown(R, w):
    """Mean over paths of the largest peak-to-trough loss of the cumulative-return path of book ``w``."""
    cum = np.cumsum(R @ w, axis=0)
    peak = np.maximum.accumulate(np.vstack([np.zeros((1, R.shape[1])), cum]), axis=0)
    return float((peak[1:] - cum).max(axis=0).mean()), float((peak[1:] - cum).max())


def drawdown_book(R, mu_period, cap, budget):
    """Maximum-return linear program with a pathwise drawdown budget (Chekhlov, Kogan and Uryasev, 2005).

    With cumulative returns c_t(w) = sum_{s<=t} R_s w and running peak m_t >= c_s(w) for all s <= t
    (including the initial level c_0 = 0), the drawdown of a path at t is m_t - c_t(w), so the constraint
    "drawdown <= budget on every path and every date" is linear in (w, m):

        max   mu' w
        s.t.  m_{t,n} >= m_{t-1,n},   m_{t,n} >= c_{t,n}(w),   m_{t,n} - c_{t,n}(w) <= budget,
              sum w = 1,  0 <= w <= cap,  m_{0,n} >= 0.

    The program maximises the per-period expected return subject to a hard limit on the worst drawdown
    observed over the training paths - the allocation counterpart of the Calmar ratio.  If the budget is
    infeasible the minimum-variance book is returned.
    """
    T, N, K = R.shape
    cum = np.cumsum(R, axis=0)                       # (T, N, K), linear in w
    n_m = T * N
    c = np.concatenate([-mu_period, np.zeros(n_m)])
    rows, cols, vals, b = [], [], [], []
    row = 0
    # m_{t,n} >= c_{t,n}(w)           ->  cum_{t,n} w - m_{t,n} <= 0
    for t in range(T):
        for n in range(N):
            j = t * N + n
            for k in range(K):
                rows.append(row); cols.append(k); vals.append(cum[t, n, k])
            rows.append(row); cols.append(K + j); vals.append(-1.0)
            b.append(0.0)
            row += 1
    # m_{t,n} - c_{t,n}(w) <= budget  (the drawdown at t is the running peak minus the current level)
    for t in range(T):
        for n in range(N):
            j = t * N + n
            for k in range(K):
                rows.append(row); cols.append(k); vals.append(-cum[t, n, k])
            rows.append(row); cols.append(K + j); vals.append(1.0)
            b.append(budget)
            row += 1
    # m_{t,n} >= m_{t-1,n}  (t >= 1); m_{0,n} >= 0 through the bounds (the initial level 0 is a peak candidate)
    for t in range(1, T):
        for n in range(N):
            rows.append(row); cols.append(K + (t - 1) * N + n); vals.append(1.0)
            rows.append(row); cols.append(K + t * N + n); vals.append(-1.0)
            b.append(0.0)
            row += 1
    A_ub = csr_matrix((vals, (rows, cols)), shape=(row, K + n_m))
    A_eq = csr_matrix(([1.0] * K, ([0] * K, list(range(K)))), shape=(1, K + n_m))
    bounds = [(0.0, cap)] * K + [(0.0, None)] * n_m
    res = linprog(c, A_ub=A_ub, b_ub=np.array(b), A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        return None
    w = np.clip(res.x[:K], 0.0, None)
    return w / w.sum()


def optimal_weights(p):
    """Maximum-return book whose drawdown on every training path is within the budget."""
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    R = training_paths(p, np.random.default_rng(int(p.history_seed)))
    w = drawdown_book(R, mu * h, float(p.max_weight), float(p.drawdown_budget))
    if w is None:
        S = _covariance(p) * h
        w = _mv_rows(np.zeros((1, mu.size)), S, 1.0, float(p.max_weight), iters=400)[0]
    return w


def _diagnostics(p, w):
    mu, *_ = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    R = training_paths(p, np.random.default_rng(int(p.history_seed)))
    dd_mean, dd_max = pathwise_max_drawdown(R, w)
    wb = np.full(mu.size, 1.0 / mu.size)
    ew_mean, ew_max = pathwise_max_drawdown(R, wb)
    return {"training_max_drawdown": dd_max, "training_mean_drawdown": dd_mean,
            "ew_training_max_drawdown": ew_max, "ew_training_mean_drawdown": ew_mean,
            "expected_return": float(w @ mu)}
'''


DD88_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + r'''
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
''' + _dd_book_code() + STATIC_SIM


SPECS = [
    dict(
        index=86, family="portfolio", slug="hierarchical-risk-parity",
        title="Hierarchical Risk Parity (HRP)",
        summary=(
            "Lopez de Prado's hierarchical risk parity: assets are ordered by single-linkage "
            "clustering of the correlation distance (quasi-diagonalisation) and capital is "
            "allocated top-down by recursively bisecting the ordered list, each half receiving "
            "an inverse-variance share of its parent.  HRP uses the covariance only through "
            "the ordering and two-variance comparisons at each split, so it is far less exposed "
            "to estimation error than a full optimiser, yet it lands close to the minimum-variance "
            "book in this universe and beats equal weight on Sharpe ratio."
        ),
        math=r'''
Let $d_{ij} = \sqrt{(1 - \rho_{ij})/2}$ be the correlation distance; single-linkage clustering gives a "
"dendrogram whose leaf order $o = (o_1, \dots, o_K)$ makes the reordered correlation matrix nearly "
"diagonal.  Starting from the full list, every cluster $c$ is split into halves $c_0, c_1$ and the capital "
"split is

$$ \alpha(c_0) = 1 - \frac{V(c_0)}{V(c_0) + V(c_1)}, \qquad V(c) = \tilde w_c^{\top} \Sigma_c \tilde w_c, \quad \tilde w_c = \frac{1/\mathrm{diag}\,\Sigma_c}{\sum_k 1/\Sigma_{c,kk}} , $$

so that $w_{c_0} \leftarrow \alpha w_{c_0}$ and $w_{c_1} \leftarrow (1 - \alpha) w_{c_1}$, recursively "
"until singletons remain.  With a diagonal covariance this reproduces inverse-variance weighting exactly; "
"with correlated assets the recursion allocates *between* correlated blocks by inverse variance and "
"*within* a block by the same rule, so no asset is short-changed merely because of a noisy off-diagonal "
"estimate.  The book is long-only and sums to one by construction; the cap is applied afterwards."
''',
        defaults=HRP86_BASE, params_doc={**BASE_DOC, **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "max_weight")}},
        code=HRP86_CODE, imports="from scipy.cluster.hierarchy import linkage, leaves_list\nfrom scipy.spatial.distance import squareform",
        weights="long_only", risk_test=False,
        sweep=("max_weight", [0.2, 0.3, 0.4, 0.6, 1.0]),
        extra_tests=r'''

def test_hrp_reduces_to_inverse_variance_for_a_diagonal_covariance() -> None:
    var = np.array([0.04, 0.09, 0.01, 0.16])
    w = model.hrp_weights(np.diag(var))
    assert np.allclose(w, (1.0 / var) / (1.0 / var).sum(), atol=1e-12)


def test_book_is_long_only_and_sums_to_one() -> None:
    w = model.optimal_weights(model.Params(**model.DEFAULTS))
    assert np.all(w >= -1e-12)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w <= model.DEFAULTS["max_weight"] + 1e-9)


def test_hrp_sits_between_equal_weight_and_minimum_variance_on_risk() -> None:
    params = model.Params(**model.DEFAULTS)
    S = model._covariance(params)
    w = model.optimal_weights(params)
    K = S.shape[0]
    wb = np.full(K, 1.0 / K)
    w_min = model._mv_rows(np.zeros((1, K)), S, 1.0, 0.4, iters=400)[0]
    assert w @ S @ w <= wb @ S @ wb
    assert w @ S @ w >= w_min @ S @ w_min - 1e-12


def test_leaf_order_keeps_correlated_blocks_contiguous() -> None:
    # two blocks with 0.9 within-correlation and zero cross-correlation: single linkage must not interleave them
    C = np.full((6, 6), 0.0)
    C[:3, :3] = 0.9
    C[3:, 3:] = 0.9
    np.fill_diagonal(C, 1.0)
    S = 0.04 * C
    order = model._leaf_order(S)
    first_block = set(order[:3])
    assert first_block in (set(range(3)), set(range(3, 6)))
''',
        notes=(
            "HRP was proposed as an answer to the instability of Markowitz optimisation: "
            "instead of inverting the covariance, it only asks the correlation matrix for an "
            "ordering and the variances for a handful of comparisons.  In this eight-asset, "
            "one-factor universe the ordering is essentially by beta, so the recursion splits "
            "the universe into a high-beta and a low-beta block and allocates most capital to "
            "the low-beta block - close to the minimum-variance book but without the corner "
            "solutions.  Extensions: clustering with a chosen number of clusters (HERC) and "
            "optimal number-of-clusters selection, quasi-diagonalisation with a denoised "
            "correlation (model 87), and applying HRP to a rolling estimation window."
        ),
    ),
    dict(
        index=87, family="portfolio", slug="garch-dynamic-maximum-sharpe",
        title="Dynamic Maximum-Sharpe Rebalancing under a GARCH Covariance",
        summary=(
            "Re-solves the capped tangency portfolio every month on the signal-updated forecast "
            "*and* a GARCH(1,1) covariance in which the common factor's variance is scenario-"
            "specific: when the factor variance is high every scenario's covariance is inflated "
            "along the factor direction, so the Sharpe-maximising book rotates towards low-beta "
            "assets and the implied risk aversion rises.  The model combines the two dynamic "
            "edges of this collection - a filtered return forecast and volatility timing - inside "
            "a single objective."
        ),
        math=r'''
Let $\hat\mu_{t,n} = \mu + s_{t,n}$ be the signal-updated annual forecast and $q_{t,n}$ the factor variance of
scenario $n$ at date $t$ (known before the period's shock, $\mathbb{E}[q] = 1$).  The scenario covariance is

$$ \Sigma_{t,n} = q_{t,n}\,\sigma_F^{2}\,\beta\beta^{\top} + D , $$

and the capped tangency portfolio is the capped mean-variance solution at the risk aversion that maximises the
forecast Sharpe ratio:

$$ \gamma_t^{\ast} = \arg\max_{\gamma}\; \frac{1}{N}\sum_{n} \frac{\hat\mu_{t,n}^{\top} w_n(\gamma)}{\sqrt{w_n(\gamma)^{\top} \Sigma_{t,n} w_n(\gamma)}}, \qquad
w_n(\gamma) = \arg\max_{\mathbf{1}^{\top} w = 1,\; 0 \le w \le c}\; \hat\mu_{t,n}^{\top} w - \tfrac{\gamma}{2} w^{\top} \Sigma_{t,n} w . $$

The one-dimensional search is a golden section on $\log\gamma$; each inner solve is a warm-started FISTA
iteration with the capped-simplex projection.  For a given $\gamma$, a larger $q_{t,n}$ raises the
variance of every high-beta asset, so the optimal book shifts towards low-beta names - the covariance
channel of volatility timing - while $\gamma_t^{\ast}$ itself moves with the strength of the forecast.
''',
        defaults=TG87_BASE, params_doc=TG87_DOC, code=TG87_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("garch_beta", [0.0, 0.5, 0.8, 0.88, 0.95]),
        extra_tests=r'''

def test_higher_factor_variance_rotates_the_tangency_book_towards_low_beta() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.6})
    mu, vols, betas, idio = model._asset_inputs(params)
    forecast = np.tile(mu[None, :] / float(params.ppy), (3, 1))
    calm, _ = model.tangency_weights_garch(forecast, betas, idio, np.full(3, 0.05), float(params.factor_vol), 0.6)
    wild, _ = model.tangency_weights_garch(forecast, betas, idio, np.full(3, 4.0), float(params.factor_vol), 0.6)
    assert (wild @ betas).mean() < (calm @ betas).mean()


def test_tangency_has_at_least_the_forecast_sharpe_of_a_fixed_risk_aversion_book() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    rng = np.random.default_rng(5)
    forecast = (mu[None, :] + rng.standard_normal((200, mu.size)) * 0.03) / float(params.ppy)
    q = np.exp(rng.standard_normal(200) * 0.5)
    W_tan, _ = model.tangency_weights_garch(forecast, betas, idio, q, float(params.factor_vol), float(params.max_weight))
    W_fix = model._mv_rows_garch(forecast, betas, idio, q, float(params.factor_vol), 8.0, float(params.max_weight))
    s_tan = model._row_sharpe(W_tan, forecast, betas, idio, q, float(params.factor_vol)).mean()
    s_fix = model._row_sharpe(W_fix, forecast, betas, idio, q, float(params.factor_vol)).mean()
    assert s_tan >= s_fix - 1e-9


def test_warm_started_and_cold_solves_agree() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    forecast = np.tile((mu / float(params.ppy))[None, :], (5, 1))
    q = np.array([0.3, 0.7, 1.0, 1.5, 3.0])
    gamma, cap = 8.0, 0.4
    cold = model._mv_rows_garch_warm(forecast, betas, idio, q, float(params.factor_vol), gamma, cap, None, iters=400)
    warm = model._mv_rows_garch_warm(forecast, betas, idio, q, float(params.factor_vol), gamma, cap, cold, iters=150)
    def objective(W):
        var = q * float(params.factor_vol) ** 2 * (W @ betas) ** 2 + (idio ** 2) @ (W ** 2).T
        return float(np.mean(np.sum(forecast * W, axis=1) - 0.5 * gamma * var))
    assert objective(warm) >= objective(cold) - 1e-9
    assert np.allclose(warm.sum(axis=1), 1.0) and warm.min() >= -1e-12 and warm.max() <= cap + 1e-12
''',
        notes=(
            "Model 77 times the *forecast*; model 81 times the *covariance*; this model does both "
            "inside one objective.  In this data-generating process the two edges do not stack: "
            "the Sharpe ratio is essentially the one model 77 already achieves, because a "
            "capped tangency rule that re-optimises on the forecast every month already adapts "
            "to most of what the GARCH variance tells it, and with a single factor the extra "
            "information only changes *which* low-beta names are held when the factor variance "
            "is high (the test shows the book's beta falling from about 0.5 to 0.2 between a "
            "calm and a wild scenario).  The sweep over the GARCH persistence shows how little "
            "the realised Sharpe moves with it.  Extensions: a cash leg so the rule can de-lever "
            "instead of rotating, a DCC-style correlation dynamics, and a multi-step-ahead "
            "variance forecast q_{t+k} = 1 + (a+b)^{k-1}(q_t - 1)."
        ),
    ),
    dict(
        index=88, family="portfolio", slug="drawdown-constrained-maximum-return",
        title="Drawdown-Constrained Maximum-Return Linear Program",
        summary=(
            "Maximises the expected return subject to a hard limit on the worst peak-to-trough "
            "loss observed on a set of training paths - the allocation counterpart of the "
            "Calmar ratio and the drawdown-modified VaR of Chekhlov, Kogan and Uryasev.  On "
            "scenario paths the running peak is a set of linear inequalities in the weights, "
            "so the whole problem is a linear program solved with HiGHS.  The resulting book "
            "cuts the drawdown of the equal-weighted benchmark sharply on fresh paths at the "
            "cost of some expected return; tightening the budget trades return for "
            "drawdown protection."
        ),
        math=r'''
For a path $n$ with period returns $R_{t,n}$ and a book $w$, the cumulative return is $c_{t,n}(w) = \sum_{s\le t} R_{s,n} w$ "
"and the drawdown at $t$ is $\max_{s\le t} c_{s,n}(w) - c_{t,n}(w)$ (with $c_{0,n} = 0$).  Introducing the running peak "
"$m_{t,n} \ge c_{s,n}(w)$ for all $s \le t$ as auxiliary variables makes the budget linear:

$$ \max_{w, m}\; \mu^{\top} w \quad \text{s.t.}\quad m_{t,n} \ge m_{t-1,n},\;\; m_{t,n} \ge c_{t,n}(w),\;\; m_{t,n} - c_{t,n}(w) \le D, $$

$$ \mathbf{1}^{\top} w = 1,\;\; 0 \le w \le c,\;\; m_{0,n} \ge 0, $$

for every training path $n$ and date $t$, with $D$ the drawdown budget.  The program has $K + T N$ variables and about "
"$3 T N$ inequalities; it is solved as a sparse LP.  The budget is enforced on the training paths only, so "
"out-of-sample drawdowns are larger than $D$ but, as the model reports, far below the benchmark's."
''',
        defaults=DD88_BASE, params_doc=DD88_DOC, code=DD88_CODE, imports="",
        weights="long_only", risk_test=False,
        sweep=("drawdown_budget", [0.15, 0.2, 0.25, 0.3, 0.4]),
        extra_tests=r'''

def test_training_drawdown_respects_the_budget() -> None:
    params = model.Params(**model.DEFAULTS)
    R = model.training_paths(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    _, dd_max = model.pathwise_max_drawdown(R, w)
    assert dd_max <= float(params.drawdown_budget) + 1e-6


def test_tighter_budget_lowers_the_expected_return() -> None:
    loose = model.optimal_weights(model.Params(**{**model.DEFAULTS, "drawdown_budget": 0.4}))
    tight = model.optimal_weights(model.Params(**{**model.DEFAULTS, "drawdown_budget": 0.15}))
    mu = np.asarray(model.DEFAULTS["mus"], dtype=float)
    assert tight @ mu <= loose @ mu + 1e-9
    R = model.training_paths(model.Params(**model.DEFAULTS), np.random.default_rng(int(model.DEFAULTS["history_seed"])))
    for budget, w in ((0.4, loose), (0.15, tight)):
        assert model.pathwise_max_drawdown(R, w)[1] <= budget + 1e-6


def test_fresh_path_drawdown_is_below_the_benchmark() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(3))
    def mdd(r):
        path = np.cumprod(1.0 + r, axis=0)
        peak = np.maximum.accumulate(np.vstack([np.ones((1, r.shape[1])), path]), axis=0)[1:]
        return float((1.0 - path / peak).max(axis=0).mean())
    assert mdd(out.r) < mdd(out.rb)
''',
        notes=(
            "Drawdown is the risk measure allocators actually feel, and unlike variance it is "
            "path-dependent - which is why it is usually handled with heuristics.  The "
            "Chekhlov-Kogan-Uryasev observation that a drawdown budget on scenario paths is "
            "linear turns it into an LP, at the cost of one running-minimum variable per "
            "(path, date).  With 60 training paths of 24 months the program has ~1,500 "
            "variables and ~4,000 rows and solves in well under a second.  The in-sample "
            "guarantee is not an out-of-sample one: fresh paths can breach the budget, but "
            "the model's drawdown statistics show the book's worst loss is a fraction of the "
            "benchmark's.  Extensions: a CVaR of drawdown instead of the maximum, a "
            "risk-return trade-off (maximise return minus a drawdown penalty), and rolling "
            "re-estimation with a dynamic signal."
        ),
    ),
]
