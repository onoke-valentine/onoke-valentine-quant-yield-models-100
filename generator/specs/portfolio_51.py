"""Portfolio Optimization — models 51 to 55 (static efficient-frontier models).

All five use the shared eight-asset universe and the one-factor covariance in
``_common``.  The benchmark is the equal-weighted book on identical shocks, so
the edge is whatever the optimiser finds that a naive 1/8 book misses.
"""
from __future__ import annotations

from _common import BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_SIM

# --------------------------------------------------------------------------- 51
MV51_BASE = {
    **BASE,
    **PORTFOLIO,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
MV51_DOC = {
    **BASE_DOC,
    **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol")},
    "risk_aversion": "Mean-variance risk aversion gamma: higher values pull the book towards the minimum-variance allocation.",
    "max_weight": "Long-only position cap per asset class.",
}

MV51_CODE = PORT_CORE + r'''
def optimal_weights(p):
    """Capped long-only mean-variance weights (FISTA + capped-simplex projection).

    Solves max_w w'mu - (gamma/2) w'Sigma w  s.t.  sum w = 1, 0 <= w <= max_weight.
    The projection onto the capped simplex is exact (bisection on the shift), so the
    solution is feasible to machine precision; acceleration keeps the iteration count low.
    """
    mu, S = _moments(p)
    gamma = float(p.risk_aversion)
    cap = float(p.max_weight)
    K = mu.size
    w = np.full(K, 1.0 / K)
    L = gamma * float(np.linalg.eigvalsh(S).max())
    t_prev, y = 1.0, w.copy()
    for _ in range(400):
        grad = -(mu - gamma * (S @ y))
        w_new = _project_capped_simplex((y - grad / L)[None, :], cap)[0]
        if np.abs(w_new - w).max() < 1e-12:
            w = w_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev * t_prev))
        y = w_new + ((t_prev - 1.0) / t_new) * (w_new - w)
        w, t_prev = w_new, t_new
    return _project_capped_simplex(w[None, :], cap)[0]


def _project_capped_simplex(W, cap, iters=60):
    """Project each row of ``W`` onto {sum w = 1, 0 <= w <= cap} by bisection on the shift."""
    lo, hi = -W.max(axis=1), cap - W.min(axis=1)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = np.clip(W + mid[:, None], 0.0, cap).sum(axis=1)
        under = s < 1.0
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return np.clip(W + (0.5 * (lo + hi))[:, None], 0.0, cap)
''' + PORT_SIM

SPECS = [
    dict(
        index=51,
        family="portfolio",
        slug="capped-long-only-mean-variance",
        title="Capped Long-Only Mean-Variance Allocation",
        summary=(
            "The textbook Markowitz optimiser with the constraints a real book carries: "
            "long-only, fully invested and a hard cap on any single asset class.  Solved "
            "exactly with an accelerated projected-gradient method so the weights are "
            "feasible to machine precision, and compared against the equal-weighted book "
            "on identical asset shocks."
        ),
        math=r'''
Let $\mu \in \mathbb{R}^K$ be the annual expected returns of the $K = 8$ asset classes and
$\Sigma = b b^{\top} + D$ their one-factor covariance, with $b_k = \beta_k \sigma_F$ the
factor loadings and $D$ the diagonal of idiosyncratic variances.  With $h = 1/\text{ppy}$
the per-period moments are $h\mu$ and $h\Sigma$ and the optimisation is

$$ w^* = \arg\max_{w} \; w^{\top}\mu - \frac{\gamma}{2}\, w^{\top}\Sigma w
\quad\text{s.t.}\quad \sum_k w_k = 1, \qquad 0 \le w_k \le c, $$

with $\gamma$ the risk aversion and $c$ the position cap.  Because the constraint set is the
intersection of the simplex with the box $[0, c]^K$, the projection

$$ \Pi_C(v) = \arg\min_{w \in C} \|w - v\|_2^2 = \min\big(\max(v + \tau, 0), c\big), $$

where $\tau$ is the unique root of $\sum_k \min(\max(v_k + \tau, 0), c) = 1$, is available in
closed form up to a monotone scalar search.  The optimiser is FISTA: with step $1/L$,
$L = \gamma \lambda_{\max}(\Sigma)$,

$$ w^{(i+1)} = \Pi_C\!\left(y^{(i)} - \tfrac{1}{L}\big(\gamma\Sigma y^{(i)} - \mu\big)\right), \qquad
y^{(i+1)} = w^{(i+1)} + \tfrac{t_i - 1}{t_{i+1}}\big(w^{(i+1)} - w^{(i)}\big), $$

which converges at rate $O(1/i^2)$ and delivers a feasible, KKT-optimal book.  The
benchmark is the equal-weighted $w^{\text{EW}}_k = 1/K$ book on the *same* scenarios; its
Sharpe ratio is what the optimiser has to beat.
''',
        defaults=MV51_BASE,
        params_doc=MV51_DOC,
        code=MV51_CODE,
        imports="",
        weights="long_only",
        risk_test=True,
        sweep=("risk_aversion", [2.0, 4.0, 8.0, 12.0, 20.0]),
        extra_tests=r'''

def test_solution_satisfies_the_KKT_conditions() -> None:
    """At the optimum every asset's marginal utility is equal (inside the cap) or lower
    (at the cap) or higher (at zero); this is the exact first-order condition."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    mu, S = model._moments(params)
    gamma = float(params.risk_aversion)
    marginal = mu - gamma * (S @ w)
    inside = (w > 1e-9) & (w < params.max_weight - 1e-9)
    assert inside.any()
    assert np.ptp(marginal[inside]) < 1e-6
    assert np.all(marginal[w <= 1e-9] <= marginal[inside].max() + 1e-9)
    assert np.all(marginal[w >= params.max_weight - 1e-9] >= marginal[inside].min() - 1e-9)


def test_cap_is_respected_and_binds_when_it_should() -> None:
    """With a tight cap the most attractive assets sit exactly at the cap."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.13, "risk_aversion": 1.0})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w <= 0.13 + 1e-9)
    assert np.sum(np.isclose(w, 0.13, atol=1e-9)) >= 6


def test_higher_risk_aversion_lowers_the_equity_share() -> None:
    """More aversion rotates the book out of the highest-beta asset (DM equity)."""
    low = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "risk_aversion": 2.0}))
    high = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "risk_aversion": 20.0}))
    assert high[0] < low[0]
    assert high[-1] > low[-1]
''',
        notes=(
            "The universe is deliberately small and its parameters illustrative, so the "
            "result is a clean demonstration of the optimiser rather than a calibrated "
            "investment view.  The gap to the equal-weighted benchmark is the value of "
            "*using* the covariance and the caps: the equal-weighted book holds 12.5% in "
            "every asset regardless of its volatility or Sharpe ratio.  Natural extensions: "
            "transaction costs, a turnover penalty, a sector-neutral version, and "
            "estimation error (see the shrinkage models in this collection)."
        ),
    ),
]
