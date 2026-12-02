"""Portfolio Optimization — model 71 (signal-filtered mean-variance rebalancing)."""
from __future__ import annotations

from _common import (
    BASE, BASE_DOC, PORTFOLIO, PORTFOLIO_DOC, PORT_CORE, PORT_PROJECT, PORT_MV_ROWS,
    PORT_DYNAMIC_SIM,
)

S71_BASE = {
    **BASE,
    **PORTFOLIO,
    "n_paths": 2000,
    "T": 36,
    "drift_persistence": 0.90,
    "drift_sd": 0.04,
    "signal_snr": 1.5,
    "risk_aversion": 8.0,
    "max_weight": 0.40,
}
S71_DOC = {
    **BASE_DOC,
    **{k: PORTFOLIO_DOC[k] for k in ("mus", "vols", "betas", "factor_vol", "risk_aversion", "max_weight")},
    "drift_persistence": "AR(1) persistence of the latent deviation of each asset's expected return from its long-run value.",
    "drift_sd": "Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal).",
    "signal_snr": "Signal-to-noise ratio of the observable predictor: higher = the model sees the latent drift more clearly.",
}

S71_CODE = PORT_CORE + PORT_PROJECT + PORT_MV_ROWS + PORT_DYNAMIC_SIM + r'''
def _weights(p, t, hist, signal, w_prev):
    """Re-optimise the book on the current signal every period.

    The model's forecast of the per-period expected return is the long-run capital
    market assumption plus the observed signal, mu_t = mus + s_t; the covariance is the
    known one-factor matrix.  The book is the capped long-only mean-variance solution for
    that forecast, solved simultaneously for all scenario rows.
    """
    mu = np.asarray(p.mus, dtype=float)[None, :] + signal
    S = _covariance(p) / float(p.ppy)
    return _mv_rows(mu / float(p.ppy), S, float(p.risk_aversion), float(p.max_weight))


def simulate(p, rng):
    """Dynamic signal-filtered mean-variance strategy versus the equal-weighted book."""
    r, rb, w = _simulate_dynamic(p, rng, _weights)
    mu, *_ = _asset_inputs(p)
    return _dynamic_outcome(
        p, r, rb, w[-1] if w.ndim == 2 else w,
        {"expected_return": float((w if w.ndim == 1 else w.mean(axis=0)) @ mu)},
    )
'''

SPECS = [
    dict(
        index=71,
        family="portfolio",
        slug="signal-filtered-mean-variance-rebalancing",
        title="Signal-Filtered Mean-Variance Rebalancing",
        summary=(
            "A monthly-rebalanced mean-variance book whose expected-return forecasts are "
            "the long-run capital-market assumptions tilted by an observable predictor of "
            "a persistent, latent drift in each asset's expected return.  The equal-weighted "
            "benchmark cannot react to the predictor; the model can, and the Sharpe uplift "
            "grows with the predictor's signal-to-noise ratio."
        ),
        math=r'''
Each asset's annual expected return is $\mu_k + x_{t,k}$ where the latent deviation follows
the stationary AR(1)

$$ x_{t} = \phi\, x_{t-1} + \sqrt{1-\phi^{2}}\;\sigma_x\,\varepsilon_t, \qquad \varepsilon_t \sim N(0, I_K), $$

so that $x_t$ has cross-sectional standard deviation $\sigma_x$ and autocorrelation $\phi$.
Before period $t$'s shock is realised the model observes the predictor

$$ s_t = x_t + \frac{\sigma_x}{\mathrm{snr}}\,\eta_t, \qquad \eta_t \sim N(0, I_K), $$

and forms the forecast $\hat\mu_t = \mu + s_t$.  With $h = 1/\text{ppy}$ and the known
one-factor covariance $\Sigma$, the book is re-solved every period,

$$ w_t = \arg\max_{w}\; h\,w^{\top}\hat\mu_t - \frac{\gamma}{2}\,h\,w^{\top}\Sigma w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c, $$

using the accelerated projected-gradient method on all scenario rows at once.  The
realised return is $r_{t} = \sum_k w_{t,k}\big(h(\mu_k + x_{t,k}) + \varepsilon_{t,k}\big)$,
and the benchmark is the equal-weighted book on the *same* $x_t$ and shocks.  Because the
predictor error is independent of the realised shock, the model's edge is a pure
forecasting edge: the larger $\mathrm{snr}$, the closer $w_t$ is to the book that would
have been optimal with $x_t$ known.
''',
        defaults=S71_BASE,
        params_doc=S71_DOC,
        code=S71_CODE,
        imports="",
        weights="long_only",
        risk_test=True,
        sweep=("signal_snr", [0.5, 1.0, 1.5, 2.0, 3.0]),
        extra_tests=r'''

def test_edge_grows_with_the_signal_quality() -> None:
    """A clearer predictor must not reduce the Sharpe uplift over the benchmark."""
    weak = _run(signal_snr=0.25)["extra"]["sharpe_uplift"]
    strong = _run(signal_snr=4.0)["extra"]["sharpe_uplift"]
    assert strong > weak
    assert strong > 0.05


def test_book_tilts_towards_the_assets_with_the_best_signal() -> None:
    """Given a synthetic signal, the solver must overweight the highest-signal assets."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    signal = np.zeros((5, len(params.mus)))
    signal[:, 0] = 0.10
    signal[:, -1] = -0.10
    W = model._weights(params, 0, np.zeros((0, 5, len(params.mus))), signal, np.full((5, len(params.mus)), 1.0 / len(params.mus)))
    assert W.shape == signal.shape
    assert np.all(W[:, 0] > W[:, -1])
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-6)


def test_drift_process_is_stationary_and_persistent() -> None:
    """The latent AR(1) deviation must have unit-free variance sigma_x^2 and lag-1 autocorrelation phi."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    rng = np.random.default_rng(3)
    phi, sd = float(params.drift_persistence), float(params.drift_sd)
    x = np.zeros((SMALL["n_paths"], len(params.mus)))
    xs = []
    for _ in range(200):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * sd * rng.standard_normal(x.shape)
        xs.append(x.copy())
    xs = np.array(xs)
    long_run = xs[100:].std()
    assert abs(long_run / sd - 1.0) < 0.05
    lag1 = np.mean([np.corrcoef(xs[t].ravel(), xs[t + 1].ravel())[0, 1] for t in range(100, 199)])
    assert abs(lag1 - phi) < 0.05
''',
        notes=(
            "The predictor is deliberately abstract (it could be a valuation ratio, a carry "
            "measure or a nowcast); what matters is that it carries information about a slow "
            "drift the benchmark ignores.  With no estimation error in the covariance, the "
            "edge is entirely the forecasting edge, which is why it is monotone in the "
            "signal-to-noise ratio.  Extensions: estimating Sigma as well, adding "
            "transaction costs, and letting the drift be correlated across assets."
        ),
    ),
]
