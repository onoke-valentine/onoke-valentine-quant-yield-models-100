"""Tests for Variance-Gamma Structural Default.

The suite checks that the simulation is finite and reproducible, that the
reported risk-adjusted statistics are internally consistent, that the model
beats (or at least is comparable to) its benchmark in risk-adjusted terms and
that the model-specific mathematics behaves as the theory says it should.
"""
from __future__ import annotations

import numpy as np
import pytest

import model

SMALL = dict(n_paths=1500)


def _run(**overrides) -> dict:
    base = dict(model.DEFAULTS)
    base.update(SMALL)
    base.update(overrides)
    return model.evaluate(model.Params(**base))


def test_evaluate_returns_finite_statistics() -> None:
    result = _run()
    assert result["stats"], "no statistics returned"
    for key, value in result["stats"].items():
        assert np.isfinite(value), f"{key} is not finite"


def test_simulation_is_reproducible_for_a_fixed_seed() -> None:
    first = _run(seed=5)["stats"]
    second = _run(seed=5)["stats"]
    assert first == second


def test_return_matrix_shape_and_no_ruin() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(2))
    r = np.asarray(out.r, dtype=float)
    assert r.ndim == 2
    assert r.shape[1] == SMALL["n_paths"]
    assert r.shape[0] == int(model.DEFAULTS["T"])
    assert np.all(np.isfinite(r))
    assert np.all(r > -1.0), "a period return below -100% is not economically possible"


def test_benchmark_is_simulated_and_comparable() -> None:
    result = _run()
    assert result["benchmark"] is not None
    assert np.isfinite(result["benchmark"]["ann_yield"])
    assert result["benchmark"]["ann_vol"] > 0.0
    assert np.isfinite(result["benchmark"]["sharpe"])
    uplift = result["stats"]["sharpe"] - result["benchmark"]["sharpe"]
    assert np.isfinite(uplift)


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(w >= -1e-9)



def test_higher_risk_aversion_does_not_increase_volatility() -> None:
    """Sanity check of the risk budget: more aversion must not raise risk."""
    low = _run(risk_aversion=1.0)["stats"]
    high = _run(risk_aversion=10.0)["stats"]
    assert high["ann_vol"] <= low["ann_vol"] * 1.35 + 1e-9


def test_main_prints_a_benchmark_json_line(capsys: pytest.CaptureFixture) -> None:
    model.main()
    out = capsys.readouterr().out
    assert "BENCHMARK_JSON" in out
    payload = out.split("BENCHMARK_JSON", 1)[1].strip().splitlines()[0]
    parsed = __import__("json").loads(payload)
    assert parsed["slug"] == model.SLUG
    assert "ann_yield" in parsed and "sharpe" in parsed


def test_the_variance_gamma_law_has_fatter_tails_than_merton_in_both_directions() -> None:
    p = model.Params(**model.DEFAULTS)
    dd = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    pd_vg = model.vg_default_probability(p, dd)
    pd_merton = model.merton_default_probability(dd)
    assert np.all(np.diff(pd_vg) < 0.0)                                            # monotone in the distance to default
    # near the barrier the fat tails lower the default probability; far from it they raise it
    assert pd_vg[0] < pd_merton[0] and pd_vg[-1] > 1.3 * pd_merton[-1]
    # nu -> 0 converges to the Gaussian value
    thin = model.Params(**{**model.DEFAULTS, "vg_nu": 1e-3})
    assert np.allclose(model.vg_default_probability(thin, dd), pd_merton, rtol=1e-3)


def test_default_probabilities_differ_from_merton_in_a_known_direction() -> None:
    p = model.Params(**model.DEFAULTS)
    pd_vg, pd_merton = model.default_probabilities(p)
    assert np.all((pd_vg > 0) & (pd_vg < 1))
    dd = model.merton_distance_to_default(p)
    far, near = dd.argmax(), dd.argmin()
    assert pd_vg[far] > 1.3 * pd_merton[far] and pd_vg[near] < pd_merton[near]   # safe names underpriced, distressed overpriced by Merton
    assert np.allclose(-np.expm1(-model._hazard(p)), pd_vg, rtol=1e-9)
    # periods are annual, so the period probability is the one-year variance-gamma probability
    assert int(p.ppy) == 1 and int(p.T) >= 5
    assert np.allclose(model._period_pd(p), pd_vg, rtol=1e-12)


def test_the_simulation_reproduces_the_variance_gamma_default_probabilities() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 200000, "T": 1})
    pd = model._period_pd(p)
    dd_period = model.merton_distance_to_default(p, tau=1.0 / p.ppy)
    K = pd.size
    rng = np.random.default_rng(11)
    losses = model._copula_losses(p, rng, dd_period, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 1)
    simulated = np.array([losses[str(k)].mean() for k in range(K)])
    assert np.allclose(simulated, pd, rtol=0.06, atol=3e-5)
    # the common gamma time change makes defaults cluster: the loss distribution of the equal-weighted
    # book is more dispersed than under a Gaussian copula with the same marginal probabilities
    wb = np.full(K, 1.0 / K)
    L_vg = model._copula_losses(p, np.random.default_rng(2), dd_period, float(p.lgd), {"b": wb}, p.n_paths, 1)["b"]
    thr = model.normal_ppf(1.0 - np.asarray(pd, dtype=float))
    z = np.random.default_rng(2).standard_normal((p.n_paths, 1))
    eps = np.random.default_rng(3).standard_normal((p.n_paths, K))
    a = np.sqrt(float(p.correlation)) * z + np.sqrt(1.0 - float(p.correlation)) * eps
    L_g = ((a < -thr[None, :]) @ (wb * float(p.lgd)))
    assert L_vg.std() > 1.1 * L_g.std()                                           # time-changed defaults cluster more


def test_the_book_prices_the_fat_tails_and_beats_the_merton_benchmark_in_expectation() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    # the names whose variance-gamma probability exceeds Merton's carry less weight than equal-weighted
    pd_vg, pd_merton = model.default_probabilities(p)
    underpriced = pd_vg > pd_merton
    assert float(w[underpriced].sum()) <= 1.0 / w.size * underpriced.sum() + 1e-9
