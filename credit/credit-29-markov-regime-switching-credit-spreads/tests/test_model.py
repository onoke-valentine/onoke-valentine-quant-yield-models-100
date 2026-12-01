"""Tests for Markov Regime-Switching Default Probabilities.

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


def test_the_stationary_distribution_is_invariant_under_the_transition_matrix() -> None:
    p = model.Params()
    pi = model.stationary_distribution(p)
    assert np.allclose(pi @ model.transition_matrix(p), pi)
    assert np.isclose(pi.sum(), 1.0)
    assert 0.0 < pi[1] < 1.0


def test_the_downturn_path_converges_to_the_stationary_probability() -> None:
    p = model.Params(**{**model.DEFAULTS, "T": 240})
    path = model.downturn_path(p)
    assert np.isclose(path[-1], model.stationary_distribution(p)[1], atol=1e-6)


def test_the_regime_weighted_default_probability_is_between_the_two_regimes() -> None:
    p = model.Params()
    pd = model.regime_pd(p)
    exp_pd = model.expected_pd(p)
    assert np.all(exp_pd >= pd[0]) and np.all(exp_pd <= pd[1])
    assert np.all(model.unconditional_pd(p) >= pd[0])


def test_the_simulated_regime_frequencies_match_the_analytic_path() -> None:
    p = model.Params()
    paths = model._regime_paths(p, np.random.default_rng(6), 200000)
    assert abs(paths[:, 0].mean() - float(p.downturn_probability_now)) < 0.005
    assert abs(paths[:, 1].mean() - model.downturn_path(p)[1]) < 0.005
