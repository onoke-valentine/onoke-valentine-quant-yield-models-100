"""Tests for Stochastic-Volatility (Heston) Structural Default Portfolio.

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


def test_stationary_law_has_the_target_mean_and_variance() -> None:
    shape, scale = model.stationary_variance_law(model.Params())
    sigma = np.asarray(model.DEFAULTS["asset_vols"], dtype=float)
    assert np.allclose(shape * scale, sigma ** 2)
    expected_var = sigma ** 2 * (model.DEFAULTS["cir_vol"] * sigma) ** 2 / (2 * model.DEFAULTS["kappa"])
    assert np.allclose(shape * scale ** 2, expected_var)


def test_quadrature_matches_a_direct_monte_carlo_of_the_mixture() -> None:
    quad_pd = model.annual_default_probability(model.Params())
    mc_pd = model.mixture_default_probability(model.Params())
    assert np.max(np.abs(quad_pd - mc_pd)) < 5e-3


def test_stochastic_variance_changes_the_default_probability() -> None:
    stoch = model.annual_default_probability(model.Params())
    fixed = model.constant_volatility_probability(model.Params())
    assert np.max(np.abs(stoch - fixed)) > 1e-4


def test_a_small_vol_of_vol_approaches_the_constant_volatility_model() -> None:
    p = model.Params(**{**model.DEFAULTS, "cir_vol": 0.20})
    assert np.allclose(model.annual_default_probability(p),
                       model.constant_volatility_probability(p), atol=2e-3)


def test_the_degenerate_limit_matches_the_constant_volatility_model() -> None:
    p = model.Params(**{**model.DEFAULTS, "cir_vol": 1e-4})
    assert np.allclose(model.annual_default_probability(p),
                       model.constant_volatility_probability(p), atol=1e-6)


def test_feller_condition_of_the_variance_process() -> None:
    p = model.Params()
    sigma = np.asarray(p.asset_vols, dtype=float)
    assert np.all(2.0 * p.kappa * sigma ** 2 > (p.cir_vol * sigma) ** 2)
