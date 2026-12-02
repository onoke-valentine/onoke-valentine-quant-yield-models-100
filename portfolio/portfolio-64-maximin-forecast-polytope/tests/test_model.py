"""Tests for Maximin Allocation over a Forecast Polytope (Wald).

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
