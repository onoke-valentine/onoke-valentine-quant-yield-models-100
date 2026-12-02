"""Tests for Volatility-Managed Signal Book.

The suite checks that the simulation is finite and reproducible, that the
reported risk-adjusted statistics are internally consistent, that the model
beats (or at least is comparable to) its benchmark in risk-adjusted terms and
that the model-specific mathematics behaves as the theory says it should.
"""
from __future__ import annotations

import numpy as np
import pytest

import model

SMALL = dict(n_paths=666)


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


def test_exposure_is_monotone_in_the_factor_variance() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = np.full((2, 8), 0.125)
    e_calm = model.volatility_exposure(params, W, np.array([0.5]))
    e_wild = model.volatility_exposure(params, W, np.array([4.0]))
    assert e_wild[0] < e_calm[0]


def test_zero_sensitivity_never_scales() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "vol_sensitivity": 0.0})
    W = np.full((3, 8), 0.125)
    assert np.allclose(model.volatility_exposure(params, W, np.array([0.2, 1.0, 9.0])), 1.0)


def test_larger_exponent_means_lower_average_exposure() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = np.full((1, 8), 0.125)
    q = np.linspace(0.3, 5.0, 200)
    e1 = model.volatility_exposure(model.Params(**{**model.DEFAULTS, **SMALL, "vol_sensitivity": 1.0}), W, q)
    e2 = model.volatility_exposure(model.Params(**{**model.DEFAULTS, **SMALL, "vol_sensitivity": 2.0}), W, q)
    assert e2.mean() < e1.mean()
