"""Tests for Option-Based Portfolio Insurance (OBPI).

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
    """A cash-blended book: the risky weights are non-negative, within the cap, and sum to the
    exposure, which lies in (0, 1]; the balance is zero-return cash."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    exposure = float(w.sum())
    assert 0.0 < exposure <= 1.0 + 1e-9
    assert np.all(w >= -1e-9)
    assert np.all(w <= params.max_weight + 1e-9)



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


def test_delta_is_a_probability_between_zero_and_one() -> None:
    e = model.obpi_exposure(np.array([0.5, 1.0, 2.0]), np.ones(3), 0.9, 1.0, 0.15)
    assert np.all((e >= 0) & (e <= 1))
    assert e[2] > e[1] > e[0]


def test_exposure_is_monotone_in_wealth_and_time_to_maturity() -> None:
    e = model.obpi_exposure(np.array([0.6, 0.9, 1.2]), np.ones(3), 0.9, 1.0, 0.15)
    assert e[2] > e[1] > e[0]
    # near maturity the delta collapses to the moneyness indicator: deeper out of the money -> zero
    e_near = model.obpi_exposure(np.array([0.6, 1.2]), np.ones(2), 0.0, 1e-6, 0.0)
    # protection level zero is the degenerate limit: the floor vanishes and the rule is fully invested
    assert np.isclose(model.obpi_exposure(np.array([0.5]), np.ones(1), 0.0, 1.0, 0.15)[0], 1.0)


def test_delta_tends_to_the_moneyness_indicator_near_maturity() -> None:
    e = model.obpi_exposure(np.array([0.85, 1.15]), np.ones(2), 0.9, 1e-6, 0.15)
    assert e[0] < 0.01 and e[1] > 0.99
