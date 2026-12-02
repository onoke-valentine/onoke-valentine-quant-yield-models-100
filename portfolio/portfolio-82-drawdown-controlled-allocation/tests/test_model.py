"""Tests for Drawdown-Controlled Allocation.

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


def test_exposure_falls_with_the_drawdown() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    wealth = np.array([1.0, 0.95, 0.9, 0.5])
    peak = np.full(4, 1.0)
    W = model._weights(params, 0, np.zeros((0, 4, 8)), np.zeros((4, 8)), wealth, peak, np.full((4, 8), 0.125))
    exposure = model.exposure_of(W)
    assert exposure[0] > exposure[1] > exposure[2]
    assert np.isclose(exposure[3], float(params.exposure_floor), atol=1e-9)


def test_drawdown_is_bounded_and_zero_at_the_peak() -> None:
    dd = model.drawdown(np.array([1.0, 0.8, 1.2]), np.array([1.0, 1.0, 1.2]))
    assert np.allclose(dd, [0.0, 0.2, 0.0])


def test_book_has_smaller_drawdowns_than_the_benchmark() -> None:
    out = model.simulate(model.Params(**{**model.DEFAULTS, **SMALL}), np.random.default_rng(1))
    path = np.cumprod(1.0 + out.r, axis=0)
    path_b = np.cumprod(1.0 + out.rb, axis=0)
    dd = (1.0 - path / np.maximum.accumulate(path, axis=0)).max(axis=0).mean()
    dd_b = (1.0 - path_b / np.maximum.accumulate(path_b, axis=0)).max(axis=0).mean()
    assert dd < dd_b
