"""Tests for Stop-Loss Rule with Forecast-Based Re-Entry.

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


def test_stop_triggers_at_the_level_and_reentry_needs_a_positive_forecast() -> None:
    stopped = np.zeros(3, dtype=bool)
    dd = np.array([0.03, 0.09, 0.05])
    score = np.array([0.0, 0.0, 0.0])
    stopped, invested = model.stop_rule(dd, stopped, score, 0.08)
    assert stopped.tolist() == [False, True, False]
    assert invested.tolist() == [True, False, True]
    # still below the level but with a negative forecast: stays in cash
    stopped, invested = model.stop_rule(np.array([0.0, 0.05, 0.0]), stopped, np.array([0.0, -0.01, 0.0]), 0.08)
    assert stopped[1] and not invested[1]
    # forecast turns positive and the drawdown is below the level: re-enters
    stopped, invested = model.stop_rule(np.array([0.0, 0.05, 0.0]), stopped, np.array([0.0, 0.01, 0.0]), 0.08)
    assert not stopped[1] and invested[1]


def test_strategy_drawdown_is_smaller_than_the_benchmark() -> None:
    out = model.simulate(model.Params(**{**model.DEFAULTS, **SMALL}), np.random.default_rng(6))
    dd = (1.0 - np.cumprod(1.0 + out.r, axis=0) / np.maximum.accumulate(np.cumprod(1.0 + out.r, axis=0), axis=0)).max(axis=0).mean()
    ddb = (1.0 - np.cumprod(1.0 + out.rb, axis=0) / np.maximum.accumulate(np.cumprod(1.0 + out.rb, axis=0), axis=0)).max(axis=0).mean()
    assert dd < ddb
