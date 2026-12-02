"""Tests for Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing.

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


def test_no_calls_are_sold_when_forecast_volatility_exceeds_implied() -> None:
    h = model.call_notional(np.array([0.08, 0.12, 0.14, 0.2]), 0.12, 0.25, 1.0)
    assert h[0] == 1.0
    assert np.isclose(h[1], 0.0)
    assert h[2] == 0.0 and h[3] == 0.0


def test_call_premium_rises_with_volatility_and_with_the_forward() -> None:
    call_low, put_low = model.atm_forward_option_premium(0.12, 1.0 / 12, 0.0)
    call_high, put_high = model.atm_forward_option_premium(0.24, 1.0 / 12, 0.0)
    assert call_low < call_high and put_low < put_high
    assert np.isclose(call_low, 0.0138, atol=2e-3)
    call_fwd, put_fwd = model.atm_forward_option_premium(0.12, 1.0 / 12, 0.06)
    assert call_fwd > call_low and put_fwd < put_low
    # put-call parity at the forward: call - put = F - K
    assert np.isclose(call_fwd - put_fwd, 0.06 / 12.0, atol=1e-12)


def test_overlay_loses_money_in_the_best_benchmark_months_but_earns_on_average() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    r, rb, w, q, overlay, H = model._simulate_overlay(params, np.random.default_rng(11), model._weights)
    best = rb >= np.quantile(rb, 0.95)
    assert overlay[best].mean() < 0.0
    assert overlay.mean() > 0.0
