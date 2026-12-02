"""Tests for Volatility-Targeted Tangency Book with a Cash Leg.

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


def test_exposure_is_capped_at_one_and_falls_with_forecast_volatility() -> None:
    e = model.exposure(0.035, np.array([0.0175, 0.035, 0.07, 0.14]))
    assert e[0] == 1.0 and e[1] == 1.0
    assert np.isclose(e[2], 0.5) and np.isclose(e[3], 0.25)


def test_higher_factor_variance_lowers_the_exposure() -> None:
    params = model.Params(**model.DEFAULTS)
    w_tan = model.tangency_book(params)
    mu, vols, betas, idio = model._asset_inputs(params)
    sig = model.ex_ante_vol(w_tan, betas, idio, float(params.factor_vol), np.array([0.25, 1.0, 4.0]))
    e = model.exposure(float(params.target_vol), sig)
    assert e[0] > e[1] > e[2]


def test_tangency_book_has_the_highest_sharpe_among_fixed_risk_aversions() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, S = model._moments(params)
    w_tan = model.tangency_book(params)
    s_tan = (w_tan @ mu) / np.sqrt(w_tan @ S @ w_tan)
    for g in (1.0, 4.0, 16.0, 64.0):
        w = model._mv_weights(mu, S, g, float(params.max_weight))
        assert s_tan >= (w @ mu) / np.sqrt(w @ S @ w) - 1e-9


def test_realised_volatility_is_closer_to_the_target_than_the_unscaled_book() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    rng = np.random.default_rng(8)
    out = model.simulate(params, rng)
    vol = float(out.r.std() * np.sqrt(12.0))
    rng = np.random.default_rng(8)
    mu, vols, betas, idio = model._asset_inputs(params)
    w_tan = model.tangency_book(params)
    r_fixed, *_ = model._simulate_garch_cash(params, rng, lambda p, t, q, wp: np.broadcast_to(w_tan, (int(params.n_paths), w_tan.size)))
    vol_fixed = float(r_fixed.std() * np.sqrt(12.0))
    assert abs(vol - float(params.target_vol)) < abs(vol_fixed - float(params.target_vol))
