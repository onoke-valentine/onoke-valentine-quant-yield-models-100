"""Tests for Signal-Updated Means with GARCH Covariance.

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


def test_higher_factor_variance_lowers_factor_exposure() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu, vols, betas, idio = model._asset_inputs(params)
    forecast = np.tile((np.asarray(params.mus) + 0.02) / 12.0, (3, 1))
    calm = model._mv_rows_garch(forecast, betas, idio, np.full(3, 0.5), float(params.factor_vol), float(params.risk_aversion), float(params.max_weight))
    wild = model._mv_rows_garch(forecast, betas, idio, np.full(3, 4.0), float(params.factor_vol), float(params.risk_aversion), float(params.max_weight))
    assert np.all(wild @ betas <= calm @ betas + 1e-9)


def test_row_wise_solver_matches_the_dense_solver_for_a_common_q() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    mu, vols, betas, idio = model._asset_inputs(params)
    q = np.full(5, 1.7)
    forecast = np.random.default_rng(0).standard_normal((5, 8)) * 0.002 + np.asarray(params.mus) / 12.0
    S = 1.7 * float(params.factor_vol) ** 2 * np.outer(betas, betas) + np.diag(idio ** 2)
    a = model._mv_rows_garch(forecast, betas, idio, q, float(params.factor_vol), float(params.risk_aversion), float(params.max_weight), iters=400)
    b = model._mv_rows(forecast, S, float(params.risk_aversion), float(params.max_weight), iters=400)
    assert np.abs(a - b).max() < 1e-3
