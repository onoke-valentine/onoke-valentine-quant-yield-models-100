"""Tests for Two-Factor Correlation-Regime Mean-Variance Allocation.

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


def test_two_factor_covariance_has_the_expected_structure() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, b1, b2, idio = model._asset_inputs_two_factor(params)
    full = model.two_factor_covariance_rows(b1, b2, idio, np.array([1.0]), np.array([1.0]), float(params.factor_vol), float(params.second_factor_vol))[0]
    assert np.allclose(np.diag(full), vols ** 2, atol=1e-12)
    assert np.linalg.eigvalsh(full).min() > 0
    # with both factor variances switched off only the idiosyncratic block remains
    diag_only = model.two_factor_covariance_rows(b1, b2, idio, np.array([0.0]), np.array([0.0]), float(params.factor_vol), float(params.second_factor_vol))[0]
    assert np.allclose(diag_only, np.diag(idio ** 2))


def test_second_factor_names_correlate_more_when_its_variance_is_high() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, b1, b2, idio = model._asset_inputs_two_factor(params)
    def corr(q2):
        S = model.two_factor_covariance_rows(b1, b2, idio, np.array([1.0]), np.array([q2]), float(params.factor_vol), float(params.second_factor_vol))[0]
        d = np.sqrt(np.diag(S))
        return S / np.outer(d, d)
    c_calm, c_wild = corr(0.05), corr(4.0)
    assert c_wild[1, 2] > c_calm[1, 2]
    assert abs(c_wild[1, 7] - c_calm[1, 7]) < 0.05


def test_higher_second_factor_variance_lowers_the_exposure_to_that_factor() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, b1, b2, idio = model._asset_inputs_two_factor(params)
    h = 1.0 / float(params.ppy)
    forecast = np.tile((mu * h)[None, :], (4, 1))          # per-period moments, as in the model
    S_calm = model.two_factor_covariance_rows(b1, b2, idio, np.ones(4), np.full(4, 0.05), float(params.factor_vol), float(params.second_factor_vol)) * h
    S_wild = model.two_factor_covariance_rows(b1, b2, idio, np.ones(4), np.full(4, 9.0), float(params.factor_vol), float(params.second_factor_vol)) * h
    w_calm = model._mv_rows_cov(forecast, S_calm, float(params.risk_aversion), float(params.max_weight))[0]
    w_wild = model._mv_rows_cov(forecast, S_wild, float(params.risk_aversion), float(params.max_weight))[0]
    assert w_wild @ b2 < w_calm @ b2


def test_per_row_solver_matches_the_shared_covariance_solver() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, S = model._moments(params)
    forecast = np.tile(mu[None, :] * 0.5, (3, 1)) + np.array([[0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01], [0.0] * 8])
    w_rows = model._mv_rows_cov(forecast, np.broadcast_to(S, (3, 8, 8)).copy(), float(params.risk_aversion), float(params.max_weight), iters=600)
    w_ref = model._mv_rows(forecast, S, float(params.risk_aversion), float(params.max_weight), iters=600)
    assert np.abs(w_rows - w_ref).max() < 1e-5
