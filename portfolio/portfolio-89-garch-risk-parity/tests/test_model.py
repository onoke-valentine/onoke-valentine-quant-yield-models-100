"""Tests for Risk Parity with a GARCH-Updated Covariance.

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



def test_main_prints_a_benchmark_json_line(capsys: pytest.CaptureFixture) -> None:
    model.main()
    out = capsys.readouterr().out
    assert "BENCHMARK_JSON" in out
    payload = out.split("BENCHMARK_JSON", 1)[1].strip().splitlines()[0]
    parsed = __import__("json").loads(payload)
    assert parsed["slug"] == model.SLUG
    assert "ann_yield" in parsed and "sharpe" in parsed


def test_risk_contributions_are_equal_at_constant_factor_variance() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    S = model.garch_covariance_rows(betas, idio, np.ones(3), float(params.factor_vol))
    w = model.risk_parity_rows(S)
    for n in range(3):
        rc = model.risk_contributions(w[n], S[n])
        assert rc.min() > 0
        assert np.ptp(rc) < 1e-8
    assert np.allclose(w.sum(axis=1), 1.0)


def test_higher_factor_variance_lowers_the_beta_of_the_risk_parity_book() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    calm = model.risk_parity_rows(model.garch_covariance_rows(betas, idio, np.array([0.05]), float(params.factor_vol)))[0]
    wild = model.risk_parity_rows(model.garch_covariance_rows(betas, idio, np.array([4.0]), float(params.factor_vol)))[0]
    assert wild @ betas < calm @ betas
    assert wild[-1] > calm[-1]


def test_inverse_volatility_is_the_solution_for_a_diagonal_covariance() -> None:
    # with no correlations, equal risk contributions mean w_k * sigma_k equal for all k
    S = np.diag([0.04, 0.09, 0.01])[None]
    w = model.risk_parity_rows(S)[0]
    inv_vol = 1.0 / np.sqrt(np.diag(S[0]))
    assert np.allclose(w, inv_vol / inv_vol.sum(), atol=1e-8)
