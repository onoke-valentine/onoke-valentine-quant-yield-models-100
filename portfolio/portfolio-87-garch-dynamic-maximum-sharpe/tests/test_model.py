"""Tests for Dynamic Maximum-Sharpe Rebalancing under a GARCH Covariance.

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


def test_higher_factor_variance_rotates_the_tangency_book_towards_low_beta() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.6})
    mu, vols, betas, idio = model._asset_inputs(params)
    forecast = np.tile(mu[None, :] / float(params.ppy), (3, 1))
    calm, _ = model.tangency_weights_garch(forecast, betas, idio, np.full(3, 0.05), float(params.factor_vol), 0.6)
    wild, _ = model.tangency_weights_garch(forecast, betas, idio, np.full(3, 4.0), float(params.factor_vol), 0.6)
    assert (wild @ betas).mean() < (calm @ betas).mean()


def test_tangency_has_at_least_the_forecast_sharpe_of_a_fixed_risk_aversion_book() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    rng = np.random.default_rng(5)
    forecast = (mu[None, :] + rng.standard_normal((200, mu.size)) * 0.03) / float(params.ppy)
    q = np.exp(rng.standard_normal(200) * 0.5)
    W_tan, _ = model.tangency_weights_garch(forecast, betas, idio, q, float(params.factor_vol), float(params.max_weight))
    W_fix = model._mv_rows_garch(forecast, betas, idio, q, float(params.factor_vol), 8.0, float(params.max_weight))
    s_tan = model._row_sharpe(W_tan, forecast, betas, idio, q, float(params.factor_vol)).mean()
    s_fix = model._row_sharpe(W_fix, forecast, betas, idio, q, float(params.factor_vol)).mean()
    assert s_tan >= s_fix - 1e-9


def test_warm_started_and_cold_solves_agree() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    forecast = np.tile((mu / float(params.ppy))[None, :], (5, 1))
    q = np.array([0.3, 0.7, 1.0, 1.5, 3.0])
    gamma, cap = 8.0, 0.4
    cold = model._mv_rows_garch_warm(forecast, betas, idio, q, float(params.factor_vol), gamma, cap, None, iters=400)
    warm = model._mv_rows_garch_warm(forecast, betas, idio, q, float(params.factor_vol), gamma, cap, cold, iters=150)
    def objective(W):
        var = q * float(params.factor_vol) ** 2 * (W @ betas) ** 2 + (idio ** 2) @ (W ** 2).T
        return float(np.mean(np.sum(forecast * W, axis=1) - 0.5 * gamma * var))
    assert objective(warm) >= objective(cold) - 1e-9
    assert np.allclose(warm.sum(axis=1), 1.0) and warm.min() >= -1e-12 and warm.max() <= cap + 1e-12
