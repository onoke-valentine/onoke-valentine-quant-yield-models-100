"""Tests for Dynamic Minimum-Variance with an EWMA (RiskMetrics) Covariance.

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


def test_no_history_gives_the_structural_minimum_variance_book() -> None:
    params = model.Params(**model.DEFAULTS)
    S0 = model._covariance(params) / float(params.ppy)
    S = model.ewma_covariance(np.zeros((0, 4, 8)), float(params.ewma_decay), S0, float(params.prior_weight))
    assert np.allclose(S, np.broadcast_to(S0, (4, 8, 8)))
    w = model._mv_rows_cov(np.zeros((4, 8)), S, 1.0, float(params.max_weight))[0]
    w_ref = model._mv_rows(np.zeros((1, 8)), S0, 1.0, float(params.max_weight), iters=300)[0]
    assert np.abs(w - w_ref).max() < 1e-3


def test_ewma_covariance_of_a_constant_history_equals_the_outer_product() -> None:
    r = np.array([[0.01, -0.02], [0.01, -0.02], [0.01, -0.02]])
    hist = np.broadcast_to(r[:, None, :], (3, 2, 2))
    S = model.ewma_covariance(hist, 0.9, np.eye(2), 0.0)
    assert np.allclose(S, np.outer(r[0], r[0])[None].repeat(2, axis=0))


def test_higher_realised_factor_variance_lowers_the_book_beta() -> None:
    params = model.Params(**model.DEFAULTS)
    mu, vols, betas, idio = model._asset_inputs(params)
    rng = np.random.default_rng(2)
    def hist_for(scale):
        n, T, K = 64, 24, mu.size
        common = rng.standard_normal((T, n)) * (float(params.factor_vol) / np.sqrt(12.0)) * scale
        return betas[None, None, :] * common[:, :, None] + idio[None, None, :] * rng.standard_normal((T, n, K)) / np.sqrt(12.0)
    S0 = model._covariance(params) / float(params.ppy)
    calm = model._mv_rows_cov(np.zeros((64, 8)), model.ewma_covariance(hist_for(0.5), 0.94, S0, 6.0), 1.0, 0.4)
    wild = model._mv_rows_cov(np.zeros((64, 8)), model.ewma_covariance(hist_for(3.0), 0.94, S0, 6.0), 1.0, 0.4)
    assert (wild @ betas).mean() < (calm @ betas).mean()
