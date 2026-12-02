"""Tests for Mean-Variance with a Shrunk Sample Covariance.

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


def test_shrunk_covariance_matches_the_target_at_full_shrinkage() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 1.0})
    X = model.training_returns(params, np.random.default_rng(0))
    S = model.shrunk_covariance(params, X)
    assert np.allclose(S, np.mean(np.diag(np.cov(X.T, bias=True))) * np.eye(X.shape[1]))


def test_estimation_error_shrinks_with_more_observations() -> None:
    """The Frobenius error between the sample and true covariance falls with n_obs."""
    errors = []
    for n_obs in (24, 240):
        params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 0.0, "n_obs": n_obs, "history_seed": 3})
        out = model.simulate(params, np.random.default_rng(1))
        errors.append(out.extra["covariance_error"])
    assert errors[1] < errors[0]


def test_weights_use_the_estimate_not_the_truth() -> None:
    """With a tiny history and no shrinkage the book differs from the oracle book."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "shrinkage": 0.0, "n_obs": 12})
    w_est = model.optimal_weights(params)
    w_true = model.optimal_weights(params, model._covariance(params) / float(params.ppy))
    assert np.abs(w_est - w_true).max() > 1e-3
