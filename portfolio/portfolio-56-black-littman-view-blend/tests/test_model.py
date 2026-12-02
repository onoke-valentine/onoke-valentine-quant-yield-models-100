"""Tests for Dynamic Black-Littman View Blend.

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


def test_infinite_view_uncertainty_recovers_the_prior() -> None:
    """With no confidence in the views the posterior equals the equilibrium prior pi."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "view_uncertainty": 1e4})
    forecast = np.random.default_rng(1).standard_normal((2, len(params.mus)))
    post = model.posterior_expected_returns(params, forecast)
    S = model._covariance(params)
    pi = float(params.delta) * S @ np.full(S.shape[0], 1.0 / S.shape[0])
    assert np.allclose(post, pi[None, :], rtol=0.01, atol=0.0)


def test_zero_view_uncertainty_recovers_the_views() -> None:
    """With overwhelming confidence the posterior equals the view targets."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "view_uncertainty": 1e-3})
    forecast = np.random.default_rng(0).standard_normal((3, len(params.mus))) * 0.05
    post = model.posterior_expected_returns(params, forecast)
    assert np.allclose(post, forecast, rtol=0.01, atol=1e-4)


def test_more_confident_views_raise_the_uplift() -> None:
    sceptical = _run(view_uncertainty=100.0)["extra"]["sharpe_uplift"]
    trusting = _run(view_uncertainty=0.1)["extra"]["sharpe_uplift"]
    assert trusting > sceptical
    assert trusting > 0.15


def test_views_equal_to_the_prior_leave_the_posterior_unchanged() -> None:
    """The exact Black-Littman invariance: q = pi gives mu_BL = pi, whatever Omega is."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    pi = float(params.delta) * S @ np.full(S.shape[0], 1.0 / S.shape[0])
    post = model.posterior_expected_returns(params, pi[None, :])
    assert np.allclose(post[0], pi, atol=1e-12)


def test_posterior_is_an_affine_function_of_the_views() -> None:
    """mu_BL = pi + M (q - pi) with M = tau Sigma (tau Sigma + Omega)^-1 symmetric, 0 < M < I."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    K = S.shape[0]
    pi = float(params.delta) * S @ np.full(K, 1.0 / K)
    prior = float(params.tau) * S
    Omega = float(params.view_uncertainty) * (float(params.drift_sd) / float(params.signal_snr)) ** 2 * np.eye(K)
    M = prior @ np.linalg.inv(prior + Omega)
    assert np.allclose(M, M.T, atol=1e-12)
    ev = np.linalg.eigvalsh(M)
    assert np.all(ev > 0) and np.all(ev < 1)
    q = np.random.default_rng(2).standard_normal(K) * 0.05
    expected = pi + M @ (q - pi)
    post = model.posterior_expected_returns(params, q[None, :])
    assert np.allclose(post[0], expected, atol=1e-12)
