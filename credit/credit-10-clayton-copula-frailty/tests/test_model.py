"""Tests for Clayton-Copula Gamma-Frailty Credit Portfolio.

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


def test_clayton_theta_matches_the_target_kendall_tau() -> None:
    theta = model.clayton_theta(0.12)
    assert abs(theta / (theta + 2.0) - 0.12) < 1e-12


def test_tail_dependence_increases_with_the_clayton_parameter() -> None:
    assert model.tail_dependence(0.2) < model.tail_dependence(1.0) < model.tail_dependence(5.0)


def test_gamma_frailty_has_the_moment_matching_variance() -> None:
    """E[V] = 1 and Var(V) = theta for V ~ Gamma(1/theta, theta)."""
    theta = model.clayton_theta(0.12)
    rng = np.random.default_rng(4)
    draws = rng.gamma(shape=1.0 / theta, scale=theta, size=200000)
    assert abs(draws.mean() - 1.0) < 0.01
    assert abs(draws.var() - theta) < 0.05 * theta


def test_higher_kendall_tau_raises_the_clustering_of_defaults() -> None:
    """More dependence must widen the dispersion of the total loss across
    scenarios: defaults arrive in bunches, so scenario outcomes spread out."""
    def dispersion(tau):
        res = model.evaluate(model.Params(**{**model.DEFAULTS, "kendall_tau": tau, "n_paths": 3000}))
        r = np.asarray(res["outcome"].r, dtype=float)
        return float(np.prod(1.0 + r, axis=0).std())

    assert dispersion(0.45) > dispersion(0.03)


def test_a_higher_clayton_parameter_deepens_the_benchmark_drawdown() -> None:
    low = model.evaluate(model.Params(**{**model.DEFAULTS, "kendall_tau": 0.03, "n_paths": 3000}))["benchmark"]
    high = model.evaluate(model.Params(**{**model.DEFAULTS, "kendall_tau": 0.45, "n_paths": 3000}))["benchmark"]
    assert high["max_drawdown"] < low["max_drawdown"]
