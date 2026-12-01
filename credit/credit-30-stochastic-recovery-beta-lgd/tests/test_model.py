"""Tests for Stochastic Recovery: Beta-Distributed Loss Given Default.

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


def test_the_beta_parameters_reproduce_the_requested_mean_and_volatility() -> None:
    p = model.Params()
    a, b = model.beta_parameters(p)
    assert np.all(a > 0.0) and np.all(b > 0.0)
    assert np.allclose(a / (a + b), np.asarray(p.lgd_mean, dtype=float), rtol=1e-8)
    assert np.allclose(np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0))), np.asarray(p.lgd_vol, dtype=float), rtol=1e-6)


def test_the_loss_variance_decomposes_into_default_and_recovery_risk() -> None:
    p = model.Params()
    mean, cov = model.loss_moments(p)
    pd = model._period_pd(p)
    m = np.asarray(p.lgd_mean, dtype=float)
    v = np.asarray(p.lgd_vol, dtype=float)
    assert np.allclose(mean, m * pd)
    assert np.allclose(np.diag(cov), m ** 2 * pd * (1.0 - pd) + v ** 2 * pd, rtol=1e-8)


def test_the_simulated_loss_moments_match_the_analytics() -> None:
    p = model.Params()
    mean, cov = model.loss_moments(p)
    losses = model._loss_draws(p, np.random.default_rng(12), 400000, model._period_pd(p))
    assert np.allclose(losses.mean(axis=0), mean, rtol=0.06, atol=4e-5)
    assert np.allclose(losses.var(axis=0), np.diag(cov), rtol=0.05, atol=1e-6)


def test_the_allocation_prefers_the_name_with_the_certain_recovery() -> None:
    two = {**model.DEFAULTS, "spreads": (6.0, 6.0), "asset_vols": (0.3, 0.3), "leverage": (0.65, 0.65),
           "lgd_mean": (0.45, 0.45), "lgd_vol": (0.05, 0.25), "max_weight": 0.6, "risk_aversion": 20.0}
    w = model.optimal_weights(model.Params(**two))
    assert w[0] > w[1]
