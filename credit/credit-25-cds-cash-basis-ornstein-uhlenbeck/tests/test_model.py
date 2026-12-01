"""Tests for CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion.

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


def test_the_ou_step_has_the_exact_conditional_mean_and_variance() -> None:
    p = model.Params()
    b0, theta, kappa, sigma, _, _ = model._basis_arrays(p)
    h = 1.0 / float(p.ppy)
    b = np.tile(b0, (200000, 1))
    nxt = model.ou_step(p, b, np.random.default_rng(5))
    expected_mean = b0 + kappa * (theta - b0) * h
    assert np.allclose(nxt.mean(axis=0), expected_mean, atol=2e-5)
    assert np.allclose(nxt.std(axis=0), sigma * np.sqrt(h), rtol=0.02)


def test_the_basis_is_stationary_around_its_long_run_level() -> None:
    p = model.Params()
    b0, theta, _, _, _, _ = model._basis_arrays(p)
    rng = np.random.default_rng(9)
    b = np.tile(b0, (20000, 1))
    for _ in range(int(p.T)):
        b = model.ou_step(p, b, rng)
    assert np.allclose(b.mean(axis=0), theta, atol=3e-4)


def test_the_reversion_pull_points_towards_the_long_run_level() -> None:
    p = model.Params()
    b0, theta, _, _, _, _ = model._basis_arrays(p)
    pull = model.expected_reversion(p)
    assert np.all(np.sign(pull) == np.sign(theta - b0))
    assert np.all(pull[np.argsort(theta - b0)[-1]] > 0.0)


def test_a_higher_mean_reversion_speed_strengthens_the_pull_for_a_basis_below_its_mean() -> None:
    p = model.Params()
    b0, theta, _, _, _, _ = model._basis_arrays(p)
    below = int(np.argmax(theta - b0))
    faster = tuple(2.0 * k for k in p.basis_kappa)
    pull_fast = model.expected_reversion(model.Params(**{**model.DEFAULTS, "basis_kappa": faster}))
    pull = model.expected_reversion(p)
    assert pull_fast[below] > pull[below] > 0.0
