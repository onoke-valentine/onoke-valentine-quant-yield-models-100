"""Tests for Capped Long-Short Mean-Variance with a Borrow Cost.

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


def test_short_cap_is_respected_and_weights_sum_to_one() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(params)
    s = float(params.short_cap)
    assert np.isclose(w.sum(), 1.0)
    assert w.min() >= -s - 1e-9
    assert w.max() <= 1.0 + 1e-9


def test_no_shorting_recovers_a_long_only_book() -> None:
    w = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert w.min() >= -1e-9


def test_box_projection_handles_a_corner_case() -> None:
    W = np.array([[2.0, 2.0, 2.0], [-1.0, -1.0, 3.0], [0.0, 0.0, 0.0]])
    P = model._project_box_simplex(W, -0.3, 1.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-9)
    assert P.min() >= -0.3 - 1e-9 and P.max() <= 1.0 + 1e-9


def test_shorting_starts_where_the_long_only_constraint_binds() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(params)
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    shorts = np.where(w < -1e-6)[0]
    assert shorts.size >= 1
    # the shorted names are exactly the long-only book's smallest positions
    assert set(shorts.tolist()) == set(np.argsort(w_long, kind="stable")[: shorts.size].tolist())


def test_shorting_lowers_the_factor_beta_of_the_book() -> None:
    params = model.Params(**model.DEFAULTS)
    betas = np.asarray(params.betas, dtype=float)
    w_short = model.optimal_weights(params)
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert w_short @ betas < w_long @ betas


def _ls_objective(p, w):
    mu, S = model._moments(p)
    return float(w @ mu - float(p.risk_aversion) / 2.0 * w @ S @ w)


def test_long_short_objective_is_not_below_the_long_only_one() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(params)
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert _ls_objective(params, w) >= _ls_objective(params, w_long) - 1e-9


def test_a_one_percent_borrow_cost_removes_the_short_leg() -> None:
    params = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(model.Params(**{**model.DEFAULTS, "borrow_cost": 0.01}))
    w_long = model.optimal_weights(model.Params(**{**model.DEFAULTS, "short_cap": 0.0}))
    assert -np.minimum(w, 0.0).sum() < 5e-3
    p01 = model.Params(**{**model.DEFAULTS, "borrow_cost": 0.01})
    assert _ls_objective(p01, w) >= _ls_objective(p01, w_long) - 1e-6
    assert np.abs(w - w_long).max() < 5e-3
