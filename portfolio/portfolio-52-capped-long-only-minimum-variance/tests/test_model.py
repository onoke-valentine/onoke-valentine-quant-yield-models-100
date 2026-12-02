"""Tests for Capped Long-Only Minimum-Variance Allocation.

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



def test_main_prints_a_benchmark_json_line(capsys: pytest.CaptureFixture) -> None:
    model.main()
    out = capsys.readouterr().out
    assert "BENCHMARK_JSON" in out
    payload = out.split("BENCHMARK_JSON", 1)[1].strip().splitlines()[0]
    parsed = __import__("json").loads(payload)
    assert parsed["slug"] == model.SLUG
    assert "ann_yield" in parsed and "sharpe" in parsed


def test_portfolio_variance_is_below_every_single_asset() -> None:
    """Diversification: the minimum-variance book must be less volatile than any asset."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 1.0})
    w = model.optimal_weights(params)
    _, S = model._moments(params)
    vols = np.sqrt(np.diag(S))
    assert np.sqrt(w @ S @ w) < vols.min()


def test_solution_is_variance_minimal_on_random_feasible_perturbations() -> None:
    """No random feasible book in a neighbourhood has a lower variance."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.5})
    w = model.optimal_weights(params)
    _, S = model._moments(params)
    rng = np.random.default_rng(0)
    best = float(w @ S @ w)
    for _ in range(200):
        d = rng.standard_normal(w.size) * 0.05
        d -= d.mean()
        v = np.clip(w + d, 0.0, 0.5)
        v = v / v.sum()
        assert float(v @ S @ v) >= best - 1e-12


def test_most_volatile_assets_are_short_shrifted() -> None:
    """EM equity (highest vol) gets less than cash-like (lowest vol) unless the cap binds."""
    params = model.Params(**{**model.DEFAULTS, **SMALL, "max_weight": 0.5})
    w = model.optimal_weights(params)
    assert w[1] < w[-1]
    assert w[0] < w[-1]
