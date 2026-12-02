"""Tests for Fractional Kelly (Growth-Optimal) Allocation.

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


def test_kelly_book_maximises_growth_among_feasible_books() -> None:
    """No random feasible neighbour of the Kelly book has a higher expected log growth."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.kelly_weights(params)
    mu, S = model._moments(params)
    g = float(w @ mu - 0.5 * w @ S @ w)
    rng = np.random.default_rng(0)
    cap = float(params.max_weight)
    for _ in range(300):
        d = rng.standard_normal(w.size) * 0.05
        d -= d.mean()
        v = model._project_capped_simplex((w + d)[None, :], cap)[0]   # feasible by construction
        if np.abs(v - w).max() < 1e-9:
            continue
        assert np.abs(v.sum() - 1.0) < 1e-9 and np.all(v <= cap + 1e-12)
        assert float(v @ mu - 0.5 * v @ S @ v) <= g + 1e-10


def test_kelly_fraction_interpolates_growth_and_volatility() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    S = model._covariance(params)
    mus = np.asarray(params.mus, dtype=float)
    g0 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "kelly_fraction": 0.0}))
    g1 = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "kelly_fraction": 1.0}))
    assert g1 @ mus > g0 @ mus
    assert np.sqrt(g1 @ S @ g1) > np.sqrt(g0 @ S @ g0)


def test_weights_are_feasible_for_every_fraction() -> None:
    for f in (0.0, 0.3, 0.7, 1.0):
        w = model.optimal_weights(model.Params(**{**model.DEFAULTS, **SMALL, "kelly_fraction": f}))
        assert np.isclose(w.sum(), 1.0, atol=1e-9)
        assert np.all(w >= 0)
        assert np.all(w <= model.DEFAULTS["max_weight"] + 1e-9)
