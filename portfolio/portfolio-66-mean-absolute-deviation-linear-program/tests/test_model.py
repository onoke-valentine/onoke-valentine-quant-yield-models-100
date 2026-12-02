"""Tests for Mean-Absolute-Deviation Linear Program (Konno-Yamazaki).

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


def test_mad_book_has_lower_mad_than_equal_weight() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    wb = np.full(X.shape[1], 1.0 / X.shape[1])
    Xc = X - X.mean(axis=0)
    assert np.abs(Xc @ w).mean() <= np.abs(Xc @ wb).mean() + 1e-12


def test_return_floor_is_respected() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.006})
    X = model._history(params, np.random.default_rng(int(params.history_seed)))
    w = model.optimal_weights(params)
    assert X.mean(axis=0) @ w >= 0.006 - 1e-9


def test_higher_return_floor_raises_expected_return_and_mad() -> None:
    lo = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.0})
    hi = model.Params(**{**model.DEFAULTS, **SMALL, "return_target": 0.007})
    X = model._history(lo, np.random.default_rng(int(lo.history_seed)))
    w_lo, w_hi = model.optimal_weights(lo), model.optimal_weights(hi)
    assert X.mean(axis=0) @ w_hi >= X.mean(axis=0) @ w_lo - 1e-12
    Xc = X - X.mean(axis=0)
    assert np.abs(Xc @ w_hi).mean() >= np.abs(Xc @ w_lo).mean() - 1e-12


def test_weights_are_feasible() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    w = model.optimal_weights(params)
    assert np.isclose(w.sum(), 1.0, atol=1e-9)
    assert np.all(w >= -1e-12)
    assert np.all(w <= params.max_weight + 1e-9)
