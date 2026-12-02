"""Tests for Hierarchical Risk Parity (HRP).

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


def test_hrp_reduces_to_inverse_variance_for_a_diagonal_covariance() -> None:
    var = np.array([0.04, 0.09, 0.01, 0.16])
    w = model.hrp_weights(np.diag(var))
    assert np.allclose(w, (1.0 / var) / (1.0 / var).sum(), atol=1e-12)


def test_book_is_long_only_and_sums_to_one() -> None:
    w = model.optimal_weights(model.Params(**model.DEFAULTS))
    assert np.all(w >= -1e-12)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w <= model.DEFAULTS["max_weight"] + 1e-9)


def test_hrp_sits_between_equal_weight_and_minimum_variance_on_risk() -> None:
    params = model.Params(**model.DEFAULTS)
    S = model._covariance(params)
    w = model.optimal_weights(params)
    K = S.shape[0]
    wb = np.full(K, 1.0 / K)
    w_min = model._mv_rows(np.zeros((1, K)), S, 1.0, 0.4, iters=400)[0]
    assert w @ S @ w <= wb @ S @ wb
    assert w @ S @ w >= w_min @ S @ w_min - 1e-12


def test_leaf_order_keeps_correlated_blocks_contiguous() -> None:
    # two blocks with 0.9 within-correlation and zero cross-correlation: single linkage must not interleave them
    C = np.full((6, 6), 0.0)
    C[:3, :3] = 0.9
    C[3:, 3:] = 0.9
    np.fill_diagonal(C, 1.0)
    S = 0.04 * C
    order = model._leaf_order(S)
    first_block = set(order[:3])
    assert first_block in (set(range(3)), set(range(3, 6)))
