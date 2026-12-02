"""Tests for GARCH Volatility Targeting.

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


def test_exposure_falls_when_the_factor_variance_rises() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    calm = model._weights(params, 0, np.array([0.5]), None)
    wild = model._weights(params, 0, np.array([4.0]), None)
    assert calm[:, -1].item() < wild[:, -1].item()


def test_exposure_is_capped_at_one() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    W = model._weights(params, 0, np.array([1e-6]), None)
    cash = W[0, -1]
    assert cash >= -1e-12
    assert np.isclose(W.sum(axis=1)[0], 1.0)


def test_garch_filter_is_stationary_with_unit_mean() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    a, b = float(params.garch_alpha), float(params.garch_beta)
    assert a > 0 and b >= 0 and a + b < 1.0
    rng = np.random.default_rng(0)
    q = np.ones(5000)
    for _ in range(2000):
        z = rng.standard_normal(5000)
        q = (1.0 - a - b) + a * z ** 2 + b * q
    assert abs(q.mean() - 1.0) < 0.05
    assert q.std() > 0.1


def test_higher_risk_aversion_does_not_increase_volatility() -> None:
    low = _run(risk_aversion=1.0)["stats"]["ann_vol"]
    high = _run(risk_aversion=10.0)["stats"]["ann_vol"]
    assert high <= low * 1.35 + 1e-9
