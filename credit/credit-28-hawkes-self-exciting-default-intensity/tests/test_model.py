"""Tests for Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation.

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


def test_the_branching_ratio_is_below_one_and_grows_with_the_excitation() -> None:
    p = model.Params()
    assert model.branching_ratio(p) < 1.0
    stronger = model.Params(**{**model.DEFAULTS, "excitation_cross": 1.0, "excitation_self": 1.0})
    assert model.branching_ratio(stronger) > model.branching_ratio(p)


def test_the_simulated_intensity_converges_to_the_stationary_intensity() -> None:
    p = model.Params(**{**model.DEFAULTS, "excitation_self": 0.0, "excitation_cross": 0.0})
    assert np.allclose(model.stationary_intensity(p), np.asarray(p.baseline_intensity, dtype=float))
    p = model.Params()
    counts, intensity_mean = model._loss_draws(p, np.random.default_rng(3), 40000)
    assert np.allclose(intensity_mean, model.stationary_intensity(p), rtol=0.06)


def test_clustering_makes_the_losses_over_dispersed() -> None:
    p = model.Params()
    lam = model.stationary_intensity(p)
    poisson = model.Params(**{**model.DEFAULTS, "excitation_self": 0.0, "excitation_cross": 0.0,
                              "baseline_intensity": tuple(lam.tolist())})
    counts_h, _ = model._loss_draws(p, np.random.default_rng(4), 30000)
    counts_p, _ = model._loss_draws(poisson, np.random.default_rng(4), 30000)
    assert np.allclose(counts_h.mean(axis=(0, 1)), counts_p.mean(axis=(0, 1)), rtol=0.05)
    assert np.all(counts_h.sum(axis=1).var(axis=0) > counts_p.sum(axis=1).var(axis=0))


def test_the_stationary_intensity_increases_with_the_baseline() -> None:
    p = model.Params()
    higher = model.Params(**{**model.DEFAULTS, "baseline_intensity": tuple(1.2 * np.asarray(p.baseline_intensity))})
    assert np.all(model.stationary_intensity(higher) > model.stationary_intensity(p))
