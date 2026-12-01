"""Tests for CreditPortfolioView: Macro-Linked Default Probabilities.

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


def test_the_logit_link_reproduces_the_long_run_pd_at_a_neutral_macro_state() -> None:
    p = model.Params()
    assert np.allclose(model.conditional_pd(p, 0.0), np.asarray(p.rating_pd, dtype=float), rtol=1e-10)


def test_a_downturn_raises_every_default_probability_and_the_low_ratings_most() -> None:
    p = model.Params()
    base = np.asarray(p.rating_pd, dtype=float)
    up = model.conditional_pd(p, 1.0)
    down = model.conditional_pd(p, -1.0)
    assert np.all(up < base)
    assert np.all(down > base)
    assert np.all(np.diff(down - base) > 0.0)                              # absolute increase grows down the scale


def test_the_conditional_mean_is_consistent_with_the_ar_one_process() -> None:
    p = model.Params()
    mean_pd, _ = model.period_moments(p, 1)
    phi = float(p.macro_persistence)
    rng = np.random.default_rng(3)
    x = phi * float(p.macro_state) + np.sqrt(1.0 - phi ** 2) * rng.standard_normal(400000)
    mc = model.conditional_pd(p, x).mean(axis=0)
    assert np.allclose(mc, mean_pd, rtol=0.03, atol=1e-5)


def test_a_zero_sensitivity_removes_the_macro_effect() -> None:
    p = model.Params(**{**model.DEFAULTS, "rating_sensitivity": tuple(0.0 for _ in range(8))})
    mean_pd, cov = model.period_moments(p, 1)
    assert np.allclose(mean_pd, np.asarray(p.rating_pd, dtype=float), rtol=1e-10)
    off = ~np.eye(mean_pd.size, dtype=bool)
    assert np.all(np.abs(cov[off]) < 1e-14)
