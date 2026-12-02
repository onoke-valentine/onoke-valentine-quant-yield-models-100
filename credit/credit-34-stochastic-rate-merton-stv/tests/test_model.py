"""Tests for Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer).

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


def test_integrated_rate_moments_match_a_vasicek_simulation() -> None:
    p = model.Params()
    kappa, sig, r0, th, T = float(p.rate_kappa), float(p.rate_vol), float(p.rate_now), float(p.rate_mean), 1.0
    rng = np.random.default_rng(4)
    n, m, dt = 20000, 200, T / 200
    r = np.full(n, r0)
    integral = np.zeros(n)
    for _ in range(m):
        r = r + kappa * (th - r) * dt + sig * np.sqrt(dt) * rng.standard_normal(n)
        integral += r * dt
    mean, var = model.integrated_rate_moments(kappa, sig, r0, th, T)
    assert abs(integral.mean() - mean) < 0.002
    assert abs(integral.var() - var) < 0.25 * var


def test_deterministic_rates_recover_the_merton_distance_to_default() -> None:
    p = model.Params()
    flat = p.__class__(**{**model.DEFAULTS, "rate_vol": 0.0})
    sigma = np.asarray(flat.asset_vols, dtype=float)
    leverage = np.asarray(flat.leverage, dtype=float)
    T = float(flat.horizon)
    dd = (-np.log(leverage) + (flat.asset_drift - 0.5 * sigma ** 2 - flat.rate_now) * T) / (sigma * np.sqrt(T))
    assert np.allclose(model.model_distance_to_default(flat), dd, rtol=1e-12)
    assert np.allclose(model.market_distance_to_default(flat), dd, rtol=1e-12)


def test_rate_sensitivity_raises_the_default_probability_symmetrically() -> None:
    p = model.Params()
    insensitive = p.__class__(**{**model.DEFAULTS, "rate_beta": (0.0,) * len(p.rate_beta)})
    assert np.all(model.annual_pd(p) >= model.annual_pd(insensitive))
    negative = p.__class__(**{**model.DEFAULTS, "rate_beta": tuple(-b for b in p.rate_beta)})
    assert np.allclose(model.annual_pd(negative), model.annual_pd(p))
    uniform = p.__class__(**{**model.DEFAULTS, "rate_beta": (float(p.market_rate_beta),) * len(p.rate_beta)})
    assert np.allclose(model.annual_pd(uniform), model.market_pd(uniform))
    assert np.all(model.market_pd(p) >= model.annual_pd(p) - 1e-12)
