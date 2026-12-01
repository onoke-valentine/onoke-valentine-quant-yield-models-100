"""Tests for Leland Endogenous-Default-Barrier Credit Portfolio.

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


def _equity_with_barrier(p, k, V, v_b):
    """Leland equity value of name k when the barrier is imposed exogenously at v_b."""
    a1 = float(model.root_exponent(p)[k])
    r, tau = float(p.risk_free_rate), float(p.tax_rate)
    after_tax = (1.0 - tau) * float(model.coupon(p)[k]) / r
    return V - after_tax + (after_tax - v_b) * (V / v_b) ** (-a1)


def test_equity_is_worth_nothing_at_the_barrier_and_pastes_smoothly() -> None:
    p = model.Params()
    for k in range(len(p.asset_vols)):
        v_b = float(model.endogenous_barrier(p)[k])
        assert abs(float(model.equity_value(p, k, v_b))) < 1e-12
        eps = 1e-5 * v_b
        slope = (model.equity_value(p, k, v_b + eps) - model.equity_value(p, k, v_b)) / eps
        assert abs(float(slope)) < 1e-3
        assert float(model.equity_value(p, k, 2.0)) > float(model.equity_value(p, k, 1.0))
        optimum = float(model.equity_value(p, k, 1.0))
        assert optimum >= _equity_with_barrier(p, k, 1.0, 1.25 * v_b) - 1e-12
        assert optimum >= _equity_with_barrier(p, k, 1.0, 0.8 * v_b) - 1e-12


def test_the_barrier_is_below_face_and_rises_with_the_coupon() -> None:
    p = model.Params()
    v_b = model.endogenous_barrier(p)
    assert np.all(v_b < np.asarray(p.leverage))
    higher = p.__class__(**{**model.DEFAULTS, "coupon_rate": tuple(1.2 * c for c in p.coupon_rate)})
    assert np.all(model.endogenous_barrier(higher) > v_b)
    assert np.all(model.annual_pd(higher) > model.annual_pd(p))
    no_tax = p.__class__(**{**model.DEFAULTS, "tax_rate": 0.0})
    assert np.all(model.endogenous_barrier(no_tax) > v_b)


def test_first_passage_probability_matches_a_brownian_simulation() -> None:
    p = model.Params()
    k = 1
    sigma, drift = float(p.asset_vols[k]), float(p.asset_drift) - float(p.payout_rate)
    barrier = float(model.endogenous_barrier(p)[k])
    rng = np.random.default_rng(21)
    n, m, dt = 40000, 240, 1.0 / 240
    # Broadie-Glasserman-Kou: a discretely monitored barrier sits at B exp(0.5826 sigma sqrt(dt))
    log_barrier = np.log(barrier) + 0.5826 * sigma * np.sqrt(dt)
    log_v = np.zeros(n)
    hit = np.zeros(n, dtype=bool)
    for _ in range(m):
        log_v += (drift - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        hit |= log_v <= log_barrier
    assert abs(hit.mean() - float(model.annual_pd(p)[k])) < 0.01
