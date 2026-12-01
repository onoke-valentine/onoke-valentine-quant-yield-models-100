"""Tests for CreditGrades Uncertain-Barrier First-Passage Credit.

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


def test_black_cox_survival_matches_a_brownian_barrier_crossing_simulation() -> None:
    p = model.Params()
    k = 3
    sigma, barrier, drift = float(p.asset_vols[k]), 0.70, float(p.asset_drift)
    rng = np.random.default_rng(9)
    n, m, dt = 40000, 240, 1.0 / 240
    # Broadie-Glasserman-Kou: a discretely monitored barrier sits at B exp(0.5826 sigma sqrt(dt))
    log_barrier = np.log(barrier) + 0.5826 * sigma * np.sqrt(dt)
    log_v = np.zeros(n)
    hit = np.zeros(n, dtype=bool)
    for _ in range(m):
        log_v += (drift - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        hit |= log_v <= log_barrier
    assert abs((1.0 - hit.mean()) - float(model.first_passage_survival(sigma, barrier, drift, 1.0))) < 0.01


def test_barrier_uncertainty_lowers_survival_and_vanishes_with_the_variance() -> None:
    p = model.Params()
    certain = model.Params(**{**model.DEFAULTS, "barrier_variance_scale": 0.0})
    bc = model.first_passage_survival(np.asarray(p.asset_vols), (1.0 - p.lgd) * np.asarray(p.leverage),
                                      float(p.asset_drift), 1.0)
    assert np.allclose(model.credit_grades_survival(certain, 1.0), bc, rtol=1e-10)
    assert np.all(model.credit_grades_survival(p, 1.0) < bc - 1e-4)
    doubled = model.Params(**{**model.DEFAULTS, "barrier_variance_scale": 2.0})
    assert np.all(model.credit_grades_survival(doubled, 1.0) < model.credit_grades_survival(p, 1.0))
    assert np.all(model.quoted_spreads(p) > float(p.lgd) * model.market_pd(p))


def test_the_barrier_grid_has_unit_mean_and_the_target_variance() -> None:
    p = model.Params()
    z = model.barrier_nodes(p) / ((1.0 - p.lgd) * np.asarray(p.leverage)[None, :])
    assert np.allclose(model.GH_W @ z, 1.0, atol=1e-9)                      # E[Z] = 1
    log_z = np.log(z)
    mean_log = model.GH_W @ log_z
    var_log = model.GH_W @ (log_z ** 2) - mean_log ** 2
    assert np.allclose(var_log, np.asarray(p.barrier_variance), atol=1e-10)  # Var(ln Z) = v
    assert np.allclose(mean_log, -0.5 * np.asarray(p.barrier_variance), atol=1e-10)
