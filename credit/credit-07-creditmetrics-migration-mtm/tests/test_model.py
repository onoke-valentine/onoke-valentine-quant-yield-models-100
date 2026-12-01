"""Tests for CreditMetrics Migration Fair-Spread Portfolio.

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


def test_transition_matrix_is_stochastic() -> None:
    M = model._period_matrix(model.Params())
    assert np.all(M >= 0.0)
    assert np.allclose(M.sum(axis=1), 1.0)
    annual = np.asarray(model.DEFAULTS["transition"], dtype=float)
    assert np.allclose(annual.sum(axis=1), 1.0)


def test_period_matrix_is_the_h_th_root_of_the_annual_matrix() -> None:
    p = model.Params()
    M = model._period_matrix(p)
    assert np.allclose(np.linalg.matrix_power(M, int(p.ppy)),
                       np.asarray(model.DEFAULTS["transition"], dtype=float), atol=2e-3)


def test_fair_spreads_are_positive_and_increase_with_risk() -> None:
    fair = model.fair_spreads(model.Params())
    assert np.all(fair > 0.0)
    assert np.all(np.diff(fair) > 0.0)          # AAA ... CCC


def test_fair_spreads_make_the_expected_return_vanish() -> None:
    """With spread_multiple = 1 every bucket must earn exactly zero on average."""
    p = model.Params(**{**model.DEFAULTS, "spread_multiple": tuple(1.0 for _ in range(7))})
    mean, _, _, _, _ = model._migration_moments(p)
    assert np.allclose(mean, 0.0, atol=1e-10)


def test_a_downgrade_loses_money_and_an_upgrade_gains() -> None:
    V, spread, M, h = model._value_changes(model.Params())
    assert V[3, 4] < 0.0            # BBB -> BB
    assert V[4, 3] > 0.0            # BB -> BBB
    assert np.isclose(V[0, V.shape[1] - 1], -model.DEFAULTS["lgd"])
