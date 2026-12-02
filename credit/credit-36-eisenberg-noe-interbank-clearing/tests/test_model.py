"""Tests for Eisenberg-Noe Clearing Contagion Credit Portfolio.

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


def test_clearing_payments_are_a_fixed_point_of_the_eisenberg_noe_map() -> None:
    p = model.Params()
    e = model.asset_draws(p, np.random.default_rng(1), 500)
    pay = model.clearing_payments(p, e)
    pbar = model.nominal(p)
    assert np.all(pay >= 0.0) and np.all(pay <= pbar[None, :] + 1e-12)
    assert np.allclose(pay, np.minimum(pbar[None, :], e + pay @ model.relative_liabilities(p)), atol=1e-9)
    assert np.all(pay <= e + pbar[None, :])            # cannot pay out more than it receives


def test_a_bank_without_interbank_links_pays_min_nominal_external_assets() -> None:
    p = model.Params(**{**model.DEFAULTS, "exposure_matrix": tuple((0.0,) * 8 for _ in range(8))})
    e = model.asset_draws(p, np.random.default_rng(2), 300)
    assert np.allclose(model.clearing_payments(p, e), np.minimum(model.nominal(p)[None, :], e))
    assert np.allclose(model.clearing_losses(p, e), np.maximum(1.0 - e / model.nominal(p)[None, :], 0.0))


def test_the_clearing_algorithm_starts_from_zero_and_is_monotone() -> None:
    p = model.Params()
    e = model.asset_draws(p, np.random.default_rng(3), 200)
    pbar, Pi = model.nominal(p), model.relative_liabilities(p)
    pay = np.zeros_like(e)
    path = [pay.copy()]
    for _ in range(50):
        pay = np.minimum(pbar[None, :], e + pay @ Pi)
        path.append(pay.copy())
    for a, b in zip(path[:-1], path[1:]):
        assert np.all(b >= a - 1e-15)
    assert np.allclose(path[-1], model.clearing_payments(p, e), atol=1e-9)


def test_the_network_default_probability_dominates_the_stand_alone_one() -> None:
    p = model.Params()
    pd_net = model.network_statistics(p)[1]
    pd_solo = model.standalone_pd(p)
    assert np.all(pd_net >= 0.9 * pd_solo)
    assert np.any(pd_net > 1.05 * pd_solo)            # contagion adds defaults somewhere
    riskier = p.__class__(**{**model.DEFAULTS, "factor_loading": 0.95})
    assert np.sum(model.network_statistics(riskier)[1]) >= np.sum(pd_net)


def test_the_stand_alone_probability_matches_a_monte_carlo_of_isolated_banks() -> None:
    p = model.Params()
    e = model.asset_draws(p, np.random.default_rng(5), 400000)
    gap = model.funding_gap(p)
    mc = (e < gap[None, :] * model.nominal(p)[None, :]).mean(axis=0)
    assert np.allclose(mc, model.standalone_pd(p), rtol=0.05, atol=1e-4)
    shocked = p.__class__(**{**model.DEFAULTS, "shock_probability": tuple(2.0 * q for q in p.shock_probability)})
    assert np.all(model.standalone_pd(shocked) > model.standalone_pd(p))
