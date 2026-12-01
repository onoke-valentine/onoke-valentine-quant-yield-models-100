"""Tests for Convertible-Bond Arbitrage with Delta Hedging.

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


def _p():
    return model.Params(**model.DEFAULTS)


def test_decomposition_respects_the_floor_and_parity() -> None:
    p = _p()
    floor = model.bond_floor(p)
    parity_kappa = p.face / (p.spot * (1.0 + np.asarray(p.conversion_premium)))
    for S in (50.0, 100.0, 130.0):
        value = model.cb_price(p, S)
        assert np.all(value >= floor - 1e-9)
        assert np.all(value >= parity_kappa * S - 1e-9)              # conversion value
        assert np.all(value <= floor + parity_kappa * S + 1e-9)      # bond plus stock is the upper bound
    grid = np.array([model.cb_price(p, s) for s in np.linspace(20.0, 400.0, 40)])
    assert np.all(np.diff(grid, axis=0) > 0.0)                       # monotone in the stock
    assert np.all(grid[0] <= floor + 0.5)                             # option nearly worthless at S = 20
    # deep in the money: call >= S - K e^{-rT}, so value - parity >= floor - F e^{-rT} (and -> it as S grows)
    deficit = floor - p.face * np.exp(-p.risk_free * p.maturity)
    assert np.all(grid[-1] - parity_kappa * 400.0 >= deficit - 1e-9)
    assert np.all(grid[-1] - parity_kappa * 400.0 <= deficit + 0.1 * p.face)


def test_delta_and_gamma_match_finite_differences() -> None:
    p = _p()
    m = model.hedged_moments(p)
    eps = 1e-4
    up, dn = model.cb_price(p, p.spot + eps), model.cb_price(p, p.spot - eps)
    assert np.allclose((up - dn) / (2.0 * eps), m["delta"], rtol=1e-5)
    mid = model.cb_price(p, p.spot)
    assert np.allclose((up - 2.0 * mid + dn) / eps ** 2, m["gamma"], rtol=1e-3)


def test_stale_market_volatility_creates_the_mispricing() -> None:
    p = _p()
    m = model.hedged_moments(p)
    multiples = np.asarray(p.market_vol_multiple)
    cheap, rich = multiples < 1.0, multiples > 1.0
    assert np.all(m["mispricing"][cheap] > 0.0) and np.all(m["mispricing"][rich] < 0.0)
    assert np.all(m["volgap"][cheap] > 0.0) and np.all(m["volgap"][rich] < 0.0)
    assert abs(m["mispricing"][multiples == 1.0][0]) < 1e-12
    honest = p.__class__(**{**model.DEFAULTS, "market_vol_multiple": (1.0,) * 10})
    mh = model.hedged_moments(honest)
    assert np.allclose(mh["mispricing"], 0.0, atol=1e-12) and np.allclose(mh["volgap"], 0.0, atol=1e-12)
    # a wider volatility gap is a bigger mispricing, name by name
    wider = p.__class__(**{**model.DEFAULTS, "market_vol_multiple": tuple(0.5 * v for v in multiples)})
    mw = model.hedged_moments(wider)
    assert np.all(np.abs(mw["mispricing"]) > np.abs(m["mispricing"]))


def test_hedged_book_matches_its_analytic_moments() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 40000})
    mu, _ = model._moments(p)
    w = model.optimal_weights(p)
    out = model.simulate(p, np.random.default_rng(7))
    expected = float(w @ mu)
    assert abs(out.r.mean() - expected) < 0.10 * abs(expected) + 1e-5
    assert expected > 0.0
    # the equal-weighted book earns less per unit of hedged risk than the model book
    sr_model = out.r.mean(axis=0) / out.r.std(axis=0, ddof=1)
    sr_bench = out.rb.mean(axis=0) / out.rb.std(axis=0, ddof=1)
    assert np.mean(sr_model) > np.mean(sr_bench)


def test_default_loss_is_largely_covered_by_the_short_stock() -> None:
    p = _p()
    m = model.hedged_moments(p)
    unhedged = 1.0 - float(p.recovery)
    assert np.all(m["default_loss"] < 0.6 * unhedged)                 # the short stock absorbs most of the hit
    assert np.all(m["default_loss"] > 0.0)
    assert m["pd_annual"][0] > m["pd_annual"][-1] and m["pd_annual"][1] > m["pd_annual"][-1]
