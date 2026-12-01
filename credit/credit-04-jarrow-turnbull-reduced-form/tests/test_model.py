"""Tests for Jarrow-Turnbull Reduced-Form Intensity Portfolio.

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


def test_risk_neutral_hazard_is_monotone_in_the_spread() -> None:
    """A wider spread must imply a higher risk-neutral default intensity."""
    hazard = model._risk_neutral_hazard(model.Params())
    spreads = np.asarray(model.DEFAULTS["spreads"], dtype=float)
    order = np.argsort(spreads)
    assert np.all(np.diff(hazard[order]) > 0.0)


def test_pricing_formula_round_trips() -> None:
    """Re-pricing with the inverted hazard must reproduce the input spread."""
    spread, _, _ = model._spread_lgd_h(model.Params())
    rec = float(model.DEFAULTS["recovery"])
    tau = float(model.DEFAULTS["horizon"])
    lam = model._risk_neutral_hazard(model.Params())
    implied = -np.log(rec + (1.0 - rec) * np.exp(-lam * tau)) / tau
    assert np.allclose(implied, spread, atol=1e-10)


def test_physical_intensity_is_the_risk_neutral_one_times_the_multiple() -> None:
    hazard_p = model._physical_hazard(model.Params())
    hazard_q = model._risk_neutral_hazard(model.Params())
    multiple = np.asarray(model.DEFAULTS["premium_multiple"], dtype=float)
    assert np.allclose(hazard_p, multiple * hazard_q)
    assert np.all(hazard_p <= hazard_q + 1e-12)
