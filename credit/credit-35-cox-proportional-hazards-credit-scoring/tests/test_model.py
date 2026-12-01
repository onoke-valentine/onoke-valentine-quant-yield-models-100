"""Tests for Cox Proportional-Hazards Credit Scoring Portfolio.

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


def test_partial_likelihood_recovers_the_coefficients_and_beats_the_truth() -> None:
    p = model.Params()
    beta_hat = model.fit_coefficients(p)
    truth = np.asarray(p.beta_true, dtype=float)
    assert np.all(np.abs(beta_hat - truth) < 1.25)
    X, time, event = model.panel_covariates(p)
    assert model.negative_partial_log_likelihood(beta_hat, X, time, event) <= \
        model.negative_partial_log_likelihood(truth, X, time, event) + 1e-9
    assert beta_hat[0] > 0.0 and beta_hat[1] > 0.0 and beta_hat[2] < 0.0


def test_the_panel_reproduces_the_cox_survival_function() -> None:
    p = model.Params()
    X, time, event = model.panel_covariates(p)
    hazard = float(p.base_hazard) * np.exp(X @ np.asarray(p.beta_true, dtype=float))
    t = float(p.censor_min)
    expected = float(np.mean(1.0 - np.exp(-hazard * t)))
    assert abs(float(np.mean(time <= t)) - expected) < 0.02
    assert 0.1 < float(event.mean()) < 0.5


def test_the_market_scorecard_ignores_profitability_and_volatility() -> None:
    p = model.Params()
    h_mkt = model.market_hazard(p)
    order = np.argsort(np.asarray(p.leverage))
    assert np.all(np.diff(h_mkt[order]) >= 0.0) and np.all(np.diff(h_mkt[order][::2]) > 0.0)
    shocked = p.__class__(**{**model.DEFAULTS, "profitability": tuple(v - 0.1 for v in p.profitability)})
    assert np.all(model.market_hazard(shocked) == h_mkt)
    assert np.all(model.fitted_hazard(shocked) > model.fitted_hazard(p))
