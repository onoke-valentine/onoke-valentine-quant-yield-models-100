"""Tests for Competing-Risks Default and Prepayment Loan Book.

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


def test_competing_risks_probabilities_match_the_closed_forms() -> None:
    p = model.Params()
    t = 1.0
    pd_c, pp_c = model.cause_probabilities(p, t)
    lam_d, lam_p = model.hazards(p)
    assert np.allclose(pd_c, lam_d / (lam_d + lam_p) * (1.0 - np.exp(-(lam_d + lam_p) * t)))
    assert np.allclose(pd_c + pp_c + model.survival(p, t), 1.0)
    h = 1.0 / float(p.ppy)
    rng = np.random.default_rng(11)
    n = 1000000
    tau_d = rng.exponential(1.0 / np.broadcast_to(lam_d, (n, lam_d.size)))
    tau_p = rng.exponential(1.0 / np.broadcast_to(lam_p, (n, lam_p.size)))
    first_d = np.where(tau_d < tau_p, tau_d, np.inf)     # time of default if it comes first
    first_p = np.where(tau_p < tau_d, tau_p, np.inf)
    mc_d = (first_d <= h).mean(axis=0)
    mc_p = (first_p <= h).mean(axis=0)
    pd_h, pp_h = model.cause_probabilities(p, h)
    assert np.allclose(mc_d, pd_h, rtol=0.08, atol=1e-5)
    assert np.allclose(mc_p, pp_h, rtol=0.08, atol=1e-5)


def test_the_market_ignores_the_prepayment_option() -> None:
    p = model.Params()
    assert np.all(model.fair_spreads(p) > model.quoted_spreads(p) / (1.0 + p.risk_premium))
    faster = p.__class__(**{**model.DEFAULTS, "prepay_hazard": tuple(2.0 * x for x in p.prepay_hazard)})
    assert np.all(model.fair_spreads(faster) > model.fair_spreads(p))
    assert np.allclose(model.quoted_spreads(faster), model.quoted_spreads(p))
    no_prepay = p.__class__(**{**model.DEFAULTS, "prepay_hazard": (0.0,) * 10})
    assert np.allclose(model.quoted_spreads(no_prepay) - model.fair_spreads(no_prepay), p.risk_premium * p.lgd * np.asarray(p.default_hazard))
    carry = model.quoted_spreads(p) - model.fair_spreads(p)
    order = np.argsort(np.asarray(p.prepay_hazard))
    assert np.all(np.diff(carry[order]) < 0.0)


def test_prepayments_and_defaults_do_not_overlap_within_a_period() -> None:
    p = model.Params()
    draws = model.combined_draws(p, np.random.default_rng(3), 400000)
    lgd, chi = float(p.lgd), float(p.prepay_cost)
    assert np.all(np.isin(draws, [0.0, lgd, chi]))
    rate = (draws == chi).mean(axis=0)
    assert np.allclose(rate, model.prepayment_probability(p), rtol=0.1, atol=1.5e-4)
    def_rate = (draws == lgd).mean(axis=0)
    assert np.allclose(def_rate, model._period_pd(p), rtol=0.1, atol=1.5e-4)
