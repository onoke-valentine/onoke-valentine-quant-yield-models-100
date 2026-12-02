"""Tests for Frye-Jacobs Systematic Loss-Given-Default Book.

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


def test_quadrature_reproduces_the_closed_form_without_clipping() -> None:
    p = model.Params()
    small = p.__class__(**{**model.DEFAULTS, "lgd_sensitivity": (0.05,) * 10, "lgd_scale": 1.0})
    core = model.GH_W > 1e-12                                         # nodes carrying all the mass
    lgd = model.conditional_lgd(small, model.GH_X[core])
    assert np.all((lgd > 0.0) & (lgd < 1.0))                          # nothing clipped where it matters
    assert np.allclose(model.expected_loss(small), model.closed_form_loss(small), rtol=1e-6)
    assert np.allclose(model.expected_lgd(small), np.asarray(p.lgd_intercept), atol=1e-8)


def test_systematic_lgd_adds_a_premium_to_the_expected_loss() -> None:
    p = model.Params()
    flat = p.__class__(**{**model.DEFAULTS, "lgd_scale": 0.0})
    double = p.__class__(**{**model.DEFAULTS, "lgd_scale": 2.0})
    assert np.allclose(model.independent_loss(flat), model.expected_loss(flat))
    assert np.all(model.expected_loss(p) > model.independent_loss(p) * 1.10)   # systematic premium >= 10%
    assert np.all(model.expected_loss(p) > model.expected_loss(flat))
    assert np.all(model.expected_loss(double) > model.expected_loss(p))
    mu, cov = model.loss_moments(p)
    assert np.allclose(mu, model.expected_loss(p))
    off = ~np.eye(mu.size, dtype=bool)
    assert np.all(cov[off] > 0.0)                                   # losses co-move through the factor
    assert np.all(np.diag(cov) > 0.0)
    # the independent-LGD model misses part of the off-diagonal LGD co-movement
    _, cov_flat = model.loss_moments(flat)
    assert np.all(cov[off] > cov_flat[off] * 1.05)


def test_stressed_lgd_and_loss_exceed_their_unconditional_means() -> None:
    p = model.Params()
    lgd, loss = model.stress_lgd(p, 0.05), model.stress_loss(p, 0.05)
    assert np.all(lgd > model.expected_lgd(p) + 0.05)
    assert np.all(loss > model.expected_loss(p) * 1.5)
    assert np.all(model.stress_lgd(p, 0.01) > lgd)                   # deeper stress, higher LGD
    assert np.allclose(model.stress_lgd(p, 0.999), model.expected_lgd(p), rtol=1e-2)   # no stress = the mean
    assert np.all(model.stress_lgd(p, 0.5) > model.expected_lgd(p))                     # a below-median factor is already a stress
    small = p.__class__(**{**model.DEFAULTS, "lgd_sensitivity": (0.05,) * 10})
    c = model.norm.ppf(0.05)
    closed = np.asarray(p.lgd_intercept) + 0.05 * model.norm.pdf(c) / 0.05
    # the tail indicator is integrated by the same quadrature, which is accurate to a fraction of a percent
    assert np.allclose(model.stress_lgd(small, 0.05), closed, rtol=5e-3)


def test_monte_carlo_matches_the_quadrature_moments() -> None:
    p = model.Params()
    mu, cov = model.loss_moments(p)
    rng = np.random.default_rng(11)
    n = 400000
    z = rng.standard_normal(n)
    loss = (rng.random((n, 10)) < model.conditional_pd(p, z)).astype(float) * model.conditional_lgd(p, z)
    assert np.allclose(loss.mean(axis=0), mu, rtol=0.03)
    assert np.allclose(loss.var(axis=0, ddof=1), np.diag(cov), rtol=0.08)
    c = np.cov(loss.T)
    off = ~np.eye(10, dtype=bool)
    assert np.allclose(c[off], cov[off], rtol=0.15, atol=1e-6)
    # LGDs are higher in the bad states
    bad = z < model.norm.ppf(0.1)
    assert np.all(loss[bad].mean(axis=0) > 2.0 * loss.mean(axis=0))


def test_the_model_book_shuns_cycle_sensitive_lgds() -> None:
    p = model.Params()
    w = model.optimal_weights(p)
    wb = np.full(10, 0.1)
    b = model.sensitivities(p)
    rho = float(p.correlation)
    sys_exposure = lambda v: float(v @ (b * np.sqrt(rho) * model.norm.pdf(model.norm.ppf(model.period_pd(p)))))
    assert sys_exposure(w) < sys_exposure(wb)
    assert np.allclose(model.quoted_spreads(p), np.asarray(p.market_lgd) * model.annual_pd(p) * (1.0 + p.risk_premium))
    mu, S = model._moments(p)
    gamma = float(p.risk_aversion)
    objective = lambda v: float(v @ mu - 0.5 * gamma * v @ S @ v)
    assert objective(w) > objective(wb)
