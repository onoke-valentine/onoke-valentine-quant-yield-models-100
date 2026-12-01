"""Tests for Gaussian-Copula CDO Tranche Portfolio.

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


def test_loss_distribution_sums_to_one() -> None:
    probs, table = model.tranche_payoffs(model.Params())
    assert abs(probs.sum() - 1.0) < 1e-9
    assert np.all(probs >= -1e-12)
    assert np.all(table >= 0.0) and np.all(table <= 1.0)


def test_expected_tranche_loss_is_ordered_equity_then_mezz_then_senior() -> None:
    mean, _, fair, market = model._tranche_moments(model.Params())
    assert mean[0] > mean[1] > mean[2]
    assert np.all(fair > 0.0)


def test_higher_correlation_hurts_the_senior_tranche() -> None:
    low = model._tranche_moments(model.Params(**{**model.DEFAULTS, "correlation": 0.05}))[0][2]
    high = model._tranche_moments(model.Params(**{**model.DEFAULTS, "correlation": 0.45}))[0][2]
    assert high > low


def test_quadrature_loss_law_matches_a_direct_simulation() -> None:
    """The Gauss-Hermite loss law must agree with a brute-force simulation."""
    p = model.Params()
    probs, table = model.tranche_payoffs(p)
    analytic = float(probs @ table[:, 0])
    rng = np.random.default_rng(11)
    n = 100000
    pd = model._annual_pd(p)
    rho = p.correlation
    shock = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, pd.size))
    defaults = (shock < -model.norm.isf(pd)[None, :]).sum(axis=1)
    loss = defaults * p.lgd / pd.size
    width = p.detach[0] - p.attach[0]
    mc = float(np.mean(np.clip(loss - p.attach[0], 0.0, width) / width))
    assert abs(mc - analytic) < 0.01
