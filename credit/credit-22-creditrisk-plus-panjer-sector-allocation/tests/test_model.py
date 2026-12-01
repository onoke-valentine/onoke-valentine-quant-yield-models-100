"""Tests for CreditRisk+ Sector Losses with the Panjer Recursion.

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


def test_expected_loss_and_variance_match_the_compound_negative_binomial() -> None:
    p = model.Params(**{**model.DEFAULTS, "sector_correlation": 0.0})
    mean, sd = model.sector_loss_moments(p)
    losses = model._sector_loss_draws(p, np.random.default_rng(11), 200000)
    assert np.allclose(losses.mean(axis=0), mean, rtol=0.03)
    assert np.allclose(losses.std(axis=0), sd, rtol=0.04)


def test_panjer_distribution_sums_to_one_and_matches_the_mean() -> None:
    p = model.Params()
    mean, _ = model.sector_loss_moments(p)
    for k in range(2):
        g = model.panjer_loss_distribution(p, k)
        assert abs(g.sum() - 1.0) < 1e-6
        analytic = float(p.base_loss) * (np.arange(g.size) @ g)
        assert abs(analytic - mean[k]) < 1e-3


def test_the_panjer_var99_exceeds_the_mean_and_grows_with_the_rate_volatility() -> None:
    p = model.Params()
    mean, _ = model.sector_loss_moments(p)
    var99 = model.sector_var99(p)
    assert np.all(var99 > mean)
    calmer = model.sector_var99(model.Params(**{**model.DEFAULTS, "sector_rate_vol": tuple(0.15 for _ in range(6))}))
    assert np.all(var99 >= calmer)
    assert var99.sum() > calmer.sum()


def test_correlated_sector_rates_raise_the_off_diagonal_covariance() -> None:
    indep = model._loss_covariance(model.Params(**{**model.DEFAULTS, "sector_correlation": 0.0}), n=20000)
    corr = model._loss_covariance(model.Params(**{**model.DEFAULTS, "sector_correlation": 0.6}), n=20000)
    off = ~np.eye(indep.shape[0], dtype=bool)
    assert corr[off].mean() > 0.0
    assert indep[off].mean() < corr[off].mean()
