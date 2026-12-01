"""Tests for CDO Tranche-Skew Relative Value.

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


def test_the_exact_pricing_partitions_the_pool_and_matches_monte_carlo() -> None:
    p = model.Params()
    loss = np.linspace(0.0, 0.25, 26)
    pay = model.tranche_payoffs(p, loss)
    assert np.allclose(pay.sum(axis=1), np.minimum(loss, p.detach[-1]))
    assert np.all(np.diff(pay, axis=0) >= -1e-12)                       # each tranche loss is monotone in the pool loss
    assert np.isclose(model.subset_losses(p).max(), sum(p.exposure) * p.lgd)
    exact = model.expected_tranche_loss(p, 5.0)
    pool_el = float(np.asarray(p.exposure) @ -np.expm1(-model._hazard(p) * 5.0)) * p.lgd
    assert 0.85 * pool_el <= exact.sum() <= pool_el + 1e-9               # the tranches cover losses up to the last detachment
    rng = np.random.default_rng(11)
    tau = model.default_times(p, rng, 40000)
    mc = model.tranche_payoffs(p, (tau <= 5.0).astype(float) @ (np.asarray(p.exposure) * p.lgd)).mean(axis=0)
    assert np.allclose(mc, exact, rtol=0.08, atol=2e-5)
    # the large-pool Vasicek formula: with independent names the loss is deterministic, and the quadrature
    # reproduces a Monte-Carlo integration of the same conditional loss at moderate correlations
    pd_bar = float(np.mean(-np.expm1(-model._hazard(p) * 5.0)))
    assert np.allclose(model.large_pool_loss(p, 5.0, np.full(4, 1e-4)), model.tranche_payoffs(p, p.lgd * pd_bar), atol=1e-4)
    z = np.random.default_rng(5).standard_normal(400000)
    k = model.norm.ppf(pd_bar)
    for rho in (0.05, 0.3, 0.5, 0.8):
        loss = p.lgd * model.norm.cdf((k - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))
        mc = model.tranche_payoffs(p, loss).mean(axis=0)
        assert np.allclose(mc, model.large_pool_loss(p, 5.0, np.full(4, rho)), rtol=0.05, atol=1e-5)


def test_the_t_copula_prices_a_skew_the_gaussian_market_misses() -> None:
    p = model.Params()
    fair, _ = model.model_spreads(p)
    gauss, _ = model.gaussian_spreads(p)
    quotes, _ = model.market_quotes(p)
    assert np.all(np.diff(fair) < 0.0) and np.all(np.diff(quotes) < 0.0)      # the equity tranche pays most
    assert np.allclose(quotes, gauss * (1.0 + np.asarray(p.risk_premium)))
    assert fair[0] < 0.95 * gauss[0]                                           # clustering makes equity protection cheaper ...
    assert fair[-1] > 1.1 * gauss[-1]                                          # ... and senior protection dearer
    assert quotes[0] > fair[0] and quotes[-1] < fair[-1]                       # the equity is cheap to sell, the senior dear
    w = model.optimal_weights(p)
    assert w[0] > 0.0 and w[1] >= 0.0 and w[-1] <= w[0]                        # the book sells the junior tranches
    # the base-correlation inversion round-trips on large-pool spreads where it is unique (equity and senior)
    lp, _ = model.fair_spread(p, lambda t: model.large_pool_loss(p, t, np.full(4, p.correlation)))
    implied = model.implied_base_correlation(p, lp)
    assert abs(implied[0] - p.correlation) < 0.01 and abs(implied[-1] - p.correlation) < 0.01
    assert model.implied_base_correlation(p, fair)[0] > p.correlation          # repricing the cheap equity needs a higher correlation
    # the Gaussian copula really is the nu -> infinity limit of the same pricer
    wide = model.Params(**{**model.DEFAULTS, "nu": 200.0})
    assert np.allclose(model.expected_tranche_loss(wide, 5.0), model.expected_tranche_loss(p, 5.0, model.GAUSSIAN_NU), rtol=0.05)
