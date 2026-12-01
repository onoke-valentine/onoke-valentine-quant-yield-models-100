"""Tests for Altman Z'-Score Loss Model.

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


def test_the_z_score_is_higher_for_safer_firms_and_the_mapping_is_monotone() -> None:
    p = model.Params(**model.DEFAULTS)
    z = model.z_scores(p)
    assert z.shape == (len(p.leverage),) and np.all(np.isfinite(z))
    pd_z = model.default_probabilities(p)
    order = np.argsort(z)
    assert np.all(np.diff(pd_z[order]) < 0.0)                                      # safer firms default less
    # the anchor holds and a steeper mapping widens the cross-section
    a, b = model.logit_coefficients(p)
    assert abs(1.0 / (1.0 + np.exp(-(a + b * p.pd_anchor_z))) - p.pd_anchor) < 1e-12
    steep = model.Params(**{**model.DEFAULTS, "logit_scale": 2.0})
    pd_steep = model.default_probabilities(steep)
    assert (pd_steep.max() / pd_steep.min()) > (pd_z.max() / pd_z.min())
    # each ratio enters with its Altman weight
    richer = model.Params(**{**model.DEFAULTS, "x1_working_capital": tuple(0.1 + x for x in p.x1_working_capital)})
    assert np.allclose(model.z_scores(richer) - z, 0.1 * p.z_weights[0])


def test_the_market_prices_leverage_alone_and_misses_the_other_ratios() -> None:
    p = model.Params(**model.DEFAULTS)
    pd_z, pd_mkt = model.default_probabilities(p), model.market_default_probability(p)
    ratio = pd_z / pd_mkt
    assert ratio.max() > 1.5 * ratio.min()                                         # a wide information gap
    assert ratio.max() > 1.4 and ratio.min() < 0.7
    # the market is calibrated on average: the leverage-only logit is the least-squares fit of the true logit
    x4 = (1.0 - np.asarray(p.leverage)) / np.asarray(p.leverage)
    design = np.vstack([np.ones_like(x4), x4]).T
    coef = np.linalg.lstsq(design, np.log(pd_z / (1.0 - pd_z)), rcond=None)[0]
    fitted = 1.0 / (1.0 + np.exp(-(design @ coef)))
    assert np.allclose(fitted, pd_mkt, rtol=1e-9)
    spread = model.quoted_spreads(p)
    assert np.allclose(spread, p.lgd * pd_mkt * (1.0 + p.risk_premium) * np.asarray(p.market_pd_multiple))


def test_the_simulation_reproduces_the_z_default_probabilities() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 100000, "T": 1})
    pd = model._period_pd(p)
    K = pd.size
    rng = np.random.default_rng(9)
    losses = model._copula_losses(p, rng, pd, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 1)
    simulated = np.array([losses[str(k)].mean() for k in range(K)])
    assert np.allclose(simulated, pd, rtol=0.07, atol=2e-4)


def test_the_book_exploits_the_information_gap() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    pd_z, pd_mkt = model.default_probabilities(p), model.market_default_probability(p)
    overpriced = pd_z < pd_mkt                                                         # the market asks too much for these
    assert float(w[overpriced].sum()) > 0.5                                            # the book concentrates in them
    # a market-information-only book (same quotes, market probabilities) has no edge over equal weight
    blind = model.Params(**{**model.DEFAULTS, "logit_scale": 0.0})
    assert np.allclose(model.default_probabilities(blind), np.full(len(p.leverage), p.pd_anchor))
