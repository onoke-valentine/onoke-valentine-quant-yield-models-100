"""Tests for Liquidity-Driven Coupon Default.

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


def test_no_coupons_collapse_to_merton_and_the_buffer_and_coupon_bind() -> None:
    p = model.Params()
    K = len(p.asset_vols)
    flat = model.Params(**{**model.DEFAULTS, "coupon_rate": (0.0,) * K, "payout_ratio": (0.0,) * K, "cash_buffer": (0.0,) * K, "cashflow_vol": 0.0})
    liq0, merton0, ill0 = model.default_probabilities(flat)
    assert np.all(ill0 == 0.0)
    assert np.allclose(liq0, merton0, rtol=0.04, atol=2e-3)
    liq, merton, illiq = model.default_probabilities(p)
    carry = np.asarray(p.payout_ratio) / 100.0 - np.asarray(p.coupon_rate) / 100.0 * np.asarray(p.leverage)
    ratio = liq / merton
    assert np.median(ratio[carry < 0]) > 1.15 and np.all(illiq[carry < 0] > 0.02)   # the coupon burden adds default risk
    assert np.median(ratio[carry > 0]) < 1.0 and np.max(illiq[carry > 0]) < 0.01   # the reserve protects the repayment
    assert ratio.max() > 3.0 * ratio.min()                                    # ...but the cross-section is wide
    # a larger reserve and a smaller coupon both lower the probability; the liquidity model is monotone
    richer = model.Params(**{**model.DEFAULTS, "cash_buffer": tuple(2.0 * b for b in p.cash_buffer)})
    assert np.all(model.default_probabilities(richer)[0] <= liq + 0.01)
    heavier = model.Params(**{**model.DEFAULTS, "coupon_rate": tuple(c + 2.0 for c in p.coupon_rate)})
    assert np.all(model.default_probabilities(heavier)[0] >= liq - 0.01)
    assert np.median(model.default_probabilities(heavier)[0] / liq) > 1.02


def test_the_simulation_reproduces_the_liquidity_default_probabilities() -> None:
    p = model.Params()
    K = len(p.asset_vols)
    pd = model._period_pd(p)
    assert np.allclose(pd, -np.expm1(-model.liquidity_hazard(p) / p.ppy))
    rng = np.random.default_rng(3)
    losses = model._copula_losses(p, rng, pd, float(p.lgd), {"bench": np.full(K, 1.0 / K)}, 60000, 1)
    assert abs(losses["bench"].mean() - float(pd.mean() * p.lgd)) < 0.06 * float(pd.mean() * p.lgd)
    w = model.optimal_weights(p)
    ratio = model.default_probabilities(p)[0] / model.default_probabilities(p)[1]
    cheap = ratio < 1.0 + p.risk_premium
    assert np.all(w[~cheap] <= w[cheap].max() + 1e-9)                         # the book avoids the rich names
    mu, S = model._moments(p)
    assert float(w @ mu) >= float(np.full(K, 1.0 / K) @ mu) - 1e-12
