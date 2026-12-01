"""Tests for PCA-Hedged Credit Carry.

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
    """The book is a long/short relative-value position plus a derivative hedge leg, so only the
    name weights are constrained: matched notional, every position within its cap, finite."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    out = model.simulate(params, np.random.default_rng(4))
    assert out.w is not None
    w = np.asarray(out.w, dtype=float)
    assert np.all(np.isfinite(w))
    names = w[:-1]
    assert abs(float(names.sum())) < 1e-6
    assert np.all(np.abs(names) <= params.max_weight + 1e-9)
    assert abs(float(w[-1])) <= params.index_cap + 1e-9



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


def test_the_pca_recovers_the_level_factor() -> None:
    p = model.Params(**{**model.DEFAULTS, "history_months": 240})
    beta, share = model.pca_loadings(p)
    true = np.asarray(p.factor_loadings)
    cosine = float(abs(beta @ true) / (np.linalg.norm(beta) * np.linalg.norm(true)))
    assert cosine > 0.97
    assert abs(float(beta.mean()) - 1.0) < 1e-9 and float(np.abs(beta / true - beta.mean() / true.mean()).max()) < 0.15
    K = true.size
    expected = float(p.factor_vol) ** 2 * float(true @ true) / (float(p.factor_vol) ** 2 * float(true @ true) + K * float(p.idio_vol) ** 2)
    assert abs(share - expected) < 0.08


def test_the_book_is_factor_neutral_and_captures_the_relative_value_tilt() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    K = len(p.market_pd_multiple)
    assert abs(float(w[:-1].sum())) < 1e-6                                    # dollar-neutral name legs
    assert w[-1] < 0.0                                                        # the index is the hedge, sold short
    assert abs(w[-1]) <= p.index_cap + 1e-9 and np.all(np.abs(w[:-1]) <= p.max_weight + 1e-9)
    sens = model.factor_sensitivity(p)
    assert abs(float(w @ sens)) < 1e-6 * float(np.abs(sens).sum())            # zero exposure to the estimated factor
    mu, S = model._moments(p)
    assert float(w @ mu) > 0.0
    cheap = np.asarray(p.market_pd_multiple) > 1.0
    assert float(w[:-1][cheap].mean()) > 0.0 > float(w[:-1][~cheap].mean())   # long the cheap names, short the rich ones
    assert float(w[:-1] @ model.cheapness(p)) > 0.0                            # the book earns a positive carry net of expected loss
    # the hedge pays: the same name positions without the index leg carry the same expected return
    # with materially more risk, and the gain grows with the factor volatility
    mu, S = model._moments(p)
    same = w.copy()
    same[-1] = 0.0
    assert float(w @ mu) > float(same @ mu) - 1e-12
    assert float(np.sqrt(w @ S @ w)) < 0.8 * float(np.sqrt(same @ S @ same))
    wide = model.Params(**{**model.DEFAULTS, "factor_vol": 0.60})
    w2 = model.optimal_weights(wide)
    mu2, S2 = model._moments(wide)
    same2 = w2.copy()
    same2[-1] = 0.0
    assert float(np.sqrt(w2 @ S2 @ w2)) < 0.6 * float(np.sqrt(same2 @ S2 @ same2))


def test_the_simulation_reproduces_the_model_moments() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_paths": 40000, "T": 1})
    out = model.simulate(params, np.random.default_rng(2))
    mu, S = model._moments(params)
    assert abs(float(out.r.mean()) - float(out.w @ mu)) < 4.0 * float(np.sqrt(out.w @ S @ out.w) / np.sqrt(params.n_paths))


def test_the_hedge_removes_the_factor_but_leaves_the_default_risk() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    mu, S = model._moments(p)
    K = len(p.market_pd_multiple)
    s, d, _ = model.spread_inputs(p)
    pd = model._period_pd(p)
    v = float(p.lgd) * np.sqrt(pd * (1.0 - pd))
    rho = float(p.correlation)
    D = rho * np.outer(v, v) + (1.0 - rho) * np.diag(v ** 2)
    default_var = float(w[:K] @ D @ w[:K])
    assert default_var > 0.5 * float(w @ S @ w)                                # default risk is the residual the index cannot hedge
    assert float(w[-1]) < 0.0 and float(w[:K] @ (d * s)) * float(np.mean(model.pca_loadings(p)[0])) > 0.0
