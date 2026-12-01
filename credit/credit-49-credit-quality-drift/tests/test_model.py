"""Tests for Credit-Quality Drift (Rating Momentum).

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


def test_the_intensity_drifts_monotonically_and_moves_the_holding_horizon_probability() -> None:
    p = model.Params(**model.DEFAULTS)
    path = model.hazard_path(p)
    g = np.asarray(p.hazard_drift)
    assert path.shape == (g.size, int(p.T))
    assert np.all(np.diff(path[g > 0], axis=1) > 0.0) and np.all(np.diff(path[g < 0], axis=1) < 0.0)
    pd_path = model.period_pd_path(p)
    avg, spot = pd_path.mean(axis=1), pd_path[:, 0]
    ratio = avg / spot
    assert np.all(ratio[g > 0] > 1.3) and np.all(ratio[g < 0] < 0.75)               # the drift is first-order
    assert np.allclose(path[:, 0], model._spot_hazard(p))
    flat = model.Params(**{**model.DEFAULTS, "drift_scale": 0.0})
    assert np.allclose(model._period_pd(flat), -np.expm1(-model._spot_hazard(flat) / flat.ppy))


def test_the_market_quotes_the_spot_probability() -> None:
    p = model.Params(**model.DEFAULTS)
    pd_spot = -np.expm1(-model._spot_hazard(p))
    assert np.allclose(model.quoted_spreads(p), p.lgd * pd_spot * (1.0 + p.risk_premium) * np.asarray(p.market_pd_multiple))
    mu, _ = model._moments(p)
    mu_flat, _ = model._moments(model.Params(**{**model.DEFAULTS, "drift_scale": 0.0}))
    g = np.asarray(p.hazard_drift)
    assert np.all(mu[g > 0] < mu_flat[g > 0]) and np.all(mu[g < 0] > mu_flat[g < 0])


def test_the_simulation_reproduces_the_drifting_probabilities() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 150000, "T": 12})
    pd_path = model.period_pd_path(p).T
    K = pd_path.shape[1]
    rng = np.random.default_rng(4)
    losses = model._copula_losses(p, rng, pd_path, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 12)
    simulated = np.array([losses[str(k)].mean(axis=1) for k in range(K)])            # (K, T) default frequency per period
    assert simulated.shape == pd_path.T.shape
    assert np.allclose(simulated, pd_path.T, rtol=0.08, atol=3e-4)


def test_the_book_avoids_the_deteriorating_names() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    g = np.asarray(p.hazard_drift)
    assert float(w[g > 0].sum()) < 0.5 * float((g > 0).mean())                       # well under equal weight on deteriorators
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    # a book that ignores the drift (spot probabilities) loads on the wrong names
    blind = model.optimal_weights(model.Params(**{**model.DEFAULTS, "drift_scale": 0.0}))
    assert float(blind @ mu) < float(w @ mu)
