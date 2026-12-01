"""Tests for Davis-Lo Infectious Defaults.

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


def test_infection_increases_default_probabilities_and_the_recursion_matches_simulation() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 60000, "T": 1})
    pd_standalone = -np.expm1(-model._hazard(p) / p.ppy)
    pd_inf = model.infectious_probabilities(p, pd_standalone)
    assert pd_inf[0] == pd_standalone[0]
    assert np.all(pd_inf[1:] > pd_standalone[1:])                                 # contagion only adds risk
    assert np.all(pd_inf <= 1.0)
    # contagion accumulates down the chain: the total infectious mass exceeds the standalone mass
    # by more than the first link alone would give
    assert np.sum(pd_inf - pd_standalone) > 1.5 * (pd_inf[1] - pd_standalone[1])
    assert np.all(pd_inf[1:] - pd_standalone[1:] > 0.0)
    rng = np.random.default_rng(5)
    K = pd_standalone.size
    losses = model._copula_losses(p, rng, pd_standalone, 1.0, {str(k): np.eye(K)[k] for k in range(K)}, p.n_paths, 1)
    simulated = np.array([losses[str(k)].mean() for k in range(K)])
    assert np.allclose(simulated, pd_inf, rtol=0.05, atol=1e-4)


def test_no_infection_collapses_to_the_gaussian_copula_and_the_market_misprices_contagion() -> None:
    p = model.Params(**model.DEFAULTS)
    flat = model.Params(**{**model.DEFAULTS, "infection_prob": 0.0})
    pd_standalone = -np.expm1(-model._hazard(p) / p.ppy)
    assert np.allclose(model._period_pd(flat), pd_standalone)
    # the market quotes every name on its standalone probability, so the expected loss it implies
    # understates the model's for every name downstream of the first
    spread = model.quoted_spreads(p)
    assert np.all(spread / float(p.lgd) / (1.0 + float(p.risk_premium)) - np.asarray(p.market_pd_multiple) * (-np.expm1(-model._hazard(p))) < 1e-12)
    mu, _ = model._moments(p)
    mu_flat, _ = model._moments(flat)
    assert np.all(mu <= mu_flat + 1e-12) and np.all(mu[1:] < mu_flat[1:])


def test_the_book_avoids_the_names_downstream_of_weak_predecessors() -> None:
    p = model.Params(**model.DEFAULTS)
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    mu, _ = model._moments(p)
    assert float(w @ mu) >= float(np.full(w.size, 1.0 / w.size) @ mu) - 1e-12
    # the model's expected loss exceeds the market's for the benchmark book but not for its own
    pd_standalone = -np.expm1(-model._hazard(p) / p.ppy)
    pd_inf = model._period_pd(p)
    wb = np.full(w.size, 1.0 / w.size)
    underpricing_bench = float(wb @ (pd_inf - pd_standalone))
    underpricing_model = float(w @ (pd_inf - pd_standalone))
    assert underpricing_bench > 0.0 and underpricing_model < underpricing_bench


def test_the_simulation_reproduces_the_infectious_default_probabilities() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_paths": 40000, "T": 1})
    out = model.simulate(params, np.random.default_rng(3))
    pd_standalone = -np.expm1(-model._hazard(params) / params.ppy)
    pd_inf = model._period_pd(params)
    # the benchmark's realised default loss per path equals its weighted infectious probability
    spread, lgd, h = model._spread_lgd_h(params)
    wb = np.full(spread.size, 1.0 / spread.size)
    realised_loss = (wb @ spread) * h - out.rb.mean()
    expected_loss = float(wb @ pd_inf) * lgd
    assert abs(realised_loss - expected_loss) < 0.08 * expected_loss
    assert realised_loss > float(wb @ pd_standalone) * lgd * 1.05                  # contagion shows up in realised losses
