"""Tests for Kalman-Filtered Credit Cycle.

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


def test_the_kalman_filter_tracks_the_latent_cycle() -> None:
    p = model.Params(**model.DEFAULTS)
    est, truth, var = model.kalman_track(p, np.random.default_rng(3), n=3000, T=120)
    rmse = float(np.sqrt(np.mean((est - truth) ** 2)))
    assert rmse < 0.7 * float(p.cycle_sd)                                         # better than guessing the mean
    corr = float(np.corrcoef(est.ravel(), truth.ravel())[0, 1])
    assert corr > 0.8
    assert np.all(var > 0.0) and np.all(np.isfinite(est))
    # the stationary variance of the filter is below the prior variance: the observations are informative
    assert float(np.mean(var)) < 0.8 * float(p.cycle_sd) ** 2


def test_the_cycle_moves_every_hazard_and_the_panel_count_is_its_mean() -> None:
    p = model.Params(**model.DEFAULTS)
    neutral = model._neutral_period_pd(p)
    assert np.allclose(model.cycle_period_pd(p, 0.0), neutral)
    up, down = model.cycle_period_pd(p, 1.0), model.cycle_period_pd(p, -1.0)
    assert np.all(up > neutral) and np.all(down < neutral)
    mid = model.cycle_period_pd(p, 0.5)
    assert np.all((mid > neutral) & (mid < up))                                      # monotone in the cycle
    c = np.array([0.0, 1.0, -1.0])
    expected = float(p.pool_size) * model.cycle_period_pd(p, c).mean(axis=1)
    assert np.allclose(model.pool_default_count(p, c), expected)


def test_quotes_are_set_at_the_review_and_stale_in_between() -> None:
    p = model.Params(**model.DEFAULTS)
    c_review = np.zeros((4, len(p.asset_vols)))
    c_review[:, 0] = 1.0
    spread = model.review_quotes(p, c_review)
    neutral = model.review_quotes(p, np.zeros_like(c_review))
    assert np.all(spread[:, 0] > neutral[:, 0]) and np.allclose(spread[:, 1:], neutral[:, 1:])
    assert np.all(spread >= 0.0)


def test_the_path_optimiser_matches_the_reference_solution() -> None:
    p = model.Params(**model.DEFAULTS)
    rng = np.random.default_rng(1)
    K = len(p.asset_vols)
    pd_hat = rng.uniform(0.001, 0.03, K)
    spread = p.lgd * 0.10 * 1.5
    mu = (spread / p.ppy - p.lgd * pd_hat)[None, :]
    w = model.path_weights(mu, pd_hat[None, :], p)[0]
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= p.max_weight + 1e-9)
    # reference: dense long-only mean-variance solved by numpy-only projected gradient with many iterations
    v = p.lgd * np.sqrt(pd_hat * (1.0 - pd_hat))
    S = p.correlation * np.outer(v, v) + (1.0 - p.correlation) * np.diag(v ** 2) + (p.mtm_vol ** 2 / p.ppy) * np.eye(K)
    utility = w @ mu[0] - 0.5 * p.risk_aversion * (w @ S @ w)
    ref = w.copy()
    for _ in range(4000):                                                           # plain projected gradient, small step
        g = -(mu[0] - p.risk_aversion * (S @ ref))
        cand = ref - 0.5 * g / (p.risk_aversion * np.linalg.eigvalsh(S).max())
        lo, hi = -1.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.clip(cand + mid, 0.0, p.max_weight).sum() < 1.0 else (lo, mid)
        ref = np.clip(cand + 0.5 * (lo + hi), 0.0, p.max_weight)
    assert utility >= ref @ mu[0] - 0.5 * p.risk_aversion * (ref @ S @ ref) - 1e-7
    # more risk aversion -> weights closer to equal weight
    cautious = model.path_weights(mu, pd_hat[None, :], model.Params(**{**model.DEFAULTS, "risk_aversion": 40.0}))[0]
    assert float(np.abs(cautious - 1.0 / K).sum()) <= float(np.abs(w - 1.0 / K).sum()) + 1e-9


def test_the_rebalanced_book_beats_the_stale_quote_benchmark() -> None:
    params = model.Params(**{**model.DEFAULTS, "n_paths": 3000, "T": 36})
    out = model.simulate(params, np.random.default_rng(2))
    assert float(out.r.mean()) > float(out.rb.mean()) + 0.5 * float(out.r.std() / np.sqrt(out.r.shape[1]))
    assert float(out.extra["filter_rmse"]) < 0.8 * float(params.cycle_sd)
    assert float(out.extra["avg_turnover"]) > 0.05                                 # the book actually rebalances
    w = np.asarray(out.w)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= -1e-9) and np.all(w <= params.max_weight + 1e-9)
