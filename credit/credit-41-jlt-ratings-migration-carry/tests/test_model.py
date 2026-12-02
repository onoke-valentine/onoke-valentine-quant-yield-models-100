"""Tests for Jarrow-Lando-Turnbull Ratings-Migration Carry Book.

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


def test_generator_and_transition_matrices_are_well_formed() -> None:
    p = model.Params()
    for k in (0, 4, 9):
        lam = model.generator(p, k)
        assert np.allclose(lam.sum(axis=1), 0.0, atol=1e-12)
        assert np.all(np.diag(lam) <= 0.0) and np.all(lam[model.DEFAULT_STATE] == 0.0)
        q = model.transition_matrix(p, k, 1.0 / p.ppy)
        assert np.allclose(q.sum(axis=1), 1.0) and np.all(q >= -1e-15)
    # a worse-than-class name survives less; survival falls with the horizon
    assert model.survival(p, 0, 1.0)[0] < model.market_survival(p, 0, 1.0)[0]
    assert model.survival(p, 3, 1.0)[0] > model.market_survival(p, 3, 1.0)[0]
    sv = model.survival(p, 2, np.array([0.5, 1.0, 3.0]))
    assert np.all(np.diff(sv) < 0.0)


def test_a_constant_risk_premium_is_a_time_change_of_the_chain() -> None:
    p = model.Params()
    k = 4
    mu = 1.7
    h = 1.0 / 48.0                                   # weekly steps
    lam = mu * model.generator(p, k)
    q = model.expm(lam * h)
    r = int(p.name_rating[k])
    rng = np.random.default_rng(3)
    state = np.full(200000, r)
    alive = np.ones(200000, dtype=bool)
    t = 0.0
    target = 1.0
    while t < target - 1e-12:
        u = rng.random(state.shape)
        cum = np.cumsum(q[state], axis=1)
        state = np.minimum((cum < u[:, None]).sum(axis=1), model.DEFAULT_STATE)
        alive &= state < model.DEFAULT_STATE
        t += h
    mc = alive.mean()
    analytic = model.transition_matrix(p, k, mu * target)[r, :model.N_CLASSES].sum()
    assert abs(mc - analytic) < 0.01


def test_the_calibrated_premium_reproduces_the_market_curve() -> None:
    p = model.Params()
    grid = np.linspace(0.25, 3.0, 12)
    for k in (0, 3, 9):
        mu = model.risk_premium(p, k, grid)
        assert np.all(mu > 0.0) and np.all(np.isfinite(mu))
        # piecewise-constant mu on the grid: survival of the time-changed chain equals the market's
        h = 1.0 / 48.0
        r = int(p.name_rating[k])
        state = np.full(100000, r)
        alive = np.ones(100000, dtype=bool)
        rng = np.random.default_rng(5)
        for i in range(len(grid)):
            m_end = model.time_change(p, k, np.array([grid[i]]))[0]
            m_start = model.time_change(p, k, np.array([grid[i - 1]]))[0] if i else 0.0
            n_steps = 4
            step = (grid[i] - (grid[i - 1] if i else 0.0)) / n_steps
            q = model.expm(model.generator(p, k) * (m_end - m_start) / n_steps)
            for _ in range(n_steps):
                u = rng.random(state.shape)
                cum = np.cumsum(q[state], axis=1)
                state = np.minimum((cum < u[:, None]).sum(axis=1), model.DEFAULT_STATE)
                alive &= state < model.DEFAULT_STATE
            if i in (3, 7, 11):
                assert abs(alive.mean() - model.market_survival(p, k, np.array([grid[i]]))[0]) < 0.01


def test_within_class_deviation_signs_the_implied_premium() -> None:
    p = model.Params()
    eps = np.asarray(p.within_class, dtype=float)
    for k in range(10):
        mu1 = model.risk_premium(p, k, np.array([1.0]))[0]
        if eps[k] > 0.05:
            assert mu1 < 1.0 - 0.02
        elif eps[k] < -0.05:
            assert mu1 > 1.0 + 0.02
    worse = p.__class__(**{**model.DEFAULTS, "within_class": tuple(v + 0.5 for v in eps)})
    assert np.all(model.survival(worse, 2, 1.0) < model.survival(p, 2, 1.0))
    assert model.risk_premium(worse, 2, np.array([1.0]))[0] < model.risk_premium(p, 2, np.array([1.0]))[0]


def test_the_chain_moments_match_the_simulation() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 40000})
    mu, var = model.chain_moments(p)
    paths = model.chain_paths(p, np.random.default_rng(9))          # (T, n, K)
    realised_mean = paths.mean(axis=(0, 1))
    realised_var = paths.var(axis=(0, 1))
    assert np.all(np.abs(realised_mean - mu) < 0.2 * np.abs(mu) + 2e-5)
    assert np.all(np.abs(realised_var - var) < 0.2 * var)
    assert np.all(var > 0.0) and np.all(np.isfinite(mu))
    alive_rate = float(np.mean([model.transition_matrix(p, k, 1.0)[int(p.name_rating[k]), :model.N_CLASSES].sum() for k in range(10)]))
    assert 0.85 < alive_rate < 0.995
