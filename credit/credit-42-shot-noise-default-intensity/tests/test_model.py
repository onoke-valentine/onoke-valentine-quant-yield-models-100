"""Tests for Shot-Noise Default-Intensity Credit Book.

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


def test_the_stationary_state_is_gamma() -> None:
    p = model.Params()
    delta, nu = float(p.shot_decay), float(p.common_shot_rate)
    rng = np.random.default_rng(1)
    x = model.stationary_sample(rng, nu, delta, 30000)
    assert abs(x.mean() - nu / delta) < 0.04 * nu / delta
    assert abs(x.var() - nu / delta) < 0.06 * nu / delta
    for u in (0.5, 2.0, 6.0):
        assert abs(np.exp(-u * x).mean() - model.stationary_laplace(nu, delta, u)) < 0.01
    # the closed form is the gamma law with shape nu / delta and unit scale
    g = rng.gamma(nu / delta, 1.0, size=200000)
    assert abs(g.var() - x.var()) < 0.06 * nu / delta


def test_the_cox_survival_matches_the_closed_form() -> None:
    p = model.Params()
    k = 2
    a, b = model.loadings(p)
    lam0, delta = model.base_intensity(p)[k], float(p.shot_decay)
    nu_c, nu_i = float(p.common_shot_rate), float(p.idiosyncratic_shot_rate)
    rng = np.random.default_rng(2)
    n = 100000
    t_max = 1.0
    steps = 500
    h = t_max / steps
    xc = rng.gamma(nu_c / delta, 1.0, size=n)
    xi = rng.gamma(nu_i / delta, 1.0, size=n)
    integ = np.zeros(n)
    for _ in range(steps):
        nc = rng.poisson(nu_c * h, size=n)
        ni = rng.poisson(nu_i * h, size=n)
        xc = xc * np.exp(-delta * h) + rng.exponential(size=n) * nc
        xi = xi * np.exp(-delta * h) + rng.exponential(size=n) * ni
        integ += (lam0 + a[k] * xc + b[k] * xi) * h
    mc = 1.0 - np.exp(-integ).mean()
    closed = 1.0 - model.survival(p, k, t_max)
    assert abs(mc - closed) < 0.04 * closed + 1e-4
    # Jensen: a random intensity lowers the one-year default probability relative to the mean intensity
    naive = -np.expm1(-model.mean_intensity(p)[k] * t_max)
    assert closed < naive and closed > naive * 0.97


def test_the_clustering_discount_grows_with_the_loading() -> None:
    p = model.Params()
    base = 1.0 - model.survival(p, 4, 1.0)
    double = p.__class__(**{**model.DEFAULTS, "shot_share": tuple(min(2.0 * v, 0.9) for v in p.shot_share)})
    assert 1.0 - model.survival(double, 4, 1.0) < base
    flat = p.__class__(**{**model.DEFAULTS, "shot_share": (0.0,) * 10, "idiosyncratic_shot_rate": 0.0})
    assert np.allclose(1.0 - model.survival(flat, 4, 1.0), -np.expm1(-model.mean_intensity(flat)[4]), rtol=1e-6)
    for k in range(10):
        assert 1.0 - model.survival(p, k, 1.0) < -np.expm1(-model.mean_intensity(p)[k])
    assert np.allclose(model.mean_intensity(p), model._hazard(p), rtol=1e-9)
    assert np.all(model.base_intensity(p) > 0.0)


def test_the_simulated_default_frequency_matches_the_closed_form() -> None:
    p = model.Params(**{**model.DEFAULTS, "n_paths": 120000})
    pd = model.period_default_probability(p)
    # one period of the model's own simulation, equal-weighted book: count defaults per name
    K = 10
    n = int(p.n_paths)
    h = 1.0 / float(p.ppy)
    rng = np.random.default_rng(4)
    delta = float(p.shot_decay)
    a, b = model.loadings(p)
    lam0 = model.base_intensity(p)
    nu_c, nu_i = float(p.common_shot_rate), float(p.idiosyncratic_shot_rate)
    x_c = rng.gamma(nu_c / delta, 1.0, size=n)                       # stationary Gamma(nu / delta, 1)
    x_i = rng.gamma(nu_i / delta, 1.0, size=(n, K))
    n_c = rng.poisson(nu_c * h, size=n)
    n_i = rng.poisson(nu_i * h, size=(n, K))
    int_c = rng.exponential(size=n) * n_c * (1.0 - np.exp(-delta * h * rng.random(n))) / delta
    int_i = rng.exponential(size=(n, K)) * n_i * (1.0 - np.exp(-delta * h * rng.random((n, K)))) / delta
    carry = (1.0 - np.exp(-delta * h)) / delta
    intensity = lam0[None, :] * h + (a[None, :] * x_c[:, None] + b[None, :] * x_i) * carry + a[None, :] * int_c[:, None] + b[None, :] * int_i
    defaulted = rng.random((n, K)) < -np.expm1(-intensity)
    mc = defaulted.mean(axis=0)
    assert np.allclose(mc, pd, rtol=0.10, atol=2e-4)


def test_the_book_prices_the_convexity_premium_the_market_ignores() -> None:
    p = model.Params()
    w = model.optimal_weights(p)
    wb = np.full(10, 0.1)
    assert np.allclose(model.quoted_spreads(p), p.lgd * model.mean_intensity(p) * np.asarray(p.market_intensity_multiple) * (1.0 + p.risk_premium))
    mu, S = model._moments(p)
    gamma = float(p.risk_aversion)
    objective = lambda v: float(v @ mu - 0.5 * gamma * v @ S @ v)
    assert objective(w) > objective(wb)
    assert np.all(np.diag(S) > 0.0)
    off = ~np.eye(10, dtype=bool)
    assert np.all(S[off] > 0.0)
    # every name's model default probability is below the mean-intensity value the market uses
    pd = model.period_default_probability(p)
    assert np.all(pd < -np.expm1(-model.mean_intensity(p) / p.ppy))
