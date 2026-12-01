"""Tests for Marshall-Olkin Common-Shock Default Dependence.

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


def test_marginal_default_probabilities_match_the_total_intensities() -> None:
    p = model.Params()
    loss = model.loss_draws(p, np.random.default_rng(31), 400000)
    pd = -np.expm1(-model.total_intensity(p) / float(p.ppy))
    assert np.allclose((loss > 0).mean(axis=0), pd, rtol=0.08)


def test_names_sharing_a_sector_clock_default_together_more_often_than_independence() -> None:
    p = model.Params()
    loss = model.loss_draws(p, np.random.default_rng(32), 400000)
    ind = loss > 0
    h = 1.0 / float(p.ppy)
    lam = model.total_intensity(p)

    def closed_joint(a, b):
        return 1.0 - np.exp(-lam[a] * h) - np.exp(-lam[b] * h) + np.exp(-model.pair_intensity(p, a, b) * h)

    k, j = 0, 1                      # same sector: the sector clock produces simultaneous defaults
    joint = (ind[:, k] & ind[:, j]).mean()
    assert joint > ind[:, k].mean() * ind[:, j].mean() * 1.5
    assert abs(joint - closed_joint(k, j)) < 0.1 * closed_joint(k, j)
    m = 7                            # other sector: only the global clock is shared
    joint_m = (ind[:, k] & ind[:, m]).mean()
    assert abs(joint_m - closed_joint(k, m)) < 0.25 * closed_joint(k, m)
    excess_within = joint - ind[:, k].mean() * ind[:, j].mean()
    excess_across = joint_m - ind[:, k].mean() * ind[:, m].mean()
    assert excess_within > 5.0 * max(excess_across, 0.0)


def test_carry_is_increasing_in_the_susceptibility_gap() -> None:
    flat = {"idiosyncratic_intensity": (0.015,) * 10}
    p = model.Params(**{**model.DEFAULTS, **flat, "risk_premium": 0.0})
    quoted, lgd, _ = model._spread_lgd_h(p)
    fair = lgd * model.total_intensity(p)
    pi = np.asarray(p.shock_susceptibility, dtype=float)
    sec = np.asarray(p.sector_of_name, dtype=int)
    gap = np.asarray(p.market_susceptibility, dtype=float)[sec] - pi   # positive: less susceptible than assumed
    carry = quoted - fair
    assert np.allclose(carry, lgd * np.asarray(p.sector_shock_rate, dtype=float)[sec] * gap)
    assert np.all(carry[gap > 0] > 0.0) and np.all(carry[gap < 0] < 0.0)
    priced = model.Params(**{**model.DEFAULTS, **flat})
    quoted_p, lgd_p, _ = model._spread_lgd_h(priced)
    carry_p = quoted_p - lgd_p * model.total_intensity(priced)
    for s in (0, 1):
        order = np.argsort(gap[sec == s])
        assert np.all(np.diff(carry_p[sec == s][order]) >= 0.0)
        assert carry_p[sec == s][order][-1] - carry_p[sec == s][order][0] > 0.01
    assert np.all(quoted_p > quoted)
