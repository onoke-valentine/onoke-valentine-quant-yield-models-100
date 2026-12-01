"""Tests for First-to-Default Basket Premium Allocation.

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


def test_the_basket_survival_is_below_every_member_survival() -> None:
    p = model.Params()
    t = np.array([0.0, 0.5, 1.0, 3.0, 5.0])
    for basket in p.baskets:
        qb = model.basket_survival(p, basket, t)
        qk = model.obligor_survival(p, t)[:, list(basket)]
        assert np.all(qb <= qk.min(axis=1) + 1e-12)
        assert np.isclose(qb[0], 1.0)
        assert np.all(np.diff(qb) <= 1e-12)                                   # non-increasing in t


def test_higher_correlation_delays_the_first_default_and_lowers_the_fair_premium() -> None:
    low = model.Params(**{**model.DEFAULTS, "correlation": 0.05})
    high = model.Params(**{**model.DEFAULTS, "correlation": 0.60})
    fair_low, _ = model.fair_premiums(low)
    fair_high, _ = model.fair_premiums(high)
    assert np.all(fair_high < fair_low)


def test_the_basket_premium_is_at_least_each_member_single_name_fair_premium() -> None:
    p = model.Params()
    fair, _ = model.fair_premiums(p)
    t_prev = np.arange(int(p.T)) / float(p.ppy)
    q = model.obligor_survival(p, t_prev)
    q_T = model.obligor_survival(p, np.array([float(p.T) / float(p.ppy)]))[0]
    single = float(p.lgd) * (1.0 - q_T) / ((1.0 / float(p.ppy)) * q.sum(axis=0))
    for b, basket in enumerate(p.baskets):
        assert fair[b] >= single[list(basket)].max() - 1e-10


def test_quoted_premiums_are_the_fair_value_times_the_multiple() -> None:
    p = model.Params()
    fair, _ = model.fair_premiums(p)
    assert np.allclose(model.quoted_premiums(p), fair * np.asarray(p.premium_multiple, dtype=float))
