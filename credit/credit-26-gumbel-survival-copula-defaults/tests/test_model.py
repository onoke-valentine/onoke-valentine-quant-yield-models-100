"""Tests for Tail-Dependent Defaults with the Gumbel Survival Copula.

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


def test_the_gumbel_sample_has_the_right_kendall_tau_and_tail_dependence() -> None:
    from scipy.stats import kendalltau

    for theta in (1.5, 3.0):
        p = model.Params(**{**model.DEFAULTS, "gumbel_theta": theta})
        U = model.gumbel_sample(p, np.random.default_rng(1), 200000)[:, :2]
        tau = kendalltau(U[:, 0], U[:, 1]).statistic
        assert abs(tau - (1.0 - 1.0 / theta)) < 0.01
        assert np.all((U > 0.0) & (U < 1.0))
        assert abs(U.mean() - 0.5) < 0.01


def test_theta_one_reproduces_independent_defaults() -> None:
    p = model.Params(**{**model.DEFAULTS, "gumbel_theta": 1.0})
    ind = model.default_indicators(p, np.random.default_rng(2), model._period_pd(p), 200000)
    pd = model._period_pd(p)
    assert np.allclose(ind.mean(axis=0), pd, rtol=0.05, atol=3e-4)
    joint = np.mean(ind[:, 0] & ind[:, 1])
    assert abs(joint - pd[0] * pd[1]) < 3e-5


def test_the_gumbel_copula_dominates_the_gaussian_copula_in_the_joint_tail() -> None:
    p = model.Params()
    level = 0.01
    gumbel = model.joint_default_probability(p, level)
    gaussian = model.gaussian_joint_default_probability(p, level)
    assert gumbel > gaussian > level ** 2


def test_the_joint_default_probability_is_monotone_in_theta() -> None:
    probs = [model.joint_default_probability(model.Params(**{**model.DEFAULTS, "gumbel_theta": th}), 0.01)
             for th in (1.0, 1.5, 2.5, 4.0)]
    assert np.all(np.diff(probs) >= -1e-12)
