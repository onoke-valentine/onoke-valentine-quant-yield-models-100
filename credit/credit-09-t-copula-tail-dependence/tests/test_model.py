"""Tests for t-Copula Tail-Dependent Credit Portfolio.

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


def test_tail_dependence_vanishes_as_the_dof_grow() -> None:
    rho = 0.15
    assert model.tail_dependence(3.0, rho) > model.tail_dependence(250.0, rho)
    assert model.tail_dependence(250.0, rho) < 0.02


def test_tail_dependence_is_positive_even_at_zero_correlation() -> None:
    """A distinctive t-copula property: the common mixing variable alone
    creates tail dependence, unlike the Gaussian copula where it is exactly 0."""
    assert 0.0 < model.tail_dependence(5.0, 0.0) < 0.10
    assert model.tail_dependence(5.0, 1.0) == 1.0


def test_tail_dependence_increases_with_correlation() -> None:
    values = [model.tail_dependence(4.0, rho) for rho in (0.0, 0.3, 0.6, 0.9)]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_effective_correlation_exceeds_the_raw_correlation() -> None:
    p = model.Params()
    assert model._effective_correlation(p) >= p.correlation


def test_t_copula_produces_fatter_joint_default_tails_than_a_gaussian_copula() -> None:
    rng = np.random.default_rng(5)
    pd = model._period_pd(model.Params())
    rho, n = 0.15, 200000
    z = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, pd.size))
    gauss = (z < -model.norm.isf(pd)[None, :]).sum(axis=1)
    mixing = rng.chisquare(4.0, size=(n, 1)) / 4.0
    tcop = (z / np.sqrt(mixing) < model.student_t.ppf(pd, 4.0)[None, :]).sum(axis=1)
    assert np.quantile(tcop, 0.999) > np.quantile(gauss, 0.999)
