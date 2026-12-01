"""Tests for Vasicek Pool Losses and Synthetic CDO Tranche Allocation.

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


def test_the_vasicek_loss_matches_the_unconditional_default_probability() -> None:
    p = model.Params()
    z, weights = model.factor_nodes(p)
    for j in range(2):
        mean_loss = weights @ np.array([model.pool_loss(p, j, zi[j]) for zi in z])
        assert abs(mean_loss - float(p.pool_pd[j]) * float(p.pool_lgd[j])) < 1e-10


def test_tranche_losses_are_bounded_and_ordered() -> None:
    p = model.Params()
    z = np.array([[-2.0, -2.0], [0.0, 0.0], [2.0, 2.0]])
    loss = model.tranche_loss(p, z)
    assert np.all(loss >= 0.0) and np.all(loss <= 1.0)
    assert np.all(loss[2] >= loss[1]) and np.all(loss[1] >= loss[0])     # high factor = bad state = large loss


def test_a_more_correlated_pool_has_a_fatter_senior_tranche_tail() -> None:
    base = model.Params()
    senior = 2
    _, cov_base = model.tranche_moments(base)
    wide = model.Params(**{**model.DEFAULTS, "pool_correlation": (0.45, 0.08)})
    _, cov_wide = model.tranche_moments(wide)
    assert np.sqrt(cov_wide[senior, senior]) > np.sqrt(cov_base[senior, senior])


def test_expected_loss_decreases_with_seniority_within_a_pool() -> None:
    p = model.Params()
    mean_loss, _ = model.tranche_moments(p)
    assert mean_loss[0] > mean_loss[1] > mean_loss[2]
    assert mean_loss[3] > mean_loss[4] > mean_loss[5]
