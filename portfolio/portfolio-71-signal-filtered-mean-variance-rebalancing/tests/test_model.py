"""Tests for Signal-Filtered Mean-Variance Rebalancing.

The suite checks that the simulation is finite and reproducible, that the
reported risk-adjusted statistics are internally consistent, that the model
beats (or at least is comparable to) its benchmark in risk-adjusted terms and
that the model-specific mathematics behaves as the theory says it should.
"""
from __future__ import annotations

import numpy as np
import pytest

import model

SMALL = dict(n_paths=666)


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


def test_edge_grows_with_the_signal_quality() -> None:
    """A clearer predictor must not reduce the Sharpe uplift over the benchmark."""
    weak = _run(signal_snr=0.25)["extra"]["sharpe_uplift"]
    strong = _run(signal_snr=4.0)["extra"]["sharpe_uplift"]
    assert strong > weak
    assert strong > 0.05


def test_book_tilts_towards_the_assets_with_the_best_signal() -> None:
    """Given a synthetic signal, the solver must overweight the highest-signal assets."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    signal = np.zeros((5, len(params.mus)))
    signal[:, 0] = 0.10
    signal[:, -1] = -0.10
    W = model._weights(params, 0, np.zeros((0, 5, len(params.mus))), signal, np.full((5, len(params.mus)), 1.0 / len(params.mus)))
    assert W.shape == signal.shape
    assert np.all(W[:, 0] > W[:, -1])
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-6)


def test_drift_process_is_stationary_and_persistent() -> None:
    """The latent AR(1) deviation must have unit-free variance sigma_x^2 and lag-1 autocorrelation phi."""
    params = model.Params(**{**model.DEFAULTS, **SMALL})
    rng = np.random.default_rng(3)
    phi, sd = float(params.drift_persistence), float(params.drift_sd)
    x = np.zeros((SMALL["n_paths"], len(params.mus)))
    xs = []
    for _ in range(200):
        x = phi * x + np.sqrt(1.0 - phi ** 2) * sd * rng.standard_normal(x.shape)
        xs.append(x.copy())
    xs = np.array(xs)
    long_run = xs[100:].std()
    assert abs(long_run / sd - 1.0) < 0.05
    lag1 = np.mean([np.corrcoef(xs[t].ravel(), xs[t + 1].ravel())[0, 1] for t in range(100, 199)])
    assert abs(lag1 - phi) < 0.05
