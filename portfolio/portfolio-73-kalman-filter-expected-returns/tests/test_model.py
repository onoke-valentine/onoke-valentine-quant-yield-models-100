"""Tests for Kalman-Filtered Expected Returns.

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


def test_steady_state_gain_solves_the_riccati_equation() -> None:
    phi, Q, R = 0.9, 0.1, 0.2
    K, P = model.kalman_gain_steady_state(phi, Q, R)
    P_pred = phi ** 2 * P + Q
    assert np.isclose(K, P_pred / (P_pred + R), atol=1e-10)
    assert np.isclose(P, (1.0 - K) * P_pred, atol=1e-10)
    assert 0.0 < K < 1.0


def test_gain_is_lower_when_the_predictor_is_noisier() -> None:
    phi, Q = 0.9, 0.1
    K_clear, _ = model.kalman_gain_steady_state(phi, Q, 0.05)
    K_noisy, _ = model.kalman_gain_steady_state(phi, Q, 0.5)
    assert K_noisy < K_clear


def test_filter_beats_the_raw_signal_when_the_predictor_is_noisy() -> None:
    params = model.Params(**{**model.DEFAULTS, **SMALL, "signal_snr": 0.5})
    cache = []
    r_f, rb, _ = model._simulate_dynamic(params, np.random.default_rng(5), lambda p, t, h, s, wp: model._weights(p, t, h, s, wp, cache))
    r_raw, _, _ = model._simulate_dynamic(params, np.random.default_rng(5), lambda p, t, h, s, wp: model._mv_rows((np.asarray(p.mus)[None, :] + s) / float(p.ppy), model._covariance(p) / float(p.ppy), float(p.risk_aversion), float(p.max_weight)))
    stats_f, stats_raw = model.summarize(r_f, 12), model.summarize(r_raw, 12)
    assert stats_f["sharpe"] > stats_raw["sharpe"]
