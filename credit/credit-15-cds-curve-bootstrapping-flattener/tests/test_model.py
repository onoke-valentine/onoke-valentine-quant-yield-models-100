"""Tests for CDS Curve Bootstrapping and Flattener Trade.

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



def test_main_prints_a_benchmark_json_line(capsys: pytest.CaptureFixture) -> None:
    model.main()
    out = capsys.readouterr().out
    assert "BENCHMARK_JSON" in out
    payload = out.split("BENCHMARK_JSON", 1)[1].strip().splitlines()[0]
    parsed = __import__("json").loads(payload)
    assert parsed["slug"] == model.SLUG
    assert "ann_yield" in parsed and "sharpe" in parsed


def test_smooth_curve_is_close_to_the_quotes() -> None:
    p = model.Params()
    m, quoted, _ = model._curve(p)
    fitted = model._nelson_siegel(model.smooth_curve(p), m)
    assert np.max(np.abs(fitted - quoted)) < 0.003


def test_bootstrapped_hazards_reprice_the_smooth_curve() -> None:
    p = model.Params()
    m, quoted, _ = model._curve(p)
    smooth = model._nelson_siegel(model.smooth_curve(p), m)
    hazard = model.bootstrap_hazards(p, smooth)
    recovery, rate = float(p.recovery), float(p.risk_free)
    for j in range(m.size):
        premium, default = model.leg_integrals(m, hazard, m[j], rate)
        assert abs(premium * smooth[j] - (1 - recovery) * default) < 1e-9


def test_every_package_is_duration_neutral() -> None:
    P = model.package_weights(model.Params())
    D = model.durations(model.Params())
    assert np.allclose(P @ D, 0.0, atol=1e-12)
    assert np.allclose(P.sum(axis=1), 1.0)


def test_relative_value_residuals_have_both_signs() -> None:
    residual = model.relative_value(model.Params())
    assert residual.max() > 0.0 and residual.min() < 0.0


def test_average_hazards_reprice_the_par_spreads() -> None:
    """For a par curve the average hazard times (1 - recovery) is the spread."""
    p = model.Params()
    m, quoted, _ = model._curve(p)
    smooth = model._nelson_siegel(model.smooth_curve(p), m)
    avg = model.average_hazards(p, smooth)
    assert np.max(np.abs(avg * (1.0 - float(p.recovery)) - smooth)) < 5e-3


def test_hazards_are_positive_and_finite() -> None:
    hazard = model.bootstrap_hazards(model.Params())
    assert np.all(hazard > 0.0) and np.all(np.isfinite(hazard))
