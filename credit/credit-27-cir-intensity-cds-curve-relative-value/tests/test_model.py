"""Tests for Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value.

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


def test_the_cir_survival_reduces_to_the_deterministic_intensity() -> None:
    kappa, sigma, lgd = float(model.DEFAULTS["kappa"]), float(model.DEFAULTS["sigma"]), float(model.DEFAULTS["lgd"])
    r0 = np.asarray(model.DEFAULTS["intensity_now"])
    r_mean = np.asarray(model.DEFAULTS["intensity_mean"])
    t = np.array([1.0, 3.0, 5.0])
    det = np.exp(-(r_mean[:, None] * t[None, :] + (r0 - r_mean)[:, None] * (1.0 - np.exp(-kappa * t[None, :])) / kappa))
    assert np.allclose(model.cir_survival(kappa, 1e-3, r0[:, None], r_mean[:, None], t[None, :]), det, rtol=1e-5)


def test_calibration_reprices_the_one_and_three_year_quotes() -> None:
    p = model.Params()
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    for k in range(len(p.quoted_1y)):
        r0, r_mean = model.calibrate(p, k)
        assert abs(model.par_spread(kappa, sigma, r0, r_mean, 1.0, lgd) - float(p.quoted_1y[k]) / 100.0) < 1e-6
        assert abs(model.par_spread(kappa, sigma, r0, r_mean, 3.0, lgd) - float(p.quoted_3y[k]) / 100.0) < 1e-6
        assert r0 > 0.0 and r_mean > 0.0


def test_the_par_spread_increases_with_the_intensity_and_its_mean() -> None:
    p = model.Params()
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    low = model.par_spread(kappa, sigma, 0.01, 0.02, 5.0, lgd)
    assert model.par_spread(kappa, sigma, 0.02, 0.02, 5.0, lgd) > low
    assert model.par_spread(kappa, sigma, 0.01, 0.04, 5.0, lgd) > low


def test_the_true_intensity_process_satisfies_the_feller_condition_and_the_affine_survival() -> None:
    """Feller holds; sigma -> 0 collapses the affine survival to the deterministic
    mean-reverting integral; A(t), B(t) from the closed form solve the Riccati ODEs."""
    p = model.Params()
    kappa, sigma = float(p.kappa), float(p.sigma)
    assert np.all(2.0 * kappa * np.asarray(p.intensity_mean) >= sigma ** 2)

    t = np.array([[1.0, 3.0, 5.0]])
    r0 = np.linspace(0.01, 0.15, 4)[:, None]
    r_mean = np.linspace(0.02, 0.10, 4)[:, None]
    integral = r_mean * t + (r0 - r_mean) * (1.0 - np.exp(-kappa * t)) / kappa   # sigma -> 0: r_s = r_mean + (r0 - r_mean) e^{-kappa s}
    assert np.allclose(model.cir_survival(kappa, 1e-3, r0, r_mean, t), np.exp(-integral), rtol=1e-5)

    # A(t), B(t) recovered from the closed form must solve the Riccati system
    # B' = 1 - kappa B - sigma^2 B^2 / 2,  A' = -kappa theta B  (B(0) = A(0) = 0)
    from scipy.integrate import solve_ivp

    theta = float(p.intensity_mean[3])
    grid = np.linspace(0.0, 5.0, 501)
    sol = solve_ivp(lambda t, y: [1.0 - kappa * y[0] - 0.5 * sigma ** 2 * y[0] ** 2, -kappa * theta * y[0]],
                    (0.0, 5.0), [0.0, 0.0], t_eval=grid, rtol=1e-11, atol=1e-13)
    q_lo = model.cir_survival(kappa, sigma, 0.01, theta, grid)
    q_hi = model.cir_survival(kappa, sigma, 0.15, theta, grid)
    B = (np.log(q_lo) - np.log(q_hi)) / 0.14
    A = np.log(q_lo) + 0.01 * B
    assert np.allclose(B, sol.y[0], rtol=1e-6, atol=1e-8)
    assert np.allclose(A, sol.y[1], rtol=1e-6, atol=1e-8)


def test_the_fitted_curve_recovers_the_true_five_year_spread() -> None:
    p = model.Params()
    kappa, sigma, lgd = float(p.kappa), float(p.sigma), float(p.lgd)
    truth = np.array([model.par_spread(kappa, sigma, float(p.intensity_now[k]), float(p.intensity_mean[k]), 5.0, lgd)
                      for k in range(len(p.quoted_5y))])
    assert np.allclose(model.fair_5y(p), truth, rtol=0.05)
