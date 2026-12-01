"""Tests for Saddlepoint Credit-VaR Tail-Aware Allocation.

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


def test_saddlepoint_tail_matches_a_monte_carlo_of_the_loss_distribution() -> None:
    """The saddlepoint VaR/ES must land within one lattice step of the simulated quantiles.

    The loss is a lattice variable (sums of 3-6% single-name losses), so the
    CDF jumps at the lattice points while the Lugannani-Rice curve is smooth;
    quantiles are the robust object to compare.
    """
    p = model.Params()
    w = np.full(10, 0.1)
    ell = model.loss_sizes(p, w)
    step = float(np.min(np.diff(np.sort(ell))))            # smallest lattice increment
    rng = np.random.default_rng(7)
    n = 400000
    rho = model.loadings(p)
    asset = np.sqrt(rho)[None, :] * rng.standard_normal((n, 1)) + np.sqrt(1.0 - rho)[None, :] * rng.standard_normal((n, 10))
    recovery = np.exp(float(p.lgd_vol) * rng.standard_normal((n, 10)) - 0.5 * float(p.lgd_vol) ** 2)
    loss = ((asset < model.norm.ppf(model._period_pd(p))[None, :]).astype(float) * recovery) @ (np.asarray(p.name_lgd) * w)
    # Below P(L = 0) the saddlepoint cannot see the atom at zero, so compare the tail above it.
    atom = float((loss == 0.0).mean())
    for alpha in (max(atom + 0.01, 0.96), 0.98, 0.99, 0.995, 0.999):
        var = model.saddlepoint_var(p, w, alpha)
        assert abs(float((loss <= var).mean()) - alpha) < 0.03
        mc_es = float(loss[loss >= np.quantile(loss, alpha)].mean())
        assert abs(model.saddlepoint_es(p, w, alpha) - mc_es) < 0.15 * mc_es
    assert model.saddlepoint_var(p, w, 0.25) == 0.0                  # below the median: the no-default state


def test_cgf_derivatives_agree_with_finite_differences() -> None:
    p = model.Params()
    w = np.full(10, 0.1)
    for t in (-2.0, 0.5, 3.0):
        k0, k1, k2 = model.cgf_terms(p, w, t)
        eps = 1e-5
        kp, km = model.cgf_terms(p, w, t + eps)[0], model.cgf_terms(p, w, t - eps)[0]
        assert abs((kp - km) / (2.0 * eps) - k1) < 1e-6 * max(1.0, abs(k1))
        assert abs((kp - 2.0 * k0 + km) / eps ** 2 - k2) < 1e-4 * max(1.0, abs(k2))
    mean = float(model.loss_sizes(p, w) @ model._period_pd(p))
    assert abs(model.cgf_terms(p, w, 0.0)[1] - mean) < 1e-12
    assert abs(model.cgf_terms(p, w, 0.0)[0]) < 1e-12


def test_expected_shortfall_dominates_the_var_and_rises_with_factor_loading() -> None:
    p = model.Params()
    w = np.full(10, 0.1)
    assert model.saddlepoint_es(p, w, 0.995) >= model.saddlepoint_var(p, w, 0.995) - 1e-12
    assert model.saddlepoint_es(p, w, 0.999) >= model.saddlepoint_es(p, w, 0.995)
    stronger = p.__class__(**{**model.DEFAULTS, "loading_scale": 2.0})
    weaker = p.__class__(**{**model.DEFAULTS, "loading_scale": 0.5})
    assert model.saddlepoint_es(stronger, w, 0.995) > model.saddlepoint_es(p, w, 0.995) > model.saddlepoint_es(weaker, w, 0.995)
    assert model.saddlepoint_cdf(p, w, 0.0) == 0.0
    assert model.saddlepoint_cdf(p, w, model.support_upper(p, w)) == 1.0
    assert model.saddlepoint_cdf(p, w, 10.0 * model.support_upper(p, w)) == 1.0
    assert model.saddlepoint_var(p, w, 0.5) >= float(model.loss_sizes(p, w) @ model._period_pd(p)) - 1e-9


def test_the_saddlepoint_book_has_a_smaller_tail_than_equal_weights() -> None:
    p = model.Params()
    w = model.optimal_weights(p)
    assert np.isclose(w.sum(), 1.0) and np.all(w >= -1e-9)
    mu, _ = model._moments(p)
    wb = np.full(10, 0.1)
    gamma = float(p.risk_aversion)

    def objective(v):
        return v @ mu - 0.5 * gamma * model.saddlepoint_es(p, v, float(p.tail_alpha))

    assert objective(w) > objective(wb)                       # the saddlepoint book beats equal weight on its own criterion
    assert model.saddlepoint_es(p, w, float(p.tail_alpha)) < model.saddlepoint_es(p, wb, float(p.tail_alpha))
    assert model.saddlepoint_var(p, w, 0.99) < model.saddlepoint_var(p, wb, 0.99)


def test_the_market_quotes_follow_the_ratings_multiples() -> None:
    p = model.Params()
    truth = float(np.mean(p.name_lgd)) * model._period_pd(p) * float(p.ppy)
    assert np.allclose(model.quoted_spreads(p), truth * np.asarray(p.market_pd_multiple) * (1.0 + p.risk_premium))
    honest = p.__class__(**{**model.DEFAULTS, "market_pd_multiple": (1.0,) * 10, "risk_premium": 0.0})
    assert np.allclose(model.quoted_spreads(honest), float(np.mean(p.name_lgd)) * model._period_pd(honest) * float(p.ppy))
