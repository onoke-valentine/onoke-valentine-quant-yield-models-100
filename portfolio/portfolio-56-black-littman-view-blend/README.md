# Dynamic Black-Littman View Blend

**Model 56 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

A monthly-rebalanced mean-variance book whose expected returns are the Black-Littman posterior: a static equilibrium prior implied by the benchmark holdings, blended with one absolute view per asset whose target is a noisy predictor of the current drift in expected returns.  The posterior puts the right weight on the predictor given its noise; the equal-weight benchmark ignores the predictor, and the Sharpe uplift grows as the views are trusted more.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The prior is the equilibrium return vector implied by the benchmark holdings $w_b = \mathbf{1}/K$,
$\pi = \delta\,\Sigma w_b$, with prior covariance $\tau\Sigma$.  Every period the model holds
one absolute view per asset, $P = I$, with target $q_t = \mu + s_t$ where $s_t$ is the noisy
predictor of the latent drift $x_t$ (an AR(1) deviation in expected returns, as in model 71),
and view uncertainty

$$ \Omega = \kappa\,\Big(\frac{\sigma_x}{\mathrm{snr}}\Big)^{2} I_K , $$

i.e. $\kappa$ times the predictor's own noise variance.  The Black-Littman posterior mean is

$$ \mu^{BL}_t = \Big[(\tau\Sigma)^{-1} + \Omega^{-1}\Big]^{-1}
\Big[(\tau\Sigma)^{-1}\pi + \Omega^{-1}q_t\Big] , $$

and the book is the capped long-only mean-variance portfolio for $(h\mu^{BL}_t, h\Sigma)$,
re-solved every period.  The posterior is an affine function of the view targets,
$\mu^{BL}_t = (I - G)\,\pi + G\,q_t$ with gain $G = \Omega^{-1}(\tau\Sigma)^{-1}$ suitably
normalised: $\kappa \to \infty$ gives the static equilibrium book, $\kappa \to 0$ gives full
confidence in the predictor.  Because the views are unbiased for the realised drift, the
Sharpe uplift over the benchmark is increasing in the confidence placed in them.  The benchmark
is the equal-weighted book on identical shocks and identical realised drift.

**How the risk-adjusted yield is computed.**  Let $r_{t,n}$ be the return of
the model strategy in period $t$ of scenario $n$ and $\bar r_{t,n}$ the return
of the equal-weighted benchmark on the *same* scenario.  With $h = 1/\text{ppy}$
and $T$ periods, the annualised yield of a scenario is
$y_n = \left(\prod_{t=1}^{T}(1+r_{t,n})\right)^{\text{ppy}/T} - 1$ and the
reported statistics are
$\bar y = \mathbb{E}[y_n]$, $\sigma = \mathbb{E}[\sqrt{\text{ppy}}\,\mathrm{sd}(r_{\cdot,n})]$,
$\mathrm{Sharpe} = \bar y/\sigma$, $\mathrm{CVaR}_{95} = \mathbb{E}[y_n \mid y_n \le q_{05}(y)]$
and $\mathrm{MaxDD} = \mathbb{E}[\min_t (P_t/\max_{s\le t} P_s - 1)]$ with $P_t$ the
compounded path.  The headline risk-adjusted yield is the Sharpe ratio, and the
*uplift* is $\mathrm{Sharpe}_{\text{model}} - \mathrm{Sharpe}_{\text{benchmark}}$.

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `n_paths` | `2000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `36` | Number of simulated periods (horizon = `T / ppy` years). |
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `8.0` | Risk aversion gamma of the final mean-variance step on the posterior. |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `delta` | `3.0` | Risk aversion of the equilibrium prior: pi = delta * Sigma * w_bench. |
| `tau` | `0.05` | Scaling of the prior covariance (tau * Sigma). |
| `view_uncertainty` | `1.0` | View uncertainty relative to the predictor's noise variance: Omega = view_uncertainty * (drift_sd / signal_snr)^2 I. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
python run_simulation.py        # base case + robustness + sensitivity sweep
pytest -q                       # run the test-suite
```

Requires Python 3.9+ with NumPy and SciPy only.

## Benchmark output

Captured verbatim from `python run_simulation.py` (seed `7`, deterministic):

```text
Dynamic Black-Littman View Blend  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.50%    +8.23%    0.911    1.642     -2.93%     -8.47%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.347   yield +1.20 bps   vol -2.94 bps
vs benchmark          : alpha +3.02% p.a.   beta 0.682
model diagnostics     : active_share=0.498224, expected_return=0.0535077, sharpe_uplift=0.347001, view_gain=0.39056
hit rate (positive yr): 92.8%
BENCHMARK_JSON {"alpha": 0.030188, "ann_vol": 0.082326, "ann_yield": 0.075028, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.6816, "cvar95": -0.029343, "family": "portfolio", "hit_rate": 0.9285, "index": 56, "max_drawdown": -0.084672, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9113, "sharpe_uplift": 0.347, "slug": "portfolio-56-black-littman-view-blend", "sortino": 1.6421, "title": "Dynamic Black-Littman View Blend", "x_active_share": 0.498224, "x_expected_return": 0.053508, "x_sharpe_uplift": 0.347001, "x_view_gain": 0.39056}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.40%     8.27%    0.895
    11       7.43%     8.24%    0.902
    23       7.37%     8.26%    0.893
    41       7.47%     8.27%    0.903
    97       7.52%     8.25%    0.911
mean +/- sd      : 7.44% +/- 0.06%   Sharpe 0.901 +/- 0.007

[sensitivity] view_uncertainty sweep (n_paths=4000)
view_uncertainty   ann yield   ann vol   Sharpe
           0.1       8.11%     9.03%    0.899
           0.3       7.98%     8.90%    0.897
             1       7.40%     8.27%    0.895
             3       6.31%     7.30%    0.865
            10       5.12%     6.36%    0.804
```

### Reading the benchmark

| Quantity | Meaning |
| --- | --- |
| `ann yield` | Annualised yield of the strategy, averaged over all scenarios. |
| `ann vol` | Annualised volatility of the period returns. |
| `Sharpe` | Yield per unit of volatility — the headline risk-adjusted yield. |
| `Sortino` | Yield per unit of *downside* volatility. |
| `CVaR95` | Expected annualised yield in the worst 5% of scenarios. |
| `MaxDD` | Expected maximum peak-to-trough drawdown of a scenario path. |
| `alpha` / `beta` | Annualised intercept and slope of the strategy's period returns regressed on the benchmark. |

**Headline result: the model strategy earns an annualised yield of
7.50% with a Sharpe ratio of 0.91, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.35 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`view_uncertainty`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `12` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
| `requirements.txt` | Runtime and test dependencies (NumPy, SciPy, pytest). |
| `pyproject.toml` | Packaging metadata and pytest configuration. |
| `LICENSE` | MIT. |

## Using the model programmatically

```python
import model

result = model.evaluate(model.Params(n_paths=50_000))
print(result["stats"]["ann_yield"], result["stats"]["sharpe"])
print(result["extra"])            # model-specific diagnostics (PD, EL, capital, ...)
```

## Testing

```bash
pytest -q
```

The suite is deterministic (fixed seeds) and runs in a few seconds.

## Notes, limits and extensions

This is Black-Littman with time-varying views: the equilibrium prior is static, the views are refreshed every period from the predictor.  The posterior gain on the predictor is the Bayesian one given the stated view uncertainty, so the sweep over `view_uncertainty` is also a lesson in calibration: claiming more precision than the predictor has is only harmless here because the views are unbiased; with biased views it would be costly.  Extensions: relative views, an Omega estimated from the predictor's track record, and a prior from a market-cap benchmark.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
