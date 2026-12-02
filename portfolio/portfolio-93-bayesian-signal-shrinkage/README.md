# Mean-Variance on a Bayesian (Wiener) Shrunk Signal

**Model 93 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The signal models 71-77 take the observed predictor at face value.  This model does the Bayesian thing first: with a latent drift of known variance observed through noise of known variance, the posterior mean of the drift is the signal shrunk by snr^2 / (1 + snr^2) towards zero, the Wiener filter weight.  The mean-variance optimiser then runs on the shrunk forecast.  The shrinkage is a one-line change with a clean interpretation - how much of what you see should you believe - and the model reports the Sharpe cost of using the raw signal (over-confidence) by sweeping the shrinkage mode.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The latent deviation is $x_t \sim \mathcal{N}(0, \sigma_x^2)$ and the observed signal $s_t = x_t + \eta_t$ with "
"$\eta_t \sim \mathcal{N}(0, \sigma_x^2 / \mathrm{snr}^2)$, so the signal-to-noise ratio is $\mathrm{snr}$.  The posterior mean is

$$ \mathbb{E}[x_t \mid s_t] = \frac{\mathrm{snr}^2}{1 + \mathrm{snr}^2}\, s_t \equiv c\, s_t , $$

and the book is the capped long-only mean-variance solution for the forecast $\mu + c\, s_t$, "
"$\max_w (\mu + c s_t)^{\top} w - \tfrac{\gamma}{2} w^{\top} \Sigma w$ on $\{\mathbf{1}^{\top} w = 1, 0 \le w \le c_{\max}\}$.  "
"Using the raw signal ($c = 1$) over-states the information by the factor $(1 + \mathrm{snr}^2)$; the implied expected-return error is "
"then largest where the signal is largest, which is exactly where the optimiser concentrates.  The shrinkage-mode parameter $m$ scales $c$ to $m c$ so that the sweep shows the cost of both under- and over-confidence: $m = 0$ ignores the signal, $m = 1$ is the Bayesian weight and $m = (1 + \mathrm{snr}^2) / \mathrm{snr}^2 \approx 1.44$ is the raw signal."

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
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `shrinkage_mode` | `1.0` | Multiplier on the Wiener weight: 1 = Bayesian shrinkage, 0 = signal ignored, (1 + snr^2) / snr^2 = the raw signal taken at face value (over-confident), 2 = twice the Wiener weight. |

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
Mean-Variance on a Bayesian (Wiener) Shrunk Signal  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.88%    +8.43%    0.934    1.690     -2.82%     -8.61%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.370   yield +1.57 bps   vol -2.74 bps
vs benchmark          : alpha +3.36% p.a.   beta 0.685
model diagnostics     : active_share=0.530824, expected_return=0.0546708, sharpe_uplift=0.37009, wiener_weight=0.692308
hit rate (positive yr): 94.0%
BENCHMARK_JSON {"alpha": 0.033588, "ann_vol": 0.084301, "ann_yield": 0.078773, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.6854, "cvar95": -0.028189, "family": "portfolio", "hit_rate": 0.9405, "index": 93, "max_drawdown": -0.086055, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9344, "sharpe_uplift": 0.3701, "slug": "portfolio-93-bayesian-signal-shrinkage", "sortino": 1.6896, "title": "Mean-Variance on a Bayesian (Wiener) Shrunk Signal", "x_active_share": 0.530824, "x_expected_return": 0.054671, "x_sharpe_uplift": 0.37009, "x_wiener_weight": 0.692308}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       7.88%     8.43%    0.934
    11       7.85%     8.40%    0.935
    23       7.84%     8.45%    0.928
    41       7.73%     8.44%    0.915
    97       7.98%     8.42%    0.948
mean +/- sd      : 7.85% +/- 0.09%   Sharpe 0.932 +/- 0.012

[sensitivity] shrinkage_mode sweep (n_paths=2000)
shrinkage_mode   ann yield   ann vol   Sharpe
             0       4.98%     6.87%    0.725
           0.5       7.19%     7.70%    0.933
             1       7.79%     8.45%    0.921
           1.5       8.12%     9.03%    0.899
             2       8.34%     9.49%    0.879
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
7.88% with a Sharpe ratio of 0.93, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.37 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`shrinkage_mode`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `9` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Every signal model in this collection implicitly sets c = 1.  The Wiener weight is the right c when the signal noise is Gaussian with a known signal-to-noise ratio; at snr = 1.5 it is 0.69, so the raw-signal models act on a forecast deviation 45% larger than the posterior mean.  The effect on the Sharpe ratio is small but systematic - the optimiser's concentration on the noisiest part of the forecast is what the shrinkage removes.  Extensions: an estimated snr (the shrinkage then becomes empirical-Bayes), shrinkage of the *cross-section* of the signal towards its mean rather than towards zero, and the combination with the Kalman filter of model 73, which shrinks along the time dimension instead.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
