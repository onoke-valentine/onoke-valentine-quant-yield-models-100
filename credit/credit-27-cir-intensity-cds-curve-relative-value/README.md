# Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value

**Model 27 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Fits a Cox–Ingersoll–Ross default intensity to the 1-year and 3-year CDS
quotes of every name with the affine survival probability, prices the 5-year
premium off the fitted curve and sells protection where the quoted 5-year
spread is richest relative to the model. Defaults are simulated from the
exact non-central chi-square transition of the intensity, so the realised
losses come from the same stochastic-intensity world the model prices.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**CIR intensity.** The default intensity of name $k$ follows

$$
dr_t = \kappa\,(\bar r - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t,
$$

and the survival probability is affine in the current intensity,
$Q(0,t) = e^{A(t) - B(t)\,r_0}$ with $\gamma = \sqrt{\kappa^2 + 2\sigma^2}$ and

$$
B(t) = \frac{2(e^{\gamma t}-1)}{(\gamma+\kappa)(e^{\gamma t}-1)+2\gamma},
\qquad
A(t) = \frac{2\kappa\bar r}{\sigma^2}\ln\frac{2\gamma e^{(\kappa+\gamma)t/2}}{(\gamma+\kappa)(e^{\gamma t}-1)+2\gamma}.
$$

**Par spread.** With continuous premiums the par CDS spread of maturity $T$ is

$$
s(T) = \delta\,\frac{1 - Q(0,T)}{\int_0^T Q(0,t)\,dt},
$$

the integral being evaluated with Gauss–Legendre quadrature. For $\sigma \to 0$ this
reduces to the deterministic-intensity spread.

**Calibration and relative value.** For every name the pair $(r_0, \bar r)$ is
solved so that the model reprices the quoted 1-year and 3-year spreads (a
two-dimensional root solve in log-parameters, both spreads being monotone in
$r_0$ and $\bar r$). The fitted curve prices the 5-year spread
$s^{\text{fair}}_5$, and the richness of the name is $s^{\text{quoted}}_5 - s^{\text{fair}}_5$.

**Allocation and simulation.** Selling 5-year protection earns the quoted
spread and pays the realised default losses, so $\mu_k = (s^{\text{quoted}}_{5,k} - s^{\text{fair}}_{5,k})h$,
with the loss covariance from a fixed-seed simulation. The simulation evolves
the intensities with the exact transition $r_{t+h} = c\,\chi'^2_d(\lambda_c)$,
$c = \frac{\sigma^2}{4\kappa}(1-e^{-\kappa h})$, $d = 4\kappa\bar r/\sigma^2$,
$\lambda_c = \frac{4\kappa e^{-\kappa h}}{\sigma^2(1-e^{-\kappa h})}\,r_t$, and draws the
defaults from a Gaussian copula with conditional probabilities
$1 - e^{-r_{k,t} h}$.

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
| `n_paths` | `10000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `60` | Number of simulated periods (horizon = `T / ppy` years). |
| `kappa` | `1.2` | Mean-reversion speed of every default intensity, per year. |
| `sigma` | `0.15` | Volatility coefficient of every default intensity (Cox-Ingersoll-Ross diffusion). |
| `lgd` | `0.45` | Loss given default. |
| `intensity_now` | `(0.012, 0.045, 0.02, 0.07, 0.008, 0.11, 0.03, 0.15)` | Current default intensity of every name, per year (the simulated truth). |
| `intensity_mean` | `(0.015, 0.03, 0.025, 0.05, 0.01, 0.08, 0.03, 0.12)` | Long-run default intensity of every name, per year (the simulated truth). |
| `quoted_1y` | `(0.595, 1.759, 0.982, 2.828, 0.389, 4.43, 1.334, 6.186)` | Quoted 1-year CDS spread of every name, in percent (used for calibration). |
| `quoted_3y` | `(0.642, 1.514, 1.058, 2.442, 0.432, 3.931, 1.357, 5.774)` | Quoted 3-year CDS spread of every name, in percent (used for calibration). |
| `quoted_5y` | `(1.342, 1.814, 2.12, 2.539, 1.105, 3.569, 2.245, 5.579)` | Quoted 5-year CDS spread of every name, in percent (the traded maturity). |
| `correlation` | `0.15` | Asset correlation of the Gaussian copula linking the defaults given the intensities. |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `5.0` | Mean-variance risk aversion. |
| `max_weight` | `0.35` | Long-only position cap per name. |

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
Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.79%    +2.32%    0.342    0.415     -3.42%     -4.38%
benchmark (equal wt)       +0.38%    +3.36%    0.114    0.125     -3.71%     -7.59%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.228   yield +0.41 bps   vol -1.04 bps
vs benchmark          : alpha +0.64% p.a.   beta 0.441
model diagnostics     : average_intensity_weighted=0.0184183, fair_5y_weighted=0.00837669, quoted_5y_weighted=0.0164131, richness_weighted=0.00803643
hit rate (positive yr): 74.2%
BENCHMARK_JSON {"alpha": 0.006379, "ann_vol": 0.023164, "ann_yield": 0.00792, "benchmark_ann_vol": 0.033602, "benchmark_ann_yield": 0.003838, "benchmark_cvar95": -0.037102, "benchmark_sharpe": 0.1142, "beta": 0.4405, "cvar95": -0.034177, "family": "credit", "hit_rate": 0.7425, "index": 27, "max_drawdown": -0.043769, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3419, "sharpe_uplift": 0.2277, "slug": "credit-27-cir-intensity-cds-curve-relative-value", "sortino": 0.4149, "title": "Cox\u2013Ingersoll\u2013Ross Intensity Curves and CDS Relative Value", "x_average_intensity_weighted": 0.018418, "x_fair_5y_weighted": 0.008377, "x_quoted_5y_weighted": 0.016413, "x_richness_weighted": 0.008036}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.77%     2.34%    0.329
    11       0.76%     2.36%    0.319
    23       0.74%     2.39%    0.308
    41       0.81%     2.28%    0.356
    97       0.80%     2.31%    0.345
mean +/- sd      : 0.77% +/- 0.03%   Sharpe 0.332 +/- 0.019

[sensitivity] kappa sweep (n_paths=4000)
         kappa   ann yield   ann vol   Sharpe
           0.5       0.78%     2.35%    0.334
           1.2       0.77%     2.34%    0.329
             2       0.77%     2.38%    0.323
             3       0.74%     2.42%    0.306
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
0.79% with a Sharpe ratio of 0.34, against
0.38% and 0.11 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`kappa`) to show how the yield/risk trade-off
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

The 5-year quote is the traded maturity and carries a name-specific
richness; the 1- and 3-year quotes are near fair. The simulated truth uses
the exact chi-square transition, so the realised expected loss equals the
model's fair spread up to the rolling-book discretisation.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
