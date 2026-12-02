# CDS Curve Bootstrapping and Flattener Trade

**Model 15 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Bootstraps the piecewise-constant hazard term structure from a CDS
curve, measures how far each quoted maturity sits from a smooth Nelson-Siegel
fit, and packages the mispricing into duration-neutral flattener trades: long
the cheap maturity, short the long end, zero net duration. Notional is then
allocated across the packages by mean-variance optimisation, so the
risk-adjusted yield comes from the curve rather than from directional spread
exposure.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Smooth curve and relative value.** A Nelson-Siegel curve

$$
s(m) = \beta_0 + \beta_1\frac{1-e^{-m/\tau}}{m/\tau}
+ \beta_2\left[\frac{1-e^{-m/\tau}}{m/\tau} - e^{-m/\tau}\right]
$$

is fitted to the quoted par spreads by least squares. The relative-value
residual of maturity $j$ is $\epsilon_j = \tilde s_j - s(m_j)$, positive when
the market pays more than the smooth curve implies (cheap).

**Hazard bootstrapping.** With recovery $\delta$, discount rate $r$ and
piecewise-constant hazards $\lambda_i$ on $[T_{i-1},T_i]$ the survival
probability is $Q(t)=\exp\big(-\sum_i\lambda_i(t-T_{i-1})^+\big)$ and the two
legs of a par CDS of maturity $T_j$ satisfy

$$
s_j \sum_{i\le j}\int_{T_{i-1}}^{T_i} e^{-rt}Q(t)\,dt
= (1-\delta)\sum_{i\le j}\lambda_i\int_{T_{i-1}}^{T_i} e^{-rt}Q(t)\,dt ,
$$

where each integral has the closed form
$\frac{1-e^{-(r+\lambda_i)(T_i-T_{i-1})}}{r+\lambda_i}$. The equation is linear
in the last unknown hazard $\lambda_j$, so the curve is bootstrapped recursively
from the front end.

**Duration-neutral packages.** With modified durations $D_j$, the package that
is long maturity $j$ against the longest maturity $K$ has weights

$$
\pi_j = \frac{D_K}{D_K - D_j}, \qquad
\pi_K = -\frac{D_j}{D_K - D_j},
\qquad\text{so that}\quad \sum_k \pi_k D_k = 0,
$$

i.e. no first-order exposure to a parallel shift. Its expected one-period return
combines the relative-value carry $\sum_k\pi_k\epsilon_kh$, the roll-down
$\sum_k\pi_kD_k(s_k-s_k^{(h)})$ and the expected default loss
$-\sum_k\pi_k\lambda_k(1-\delta)h$. Its risk is the exposure to the curve level
and slope factors,

$$
\Sigma = \mathbf{P}\,\mathbf{D}\,\Omega\,\mathbf{D}\,\mathbf{P}^\top h
+ \mathbf{P}\,\mathrm{diag}(\sigma^2_{\text{idio}}\mathbf{D}^2)\,\mathbf{P}^\top h,
\qquad \Omega = \mathrm{diag}(\sigma^2_{\text{level}},\sigma^2_{\text{slope}}),
$$

with $\mathbf{P}$ the matrix of package weights. Allocation across packages is
long-only mean-variance with $\sum_j w_j = 1$.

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
| `maturities` | `(1.0, 2.0, 3.0, 5.0, 7.0, 10.0)` | Maturities of the CDS curve, in years. |
| `quoted_spreads` | `(1.28, 1.96, 2.24, 3.1, 3.28, 3.78)` | Quoted par CDS spread of each maturity, in percent. |
| `recovery` | `0.4` | Recovery rate of the reference entity. |
| `risk_free` | `0.03` | Risk-free discount rate. |
| `level_vol` | `0.006` | Annual volatility of the curve level factor. |
| `slope_vol` | `0.009` | Annual volatility of the curve slope factor. |
| `idio_vol` | `0.004` | Annual volatility of the idiosyncratic spread noise. |
| `risk_aversion` | `5.0` | Mean-variance risk aversion. |
| `max_weight` | `0.6` | Long-only cap on the weight of each flattener package. |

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
CDS Curve Bootstrapping and Flattener Trade  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.50%    +5.82%    0.086    0.114    -11.36%     -9.78%
benchmark (equal wt)       -0.26%   +16.03%   -0.016   -0.025    -18.64%    -25.80%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.102   yield +0.76 bps   vol -10.21 bps
vs benchmark          : alpha +0.65% p.a.   beta 0.193
model diagnostics     : avg_hazard_10y=0.0679165, max_package_leverage=5.74283, net_duration=-1.47381e-16, rv_carry_weighted=0.00233044
hit rate (positive yr): 76.1%
BENCHMARK_JSON {"alpha": 0.006452, "ann_vol": 0.058235, "ann_yield": 0.005004, "benchmark_ann_vol": 0.160294, "benchmark_ann_yield": -0.002562, "benchmark_cvar95": -0.186389, "benchmark_sharpe": -0.016, "beta": 0.1929, "cvar95": -0.113614, "family": "credit", "hit_rate": 0.7606, "index": 15, "max_drawdown": -0.097756, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.0859, "sharpe_uplift": 0.1019, "slug": "credit-15-cds-curve-bootstrapping-flattener", "sortino": 0.1141, "title": "CDS Curve Bootstrapping and Flattener Trade", "x_avg_hazard_10y": 0.067917, "x_max_package_leverage": 5.742835, "x_net_duration": -0.0, "x_rv_carry_weighted": 0.00233}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.44%     5.94%    0.074
    11       0.38%     5.97%    0.063
    23       0.61%     5.74%    0.107
    41       0.41%     5.92%    0.069
    97       0.42%     5.91%    0.071
mean +/- sd      : 0.45% +/- 0.09%   Sharpe 0.077 +/- 0.017

[sensitivity] slope_vol sweep (n_paths=4000)
     slope_vol   ann yield   ann vol   Sharpe
         0.005       0.44%     5.69%    0.077
         0.009       0.44%     5.94%    0.074
         0.014       0.43%     6.33%    0.068
          0.02       0.42%     6.85%    0.061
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
0.50% with a Sharpe ratio of 0.09, against
-0.26% and -0.02 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`slope_vol`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
