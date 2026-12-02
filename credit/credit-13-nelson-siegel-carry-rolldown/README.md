# Nelson-Siegel Credit-Curve Carry and Roll-Down

**Model 13 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Fits a Nelson-Siegel curve to the observed credit spread term structure,
decomposes the expected return of every maturity into carry plus roll-down
minus expected default loss, and allocates notional across the curve where the
risk-adjusted version of that decomposition is highest.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Nelson-Siegel curve.** The credit spread of maturity $m$ is parametrised as

$$
s(m) = \beta_0 + \beta_1\,\frac{1-e^{-m/\tau}}{m/\tau}
+ \beta_2\left[\frac{1-e^{-m/\tau}}{m/\tau} - e^{-m/\tau}\right],
$$

with $\beta_0$ the long-run level, $\beta_1$ the slope, $\beta_2$ the curvature
and $\tau$ the decay parameter. The parameters are estimated by non-linear
least squares on the observed quotes $\{\tilde s(m_j)\}$.

**Forward default hazard.** With recovery $\delta$ the risk-neutral survival
probability to $m$ is $Q(m) = e^{-s(m)m/(1-\delta)}$ and the piecewise-constant
forward hazard over $[m_{j-1}, m_j]$ is

$$
\lambda_j = \frac{-\ln Q(m_j) + \ln Q(m_{j-1})}{m_j - m_{j-1}} .
$$

**Return decomposition of maturity $m$.** Over one period $h$ a bond earns

$$
R_m = \underbrace{s(m)\,h}_{\text{carry}}
+ \underbrace{D(m)\big(s(m) - s(m-h)\big)}_{\text{roll-down}}
- \underbrace{\lambda(m)\,\mathrm{LGD}\,h}_{\text{expected default loss}}
+ \underbrace{\eta_m}_{\text{curve noise}},
$$

where $D(m)$ is the modified duration and the roll-down term is the gain from
the shortening of maturity along a sloped curve.

**Covariance and allocation.** Curve risk is driven by the two Nelson-Siegel
factors (level and slope), so

$$
\Sigma = \mathbf D\,\Omega\,\mathbf D^\top + \sigma^2_{\text{idio}} h I,
\qquad
\Omega = \mathrm{diag}(\sigma^2_{\text{level}}, \sigma^2_{\text{slope}}),
$$

with $\mathbf D$ the matrix of factor durations, and the weights solve the
long-only mean-variance problem $\max_{\mathbf w}\mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$.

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
| `maturities` | `(1.0, 2.0, 3.0, 5.0, 7.0, 10.0)` | Maturities of the observed credit curve, in years. |
| `quoted_spreads` | `(1.35, 1.85, 2.3, 2.95, 3.35, 3.7)` | Observed credit spread of each maturity, in percent. |
| `hazard_multiple` | `(0.4, 0.95, 0.55, 1.0, 0.5, 1.0)` | Physical over risk-neutral hazard of each maturity (below one = cheap). |
| `lgd` | `0.45` | Loss given default. |
| `factor_vols` | `(0.011, 0.0075)` | Annual volatility of the curve level and slope factors. |
| `idio_vol` | `0.006` | Annual volatility of the idiosyncratic curve noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.4` | Long-only position cap per maturity. |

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
Nelson-Siegel Credit-Curve Carry and Roll-Down  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.29%    +3.57%    0.360    0.421     -5.08%     -6.99%
benchmark (equal wt)       +0.90%    +3.26%    0.275    0.312     -3.28%     -6.82%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.086   yield +0.39 bps   vol +0.31 bps
vs benchmark          : alpha +0.52% p.a.   beta 0.908
model diagnostics     : carry_weighted=0.0284998, hazard_weighted=0.0321073, rolldown_weighted=0.0115946, tau_fitted=1.3344
hit rate (positive yr): 73.7%
BENCHMARK_JSON {"alpha": 0.00521, "ann_vol": 0.035724, "ann_yield": 0.012871, "benchmark_ann_vol": 0.03261, "benchmark_ann_yield": 0.008958, "benchmark_cvar95": -0.032753, "benchmark_sharpe": 0.2747, "beta": 0.9076, "cvar95": -0.050798, "family": "credit", "hit_rate": 0.7373, "index": 13, "max_drawdown": -0.069905, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3603, "sharpe_uplift": 0.0856, "slug": "credit-13-nelson-siegel-carry-rolldown", "sortino": 0.4205, "title": "Nelson-Siegel Credit-Curve Carry and Roll-Down", "x_carry_weighted": 0.0285, "x_hazard_weighted": 0.032107, "x_rolldown_weighted": 0.011595, "x_tau_fitted": 1.334401}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.34%     3.48%    0.384
    11       1.31%     3.57%    0.365
    23       1.32%     3.55%    0.371
    41       1.38%     3.47%    0.397
    97       1.32%     3.55%    0.371
mean +/- sd      : 1.33% +/- 0.03%   Sharpe 0.378 +/- 0.013

[sensitivity] risk_aversion sweep (n_paths=4000)
 risk_aversion   ann yield   ann vol   Sharpe
             2       1.34%     3.48%    0.384
             6       1.34%     3.48%    0.384
            12       1.34%     3.48%    0.384
            24       1.34%     3.48%    0.384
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
1.29% with a Sharpe ratio of 0.36, against
0.90% and 0.27 for the benchmark — a
risk-adjusted uplift of +0.09 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_aversion`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `11` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
