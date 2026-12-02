# CIR Stochastic-Hazard Credit Portfolio

**Model 5 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Models the default intensity of every obligor as an affine function
of a single Cox-Ingersoll-Ross factor, so credit spreads are stochastic and
positively correlated. The CIR factor is simulated *exactly* with its
non-central chi-square transition law, which keeps intensities positive without
any discretisation bias, and the resulting time-varying default probabilities
drive both the allocation and the loss simulation.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Stochastic intensity.** A single CIR factor drives all default intensities:

$$
dX_t = \kappa(\theta - X_t)\,dt + \xi\sqrt{X_t}\,dW_t,
\qquad
\lambda_k(t) = a_k + b_k X_t \;\ge\; 0,
$$

with $a_k > 0$, $b_k \ge 0$. The CIR transition law over a step $h$ is *exact*:

$$
X_{t+h} \;=\; c\,\chi'^2_{d}(\nu), \qquad
c = \frac{\xi^2(1-e^{-\kappa h})}{4\kappa},\quad
d = \frac{4\kappa\theta}{\xi^2},\quad
\nu = \frac{X_t e^{-\kappa h}}{c},
$$

i.e. a non-central chi-square with $d$ degrees of freedom and non-centrality
$\nu$. Conditional on the factor path the per-period default probability is

$$
p_k(t) = 1 - e^{-\lambda_k(t)\,h},
$$

and because the factor is common to all obligors, defaults cluster exactly when
the credit cycle deteriorates. The conditional survival to $\tau$ is affine as
well, $P(\tau_k > \tau \mid X_0) = e^{A(\tau) + B(\tau)X_0}$.

**Allocation.** Long-only mean-variance with $\mu_k = s_k h - \bar p_k \mathrm{LGD}$
evaluated at the long-run factor level $\theta$, and the one-factor covariance
augmented by the intensity covariance
$\mathrm{Cov}(\lambda_j,\lambda_k) = b_j b_k\,\mathrm{Var}(X)$,
$\mathrm{Var}(X) = \theta\xi^2/(2\kappa)$.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `kappa` | `1.2` | Mean-reversion speed of the CIR factor. |
| `theta` | `0.035` | Long-run level of the CIR factor. |
| `cir_vol` | `0.09` | Volatility of the CIR factor (Feller condition 2*kappa*theta > cir_vol^2). |
| `hazard_base` | `(0.005, 0.004, 0.004, 0.003, 0.003, 0.002, 0.002, 0.001, 0.001, 0.001)` | Idiosyncratic default intensity of each obligor. |
| `hazard_slope` | `(1.3, 1.05, 1.0, 0.85, 0.7, 0.6, 0.45, 0.35, 0.25, 0.15)` | Sensitivity of each obligor's intensity to the CIR factor. |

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
CIR Stochastic-Hazard Credit Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.07%    +5.53%    1.280    1.752     -0.71%     -8.59%
benchmark (equal wt)       +3.23%    +3.71%    0.870    1.308     -0.54%     -5.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.410   yield +3.84 bps   vol +1.81 bps
vs benchmark          : alpha +2.95% p.a.   beta 1.254
model diagnostics     : EL_annual=0.0198824, UL_annual=0.0548093, factor_mean=0.034985, factor_std=0.0103964, hazard_mean_weighted=0.0436375
hit rate (positive yr): 97.2%
BENCHMARK_JSON {"alpha": 0.02955, "ann_vol": 0.055287, "ann_yield": 0.070743, "benchmark_ann_vol": 0.037144, "benchmark_ann_yield": 0.032317, "benchmark_cvar95": -0.005384, "benchmark_sharpe": 0.8701, "beta": 1.254, "cvar95": -0.007062, "family": "credit", "hit_rate": 0.9724, "index": 5, "max_drawdown": -0.085921, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 1.2796, "sharpe_uplift": 0.4095, "slug": "credit-05-cir-stochastic-hazard", "sortino": 1.7517, "title": "CIR Stochastic-Hazard Credit Portfolio", "x_EL_annual": 0.019882, "x_UL_annual": 0.054809, "x_factor_mean": 0.034985, "x_factor_std": 0.010396, "x_hazard_mean_weighted": 0.043638}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.09%     5.54%    1.279
    11       7.16%     5.47%    1.308
    23       7.12%     5.55%    1.284
    41       7.22%     5.41%    1.335
    97       7.04%     5.59%    1.260
mean +/- sd      : 7.13% +/- 0.07%   Sharpe 1.293 +/- 0.029

[sensitivity] theta sweep (n_paths=4000)
         theta   ann yield   ann vol   Sharpe
         0.015       8.26%     4.30%    1.920
         0.035       7.09%     5.54%    1.279
         0.055       5.90%     6.64%    0.888
         0.075       4.84%     7.43%    0.652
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
7.07% with a Sharpe ratio of 1.28, against
3.23% and 0.87 for the benchmark — a
risk-adjusted uplift of +0.41 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`theta`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `10` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
