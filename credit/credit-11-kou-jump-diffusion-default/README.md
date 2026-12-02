# Kou Jump-Diffusion Structural Default Portfolio

**Model 11 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Adds double-exponential (Kou) jumps to the Merton asset-value process.
Because a single large downward jump can push an obligor through its debt
boundary, the model produces materially higher — and much more skewed — default
probabilities than a diffusion-only structural model, and the resulting
cheapness signal drives the allocation.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Kou jump-diffusion.** The log asset value follows

$$
d\ln V_t = \big(\mu - \tfrac12\sigma^2 - \lambda\,\mathbb E[J]\big)\,dt + \sigma\,dW_t + d\Big(\textstyle\sum_{i=1}^{N_t} J_i\big),
\qquad
\mathbb E[J] = \frac{p}{\eta_1} - \frac{1-p}{\eta_2},
$$

with $N_t \sim \mathrm{Poisson}(\lambda t)$ and jump sizes drawn from the
double-exponential density

$$
f_J(x) = p\,\eta_1 e^{-\eta_1 x}\mathbf 1\{x>0\} + (1-p)\,\eta_2 e^{\eta_2 x}\mathbf 1\{x<0\}.
$$

Over a horizon $\tau$ the terminal log return is therefore a Poisson mixture of
a Gaussian and a sum of double-exponential jumps,

$$
X_\tau = \big(\mu - \tfrac12\sigma^2 - \lambda\mathbb E[J]\big)\tau + \sigma\sqrt\tau\,Z
+ \textstyle\sum_{i=1}^{N}J_i, \qquad N\sim\mathrm{Poisson}(\lambda\tau),
$$

and the default probability $P_k = \Pr[X_\tau < \ln L_k]$ is evaluated by direct
simulation of that representation (which is exact, not a discretisation).

**Allocation and simulation.** The annual probability is converted to a
per-period probability through the implied constant hazard, and the standard
one-factor Gaussian copula then generates correlated defaults:

$$
p_k = 1 - e^{-\lambda_k h},\quad \lambda_k = -\ln(1-P_k)/\tau,\quad
a_k = \sqrt\rho Z + \sqrt{1-\rho}\,\varepsilon_k,\ \text{default} \iff a_k < -\Phi^{-1}(1-p_k),
$$

with long-only mean-variance weights on $\mu_k = s_kh - p_k\mathrm{LGD}$ and
$\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2) + \sigma^2_{\text{mtm}}hI$.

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
| `jump_intensity` | `0.55` | Poisson intensity of the asset-value jumps, per year. |
| `jump_prob_up` | `0.45` | Probability that a jump is upward. |
| `jump_rate_up` | `12.0` | Rate of the exponential distribution of upward jumps (mean 1/rate). |
| `jump_rate_down` | `9.0` | Rate of the exponential distribution of downward jumps (mean 1/rate). |
| `calib_paths` | `40000` | Number of paths used to evaluate the terminal default probability. |
| `calib_seed` | `20260101` | Seed of the calibration simulation (deterministic). |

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
Kou Jump-Diffusion Structural Default Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.54%    +7.58%    0.335    0.385     -6.72%    -15.20%
benchmark (equal wt)       +0.30%    +5.31%    0.057    0.069     -5.25%    -11.85%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.278   yield +2.24 bps   vol +2.26 bps
vs benchmark          : alpha +2.36% p.a.   beta 1.048
model diagnostics     : EL_annual=0.0429865, PD_weighted=0.00793716, UL_annual=0.076771, spread_carry=0.0710649
hit rate (positive yr): 75.1%
BENCHMARK_JSON {"alpha": 0.023606, "ann_vol": 0.075753, "ann_yield": 0.025399, "benchmark_ann_vol": 0.053116, "benchmark_ann_yield": 0.003047, "benchmark_cvar95": -0.052454, "benchmark_sharpe": 0.0574, "beta": 1.048, "cvar95": -0.067171, "family": "credit", "hit_rate": 0.7514, "index": 11, "max_drawdown": -0.152024, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3353, "sharpe_uplift": 0.2779, "slug": "credit-11-kou-jump-diffusion-default", "sortino": 0.3846, "title": "Kou Jump-Diffusion Structural Default Portfolio", "x_EL_annual": 0.042987, "x_PD_weighted": 0.007937, "x_UL_annual": 0.076771, "x_spread_carry": 0.071065}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.48%     7.63%    0.326
    11       2.49%     7.59%    0.329
    23       2.58%     7.51%    0.343
    41       2.60%     7.54%    0.344
    97       2.56%     7.57%    0.338
mean +/- sd      : 2.54% +/- 0.05%   Sharpe 0.336 +/- 0.008

[sensitivity] jump_intensity sweep (n_paths=4000)
jump_intensity   ann yield   ann vol   Sharpe
             0       2.92%     6.75%    0.433
           0.4       2.59%     7.51%    0.345
           0.8       2.24%     7.93%    0.283
           1.6       1.56%     8.46%    0.184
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
2.54% with a Sharpe ratio of 0.34, against
0.30% and 0.06 for the benchmark — a
risk-adjusted uplift of +0.28 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`jump_intensity`) to show how the yield/risk trade-off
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
