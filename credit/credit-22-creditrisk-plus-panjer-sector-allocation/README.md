# CreditRisk+ Sector Losses with the Panjer Recursion

**Model 22 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Sizes the protection sold on six credit sectors with the CreditRisk+
actuarial model: defaults are Poisson with gamma-distributed sector default
rates, so each sector's loss is a compound negative-binomial variable whose
whole distribution is recovered with the Panjer recursion. The model reports
the analytic 99% loss of every sector and allocates across sectors by the
premium net of expected loss per unit of unexpected loss.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Sector loss.** Defaults in sector $k$ are Poisson with a stochastic rate
$\lambda_{kb}\,\Gamma_k$ in exposure band $b$ (band $b$ loses $b\,L_0$), where
$\Gamma_k \sim \mathrm{Gamma}(\alpha_k, 1/\alpha_k)$ has unit mean and
volatility $\sigma_k = \alpha_k^{-1/2}$. With $m_k = \sum_b \lambda_{kb}$ the
sector loss $L_k = L_0 \sum_b b\,N_{kb}$ is a compound negative binomial: the
total number of defaults has mean $m_k$ and variance $m_k + m_k^2/\alpha_k$,
and a default falls in band $b$ with probability $q_b = \lambda_{kb}/m_k$. Its
moments are

$$
\mathbb E[L_k] = L_0 \sum_b b\,\lambda_{kb}, \qquad
\mathrm{Var}[L_k] = L_0^2\Big[\sum_b b^2\lambda_{kb} + \sigma_k^2 \big(\sum_b b\,\lambda_{kb}\big)^2\Big].
$$

**Panjer recursion.** The count distribution satisfies
$\mathbb P(N = n) = (a + b/n)\,\mathbb P(N = n-1)$ with
$a = m/(m+\alpha)$, $b = (\alpha-1)m/(m+\alpha)$, so the loss distribution on
the integer grid (units of $L_0$) obeys

$$
g(0) = \Big(\frac{\alpha}{\alpha + m}\Big)^{\alpha}, \qquad
g(x) = \sum_{d=1}^{B} \Big(a + \frac{b\,d}{x}\Big)\,q_d\,g(x - d),
$$

and the 99% loss is the smallest $x$ with $\sum_{u \le x} g(u) \ge 0.99$.

**Dependence and allocation.** Sector rates are linked by a Gaussian copula
with correlation $\rho$: $\Gamma_k = F_k^{-1}\big(\Phi(\sqrt\rho\, y + \sqrt{1-\rho}\,e_k)\big)$,
$F_k$ the Gamma cdf. The loss covariance is evaluated by a fixed-seed
simulation of the model, the premium $s_k$ is quoted, and the book is
allocated by long-only mean-variance on $\mu_k = (s_k - \mathbb E[L_k])h$.
The simulation draws the sector rates and Poisson counts directly, so the
expected simulated loss equals $\mathbb E[L_k]$.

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
| `ppy` | `1` | Periods per year used for annualisation. |
| `T` | `5` | Number of simulated periods (horizon = `T / ppy` years). |
| `band_default_counts` | `((6.0, 3.0, 1.5, 0.6, 0.3), (3.5, 2.0, 0.9, 0.4, 0.2), (2.5, 1.3, 0.6, 0.25, 0.1), (1.6, 0.8, 0.3, 0.12, 0.05), (1.0, 0.5, 0.2, 0.08, 0.03), (0.7, 0.3, 0.1, 0.04, 0.01))` | Expected number of defaults per year in each exposure band (band b loses b * base_loss), per sector. |
| `base_loss` | `0.002` | Loss of one unit of the exposure band, as a fraction of the sector notional. |
| `sector_rate_vol` | `(0.5, 0.6, 0.45, 0.4, 0.35, 0.3)` | Volatility of the gamma-distributed default-rate factor of each sector. |
| `sector_correlation` | `0.3` | Correlation of the sector default-rate factors (Gaussian copula on the rates). |
| `sector_premiums` | `(6.22, 2.74, 3.8, 1.07, 1.27, 0.48)` | Quoted running premium of each sector, in percent of notional per year. |
| `mtm_vol` | `0.005` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.4` | Long-only position cap per sector. |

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
CreditRisk+ Sector Losses with the Panjer Recursion  [credit]
scenarios: 10000   periods: 5   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.83%    +1.18%    1.555   12.460     +0.55%     -0.28%
benchmark (equal wt)       +0.88%    +0.80%    1.110    5.716     +0.04%     -0.30%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.446   yield +0.95 bps   vol +0.38 bps
vs benchmark          : alpha +0.69% p.a.   beta 1.296
model diagnostics     : coverage_ratio_weighted=1.75622, expected_loss_weighted=0.024268, unexpected_loss_weighted=0.0156712, var99_weighted=0.072
hit rate (positive yr): 99.8%
BENCHMARK_JSON {"alpha": 0.006928, "ann_vol": 0.011793, "ann_yield": 0.018342, "benchmark_ann_vol": 0.007955, "benchmark_ann_yield": 0.008828, "benchmark_cvar95": 0.000406, "benchmark_sharpe": 1.1096, "beta": 1.296, "cvar95": 0.005505, "family": "credit", "hit_rate": 0.9976, "index": 22, "max_drawdown": -0.00276, "n_paths": 10000, "n_periods": 5, "seed": 7, "sharpe": 1.5553, "sharpe_uplift": 0.4456, "slug": "credit-22-creditrisk-plus-panjer-sector-allocation", "sortino": 12.4597, "title": "CreditRisk+ Sector Losses with the Panjer Recursion", "x_coverage_ratio_weighted": 1.756222, "x_expected_loss_weighted": 0.024268, "x_unexpected_loss_weighted": 0.015671, "x_var99_weighted": 0.072}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.84%     1.17%    1.573
    11       1.83%     1.21%    1.518
    23       1.82%     1.18%    1.541
    41       1.84%     1.18%    1.563
    97       1.81%     1.20%    1.506
mean +/- sd      : 1.83% +/- 0.01%   Sharpe 1.540 +/- 0.029

[sensitivity] sector_rate_vol sweep (n_paths=4000)
sector_rate_vol   ann yield   ann vol   Sharpe
          0.15       1.83%     0.83%    2.205
           0.3       1.84%     0.97%    1.904
           0.5       1.84%     1.20%    1.535
           0.8       1.84%     1.60%    1.148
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
1.83% with a Sharpe ratio of 1.56, against
0.88% and 1.11 for the benchmark — a
risk-adjusted uplift of +0.45 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`sector_rate_vol`) to show how the yield/risk trade-off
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

The Panjer recursion is run on a finite grid of 1200 loss units; the
probability mass beyond the grid is negligible for the calibrated sectors.
Sector dependence enters only through the default-rate factors — individual
defaults remain independent given the rates, as in the original CSFB model.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
