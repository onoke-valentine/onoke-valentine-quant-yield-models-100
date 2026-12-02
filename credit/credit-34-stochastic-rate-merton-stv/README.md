# Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer)

**Model 34 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices default when the firm's floating-rate debt rolls up at a
stochastic short rate (Vasicek) instead of a constant one, the
Shimko-Tejima-Van Deventer extension of Merton: default occurs if the terminal
asset value falls below the face value compounded at the realised short rate,
and firms whose asset values react to rate moves (a duration mismatch measured
by a rate beta) face extra dispersion of the log-coverage ratio. The mean and
variance of the integrated Vasicek rate have closed forms, so the default
probability is a one-line normal CDF. The market quotes spreads from a
Merton distance to default that assumes one uniform rate sensitivity for all
firms; the model, which knows each
name's true rate sensitivity, finds the names the market believes to be
rate-exposed overcharged and tilts the mean-variance book towards them.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Stochastic rates.** The short rate is Vasicek, $dr = \kappa(\theta - r)dt + \sigma_r dW_r$,
so the realised money-market return over $[0,T]$ is $e^{I_T}$ with
$I_T = \int_0^T r_s\,ds$ Gaussian,

$$
\mathbb E[I_T] = \theta T + (r_0-\theta)\frac{1-e^{-\kappa T}}{\kappa}, \qquad
\mathrm{Var}(I_T) = \frac{\sigma_r^2}{\kappa^2}\Big[T - 2\frac{1-e^{-\kappa T}}{\kappa} + \frac{1-e^{-2\kappa T}}{2\kappa}\Big].
$$

**Default condition.** With floating-rate liabilities the firm defaults at $T$
if $V_T < F\,e^{I_T}$, i.e. if the log-coverage $X = \ln V_T - \ln F - I_T < 0$.
A rate-sensitive firm has $\ln V_T = \ln V_0 + (\mu - \sigma^2/2)T + \sigma W_T - \beta\,(I_T - \mathbb E[I_T])$,
hence

$$
X \sim N\Big(\ln\tfrac{V_0}{F} + (\mu - \tfrac12\sigma^2)T - \mathbb E[I_T],\ \ \sigma^2 T + \beta^2\,\mathrm{Var}(I_T)\Big),
\qquad PD = \Phi\!\Big(-\frac{\ln(V_0/F) + (\mu-\sigma^2/2)T - \mathbb E[I_T]}{\sqrt{\sigma^2 T + \beta^2\mathrm{Var}(I_T)}}\Big).
$$

**Mispricing.** The market sets $DD^{mkt}_k$ with a uniform rate sensitivity
$\bar\beta$ for every name (a duration mismatch of its own making) and quotes
$s_k = \delta\,PD^{mkt}_k(1+\pi)$. Names with $\beta_k < \bar\beta$ are
overcharged, names with $\beta_k > \bar\beta$ undercharged, and the gap is
largest for low-volatility names where the rate term dominates the dispersion.

**Allocation.** Long-only mean-variance with the one-factor Gaussian copula of
default indicators; the benchmark holds every name at equal weight on the same
scenarios. With $\theta = r_0$ the curve is flat and the entire
model-versus-market gap comes from the rate sensitivity $\beta$.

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
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `rate_beta` | `(6.0, 6.0, 6.0, 6.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0)` | Sensitivity of every name's log asset value to the cumulative short-rate deviation (duration mismatch; the model's information). |
| `market_rate_beta` | `6.0` | Uniform rate sensitivity the market assumes for every name. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `rate_now` | `0.03` | Short rate today. |
| `rate_mean` | `0.03` | Long-run mean of the Vasicek short rate. |
| `rate_kappa` | `0.6` | Mean-reversion speed of the short rate. |
| `rate_vol` | `0.03` | Volatility of the short rate. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `risk_premium` | `0.3` | Spread premium over the market's expected loss that the quotes carry. |
| `mtm_vol` | `0.02` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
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
Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer)  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.08%    +3.69%    0.563    0.718     -3.48%     -6.55%
benchmark (equal wt)       +1.59%    +4.79%    0.332    0.387     -3.67%     -9.58%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.231   yield +0.49 bps   vol -1.09 bps
vs benchmark          : alpha +1.37% p.a.   beta 0.464
model diagnostics     : EL_annual=0.0137351, PD_weighted=0.00254932, UL_annual=0.0391665, spread_carry=0.0351884
hit rate (positive yr): 83.5%
BENCHMARK_JSON {"alpha": 0.013653, "ann_vol": 0.036936, "ann_yield": 0.020812, "benchmark_ann_vol": 0.047866, "benchmark_ann_yield": 0.0159, "benchmark_cvar95": -0.036681, "benchmark_sharpe": 0.3322, "beta": 0.4641, "cvar95": -0.034813, "family": "credit", "hit_rate": 0.8348, "index": 34, "max_drawdown": -0.065475, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5635, "sharpe_uplift": 0.2313, "slug": "credit-34-stochastic-rate-merton-stv", "sortino": 0.7182, "title": "Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer)", "x_EL_annual": 0.013735, "x_PD_weighted": 0.002549, "x_UL_annual": 0.039167, "x_spread_carry": 0.035188}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.12%     3.68%    0.575
    11       2.08%     3.69%    0.565
    23       2.11%     3.66%    0.576
    41       2.10%     3.66%    0.573
    97       2.06%     3.72%    0.553
mean +/- sd      : 2.09% +/- 0.02%   Sharpe 0.568 +/- 0.009

[sensitivity] rate_vol sweep (n_paths=4000)
      rate_vol   ann yield   ann vol   Sharpe
          0.01       0.67%     3.60%    0.186
          0.03       2.12%     3.68%    0.575
          0.05       5.01%     3.87%    1.296
          0.08       9.74%     3.94%    2.469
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
2.08% with a Sharpe ratio of 0.56, against
1.59% and 0.33 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`rate_vol`) to show how the yield/risk trade-off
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

The rate volatility (3%) and sensitivities are deliberately large so
that the rate term is visible next to asset volatilities of 10-45%; with
market-calibrated values the effect concentrates in the low-volatility IG
names. A sloped curve ($	heta 
e r_0$) shifts all distances to default
through $\mathbb E[I_T]$ without changing the model-versus-market gap.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
