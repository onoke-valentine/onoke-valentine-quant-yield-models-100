# Cox Proportional-Hazards Credit Scoring Portfolio

**Model 35 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Estimates a Cox proportional-hazards credit model on a simulated
panel of firms with censored default times: the default intensity is a
baseline hazard times the exponential of a linear combination of leverage,
volatility and profitability, and the coefficients are fitted by maximising
the partial likelihood. The
portfolio names are then priced with the fitted hazards while the market's
scorecard differentiates names by leverage alone (holding the other covariates
at their sample means). The model's mean-variance book overweights the
profitable, low-volatility names the market overcharges and underweights the
loss-making, volatile names it underprices; the equal-weighted benchmark is
simulated on the same Gaussian-copula default scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Proportional hazards.** For firm $i$ with covariates $x_i$ the default
intensity is $h(t \mid x_i) = h_0 \exp(\beta^\top x_i)$. With $D$ the set of
defaults, $t_i$ the observed time and $R_i = \{j : t_j \ge t_i\}$ the risk set,
Cox's partial likelihood is

$$
\ell(\beta) = \sum_{i \in D}\Big[\beta^\top x_i - \ln\sum_{j\in R_i} e^{\beta^\top x_j}\Big],
$$

maximised with BFGS from $\beta = 0$. The estimation panel is simulated from
the true model with uniform censoring: $T_i \sim \mathrm{Exp}(h_i)$,
$C_i \sim U[c_{\min}, c_{\max}]$, observed $\min(T_i, C_i)$ and a default
indicator $T_i \le C_i$.

**Pricing.** The portfolio names' annual default probabilities are
$1 - e^{-h_k}$ with $h_k$ from the fitted coefficients, and the per-period
probability is $1 - e^{-h_k/ppy}$. The market quotes
$s_k = \delta\,(1 - e^{-h^{mkt}_k})(1+\pi)$ where $h^{mkt}_k$ plugs the
portfolio name's leverage into the model with volatility and profitability
frozen at the panel means, so $s_k$ ignores two thirds of the information.

**Allocation.** Long-only mean-variance with the one-factor Gaussian copula of
default indicators generated with the *true* hazards; the benchmark is the
equal-weighted book on the same scenarios.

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
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `profitability` | `(0.02, -0.03, 0.04, 0.06, 0.08, 0.03, 0.1, 0.09, 0.12, 0.11)` | Profitability covariate (return on assets) of every portfolio name. |
| `base_hazard` | `0.004` | Baseline hazard h0 of the proportional-hazards model, per year. |
| `beta_true` | `(1.5, 6.0, -6.0)` | True log-hazard coefficients of (leverage, volatility, profitability) generating the data. |
| `panel_size` | `1200` | Number of firms in the estimation panel. |
| `panel_seed` | `101` | Seed of the simulated estimation panel. |
| `covariate_ranges` | `((0.3, 0.95), (0.08, 0.5), (-0.25, 0.25))` | Uniform sampling ranges of the three covariates in the panel. |
| `censor_min` | `0.5` | Shortest censoring time in the panel, years. |
| `censor_max` | `8.0` | Longest censoring time in the panel, years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `risk_premium` | `0.5` | Spread premium over the market's expected loss that the quotes carry. |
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
Cox Proportional-Hazards Credit Scoring Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.22%    +3.00%    1.406    2.203     -0.37%     -4.02%
benchmark (equal wt)       +2.15%    +3.64%    0.590    0.735     -1.87%     -6.57%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.816   yield +2.07 bps   vol -0.64 bps
vs benchmark          : alpha +3.07% p.a.   beta 0.515
model diagnostics     : EL_annual=0.00670318, PD_weighted=0.0012146, UL_annual=0.0302883, spread_carry=0.048695
hit rate (positive yr): 97.5%
BENCHMARK_JSON {"alpha": 0.030716, "ann_vol": 0.030019, "ann_yield": 0.042216, "benchmark_ann_vol": 0.036445, "benchmark_ann_yield": 0.021501, "benchmark_cvar95": -0.018722, "benchmark_sharpe": 0.59, "beta": 0.5151, "cvar95": -0.003733, "family": "credit", "hit_rate": 0.9751, "index": 35, "max_drawdown": -0.040182, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 1.4063, "sharpe_uplift": 0.8164, "slug": "credit-35-cox-proportional-hazards-credit-scoring", "sortino": 2.2025, "title": "Cox Proportional-Hazards Credit Scoring Portfolio", "x_EL_annual": 0.006703, "x_PD_weighted": 0.001215, "x_UL_annual": 0.030288, "x_spread_carry": 0.048695}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.31%     2.91%    1.481
    11       4.20%     3.03%    1.389
    23       4.24%     2.98%    1.425
    41       4.25%     2.97%    1.435
    97       4.25%     2.96%    1.433
mean +/- sd      : 4.25% +/- 0.04%   Sharpe 1.433 +/- 0.033

[sensitivity] risk_premium sweep (n_paths=4000)
  risk_premium   ann yield   ann vol   Sharpe
          0.25       3.46%     2.90%    1.195
           0.5       4.31%     2.91%    1.481
          0.75       5.16%     2.92%    1.766
             1       6.02%     2.94%    2.048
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
4.22% with a Sharpe ratio of 1.41, against
2.15% and 0.59 for the benchmark — a
risk-adjusted uplift of +0.82 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_premium`) to show how the yield/risk trade-off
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

The panel is simulated from the same proportional-hazards
model that prices the portfolio, so the only estimation error is sampling
noise (about 330 defaults on 1200 firms). With real data the model would be
refit quarterly and the coefficient uncertainty carried into the allocation.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
