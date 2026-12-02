# Eisenberg-Noe Clearing Contagion Credit Portfolio

**Model 36 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices a book of bank bonds with the Eisenberg-Noe (2001) clearing
mechanism: every bank's external assets are random, its interbank claims are
contractual, and the clearing payment vector is the fixed point of
p = min(nominal, external assets + relative-liability matrix times p), so a
bank defaults when even its inflows cannot cover its obligations and its
creditors recover the cleared fraction. Fire-sale shocks to external assets
trigger cascades that the stand-alone PD x LGD rule the market uses cannot
see. The model's expected loss and loss covariance come from the clearing
simulation; the mean-variance book underweights the cascade-exposed banks and
is benchmarked against equal weights on the same clearing scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Clearing vector.** Banks $i=1,\dots,N$ owe nominal $\bar p_i$; $L_{ij}$ is what
$j$ owes $i$ and $\Pi_{ij} = L_{ij}/\bar p_j$ is the relative-liability matrix
(column sums below one, the remainder being senior claims). With external
assets $e_i$ the clearing payments are the fixed point of

$$
p_i = \min\Big(\bar p_i,\ e_i + \sum_j \Pi_{ij} p_j\Big), \qquad i = 1,\dots,N,
$$

computed by iterating the monotone map from $p = 0$ (Eisenberg-Noe's
fictitious-default algorithm, which converges to the minimal fixed point).
Bank $i$ defaults when $p_i < \bar p_i$ and its creditors recover $p_i/\bar p_i$;
the loss on its bonds is $1 - p_i/\bar p_i$.

**External assets.** $e_i = a_i \bar p_i\, e^{\sigma_i(\lambda Z + \sqrt{1-\lambda^2}\varepsilon_i) - \sigma_i^2/2}\,S_i$,
with a common factor $Z$, idiosyncratic $\varepsilon_i$ and a severe shock
$S_i = 0.25$ with probability $q_i$ (else 1). A stand-alone bank defaults when
$e_i < g_i \bar p_i$ with $g_i = 1 - \sum_j \Pi_{ij}$; marginally the log
asset value is normal, so

$$
PD_i^{solo} = (1 - q_i)\,\Phi\Big(\frac{\ln(g_i/a_i) + \sigma_i^2/2}{\sigma_i}\Big)
+ q_i\,\Phi\Big(\frac{\ln(g_i/(0.25\,a_i)) + \sigma_i^2/2}{\sigma_i}\Big).
$$

**Mispricing.** The market quotes $s_i = \delta_{mkt}\,PD_i^{solo}\,(1+\pi)\,ppy$,
the standardised PD-times-LGD rule. The model's expected loss
$\mathbb E[1 - p_i/\bar p_i]$ and the loss covariance are computed from the
clearing simulation, which embeds the cascades and the endogenous (typically
shallow) recoveries.

**Allocation.** Long-only mean-variance on quarterly clearing dates; the
equal-weighted benchmark is cleared on exactly the same external-asset draws.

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
| `n_paths` | `8000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `4` | Periods per year used for annualisation. |
| `T` | `20` | Number of simulated periods (horizon = `T / ppy` years). |
| `nominal` | `(1.0, 1.2, 0.9, 1.5, 1.1, 1.3, 0.8, 1.0)` | Nominal obligations of every bank at the clearing date (unit-free scale). |
| `exposure_matrix` | `((0.0, 0.05, 0.1, 0.1, 0.05, 0.1, 0.05, 0.05), (0.05, 0.0, 0.05, 0.5, 0.05, 0.05, 0.05, 0.05), (0.1, 0.05, 0.0, 0.1, 0.1, 0.1, 0.05, 0.05), (0.05, 0.05, 0.05, 0.0, 0.05, 0.05, 0.05, 0.05), (0.1, 0.05, 0.1, 0.05, 0.0, 0.1, 0.05, 0.05), (0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 0.05, 0.05), (0.05, 0.05, 0.05, 0.05, 0.1, 0.4, 0.0, 0.1), (0.05, 0.05, 0.05, 0.05, 0.1, 0.4, 0.1, 0.0))` | Row i, column j: fraction of bank j's nominal obligations owed to bank i (the interbank network). |
| `external_asset_ratio` | `(0.7174, 0.9954, 0.5678, 0.5187, 0.7083, 0.1732, 0.6063, 0.8303)` | Expected external (non-interbank) assets of every bank as a fraction of its nominal obligations. |
| `asset_vol` | `(0.15, 0.18, 0.1, 0.22, 0.12, 0.2, 0.15, 0.18)` | Volatility of the lognormal external-asset value of every bank over the clearing horizon. |
| `factor_loading` | `0.7` | Loading of every bank's external assets on the common systematic factor. |
| `shock_probability` | `(0.005, 0.01, 0.005, 0.03, 0.005, 0.02, 0.01, 0.01)` | Probability of a severe (fire-sale) external-asset shock for every bank. |
| `shock_severity` | `0.25` | Multiplier applied to external assets in a severe shock. |
| `market_lgd` | `0.12` | Loss given default the market applies to its stand-alone probability of default. |
| `risk_premium` | `1.0` | Spread premium over the market's expected loss that the quotes carry. |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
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
Eisenberg-Noe Clearing Contagion Credit Portfolio  [credit]
scenarios: 8000   periods: 20   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.08%    +2.99%    0.696    0.909     -1.81%     -5.07%
benchmark (equal wt)       +1.27%    +2.43%    0.521    0.684     -1.88%     -4.21%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.175   yield +0.81 bps   vol +0.55 bps
vs benchmark          : alpha +0.86% p.a.   beta 0.966
model diagnostics     : EL_annual=0.0180469, PD_weighted=0.215588, cascade_uplift=0.238235, spread_carry=0.0394145, systemic_default_probability=0.023125
hit rate (positive yr): 89.3%
BENCHMARK_JSON {"alpha": 0.008626, "ann_vol": 0.029862, "ann_yield": 0.020775, "benchmark_ann_vol": 0.024319, "benchmark_ann_yield": 0.012663, "benchmark_cvar95": -0.01879, "benchmark_sharpe": 0.5207, "beta": 0.9657, "cvar95": -0.018096, "family": "credit", "hit_rate": 0.8935, "index": 36, "max_drawdown": -0.050719, "n_paths": 8000, "n_periods": 20, "seed": 7, "sharpe": 0.6957, "sharpe_uplift": 0.175, "slug": "credit-36-eisenberg-noe-interbank-clearing", "sortino": 0.909, "title": "Eisenberg-Noe Clearing Contagion Credit Portfolio", "x_EL_annual": 0.018047, "x_PD_weighted": 0.215588, "x_cascade_uplift": 0.238235, "x_spread_carry": 0.039414, "x_systemic_default_probability": 0.023125}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.11%     2.95%    0.715
    11       2.09%     2.98%    0.702
    23       2.08%     2.96%    0.704
    41       2.07%     2.97%    0.697
    97       2.08%     2.97%    0.700
mean +/- sd      : 2.09% +/- 0.01%   Sharpe 0.704 +/- 0.007

[sensitivity] factor_loading sweep (n_paths=4000)
factor_loading   ann yield   ann vol   Sharpe
           0.3       2.19%     2.85%    0.767
           0.5       2.16%     2.88%    0.753
           0.7       2.11%     2.95%    0.715
           0.9       1.96%     3.16%    0.619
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
2.08% with a Sharpe ratio of 0.70, against
1.27% and 0.52 for the benchmark — a
risk-adjusted uplift of +0.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`factor_loading`) to show how the yield/risk trade-off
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

The network (8 banks, two concentrated clusters around the
fire-sale-prone debtors 3 and 5) and the fire-sale shocks are stylised;
calibrating the exposure matrix to regulatory interbank data and the shock
distribution to stress-test scenarios is the natural extension. Clearing is
quarterly (ppy = 4) because the Eisenberg-Noe mechanism prices a single
settlement date.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
