# Variance-Gamma Structural Default

**Model 48 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Runs a structural default model in which asset returns follow a
variance-gamma Lévy process instead of a geometric Brownian motion. A
gamma time change scales the Gaussian increment, giving asset returns a
kurtosis of 3(1+nu) and a symmetric fat-tailed law whose default
probability is a gamma mixture of normal return probabilities. Fat tails
move probability mass both towards the mean and into the tails, so the
variance-gamma default probability sits below Merton's for names close to
their barrier and above it, by a wide margin, for names far from it. The
market quotes every name on the Merton probability with a name-specific
error, so it underprices the safe names and overprices the distressed
ones; the model's mean-variance book is built on the variance-gamma
probabilities. Periods are annual so that the one-year law is the
one-period law, and defaults are simulated with a common gamma time
change so that they cluster. The benchmark is the equal-weighted book on
the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Asset returns.** Over the horizon $\tau$ the log asset return is $X = (\mu - \sigma^2/2)\tau + \sigma\sqrt{G}\,Z$
with $Z \sim N(0,1)$ and $G \sim \mathrm{Gamma}(1/\nu, \nu)$ independent of $Z$, so that
$\mathbb{E}[G] = \tau$, $\mathbb{V}[X] = \sigma^2\tau$ and the kurtosis is $3(1+\nu)$. Default occurs
when $X < \ln(F/A)$, i.e. when $Z < -d_k\sqrt{\tau}/\sqrt{G}$ for the distance to default $d_k$.

**Default probability.** Conditionally on $G$ the probability is $\Phi(-d_k\sqrt{\tau}/\sqrt{G})$, so
$P_k = \mathbb{E}_G\![\Phi(-d_k\sqrt{\tau}/\sqrt{G})]$, a gamma mixture of normal probabilities
evaluated by Gauss-Laguerre quadrature; $\nu \to 0$ recovers Merton.

**Quotes and allocation.** The market quotes $s_k = \delta\,P^{Merton}_k (1+\pi) m_k$. The bond
earns $s_k h$, loses $\delta$ with variance-gamma probability $P_k$: $\mu_k = s_k h - \delta P_k$.
The covariance stacks the one-factor default covariance on $P_k$ plus mark-to-market noise.
Long-only mean-variance with a position cap; the benchmark is the equal-weighted book.

**Periods.** Periods are annual: a variance-gamma process has no constant intensity and a
barrier crossing at a shorter horizon is a first-passage problem, so the one-period probability
is taken as the one-year gamma mixture, which keeps the model, the quotes and the simulation
exactly consistent.

**Simulation.** Each year draws a common gamma time change $G_t \sim \mathrm{Gamma}(1/\nu, \nu)$ that
scales the Gaussian factor and idiosyncratic shocks alike, so defaults cluster in time.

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
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Horizon of the default probability, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `vg_nu` | `0.75` | Variance rate of the gamma subordinator: asset-return kurtosis is 3 (1 + nu), nu -> 0 is Gaussian (Merton). |
| `vg_nodes` | `64` | Gauss-Laguerre quadrature points of the gamma mixture. |
| `market_pd_multiple` | `(1.5, 0.7, 1.4, 0.8, 1.2, 1.3, 0.7, 1.4, 1.3, 0.9)` | Ratio of the market's estimate of each name's Merton default probability to the model's Merton value (above 1 = quoted too wide, cheap). |
| `risk_premium` | `0.5` | Risk premium the market adds to the Merton expected loss of every name. |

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
Variance-Gamma Structural Default  [credit]
scenarios: 10000   periods: 5   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.11%    +7.22%    0.708    1.467     -5.20%     -6.77%
benchmark (equal wt)       +2.10%    +4.97%    0.422    0.852     -4.36%     -4.93%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.285   yield +3.02 bps   vol +2.26 bps
vs benchmark          : alpha +2.73% p.a.   beta 1.207
model diagnostics     : EL_annual=0.0359008, PD_ratio_weighted=0.861331, PD_weighted_merton=0.0939084, PD_weighted_vg=0.0801893, spread_carry=0.0899312
hit rate (positive yr): 88.4%
BENCHMARK_JSON {"alpha": 0.027299, "ann_vol": 0.072246, "ann_yield": 0.051132, "benchmark_ann_vol": 0.049651, "benchmark_ann_yield": 0.020966, "benchmark_cvar95": -0.043554, "benchmark_sharpe": 0.4223, "beta": 1.2069, "cvar95": -0.052049, "family": "credit", "hit_rate": 0.8841, "index": 48, "max_drawdown": -0.067683, "n_paths": 10000, "n_periods": 5, "seed": 7, "sharpe": 0.7078, "sharpe_uplift": 0.2855, "slug": "credit-48-variance-gamma-structural-default", "sortino": 1.4668, "title": "Variance-Gamma Structural Default", "x_EL_annual": 0.035901, "x_PD_ratio_weighted": 0.861331, "x_PD_weighted_merton": 0.093908, "x_PD_weighted_vg": 0.080189, "x_spread_carry": 0.089931}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.09%     7.32%    0.696
    11       5.06%     7.25%    0.697
    23       5.08%     7.31%    0.695
    41       5.09%     7.22%    0.704
    97       5.00%     7.38%    0.677
mean +/- sd      : 5.06% +/- 0.04%   Sharpe 0.694 +/- 0.010

[sensitivity] vg_nu sweep (n_paths=4000)
         vg_nu   ann yield   ann vol   Sharpe
           0.1       4.56%     7.47%    0.611
          0.25       4.82%     7.37%    0.654
          0.75       5.09%     7.32%    0.696
           1.5       5.42%     7.00%    0.774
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
5.11% with a Sharpe ratio of 0.71, against
2.10% and 0.42 for the benchmark — a
risk-adjusted uplift of +0.29 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`vg_nu`) to show how the yield/risk trade-off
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

The variance-gamma default probability is a one-dimensional gamma mixture
evaluated by Gauss-Laguerre quadrature; with ``vg_nu`` near zero it
coincides with Merton's. The fat-tailed law moves probability mass in
both directions: for a name close to its default barrier the default
probability falls relative to Merton, for a name far from it the
probability rises several-fold, which is the effect the model prices. The
simulation mixes the Gaussian copula with a common gamma time change, so
defaults cluster in time as they do in the data.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
