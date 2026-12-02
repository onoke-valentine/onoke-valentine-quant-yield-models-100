# PCA-Hedged Credit Carry

**Model 45 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Runs a long/short credit carry book on the ten-name universe and
hedges it against the principal component of spread changes. The market
quotes every name at its expected loss times a risk premium times a
name-specific multiple of the model's default probability, so some names
pay more than their default risk warrants and others less; the relative
change of every spread is a common credit level factor with a
name-specific loading plus idiosyncratic noise, and the model estimates
the loadings and the explained variance of the first principal component
from a simulated history of monthly spread changes. The mean-variance
book owns the names quoted too wide, buys protection on the names quoted
too tight, and shorts the credit index by the amount that cancels the
book's exposure to the estimated level factor, so it keeps the carry
differential of the relative-value tilt while shedding the systematic
spread risk that an equal-weighted long-only carry book bears in full;
the benchmark is that equal-weighted book on identical scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Spread dynamics.** Name $k$'s quoted spread is $s_k = \delta\,P_k\,(1+\pi)\,m_k$, with $P_k$ the
Merton one-year default probability, $\pi$ the market's risk premium and $m_k$ the
multiple by which the market's estimate of the name's default probability differs from
the model's. The spread changes as
$\Delta s_{k,t} = s_{k,t}\,(\beta_k\,\Delta x_t + \sigma_\varepsilon\,\varepsilon_{k,t}) + \kappa\,(s_k - s_{k,t})\,h$,
where $\Delta x_t$ is the common credit level factor (variance $\sigma_x^2 h$),
$\varepsilon_{k,t}$ idiosyncratic noise, $h = 1/\text{ppy}$ and $\kappa$ keeps the
spread near its quoted level.

**Principal component.** On a history of $M$ monthly relative changes
$R_{k,m} = \Delta s_{k,m}/s_{k,m} = \beta_k \Delta x_m + \sigma_\varepsilon \varepsilon_{k,m}$ the
covariance is $\sigma_x^2 \beta\beta^\top + \sigma_\varepsilon^2 I$, whose first
eigenvector is proportional to $\beta$ and explains a share
$\sigma_x^2|\beta|^2/(\sigma_x^2|\beta|^2 + K\sigma_\varepsilon^2)$ of the variance. The model
estimates $\hat\beta$ as that eigenvector from the simulated history, sign-normalised and
scaled so that its average loading is one; the credit index has relative loading one, so
its sensitivity $D_I s_I$ is directly comparable with the names' $D_k s_k \hat\beta_k$.

**Returns.** Over a period the bond earns the carry $s_{k,t} h$, is marked to market by
$-D_k \Delta s_{k,t}$ with spread duration $D_k$, and loses $\delta$ on default, whose
probability comes from the Merton distance to default under a Gaussian copula. The
expected period return is $\mu_k = (s_k - \delta P_k)h = \delta P_k\big((1+\pi)m_k - 1\big)h$,
positive for names quoted above their default risk and negative below.

**Allocation.** Mean-variance over the ten names and a credit index that carries the
level factor alone (unit relative loading, duration $D_I$, spread $s_I$ equal to the
average quoted spread, no excess carry), $\max_w w^\top\mu - \tfrac{\gamma}{2} w^\top \Sigma w$
subject to dollar neutrality of the name legs $\sum_k w_k = 0$ (the long and short
notionals are matched, so the book is a relative-value bet rather than a levered long)
and the factor-neutrality constraint $\sum_k w_k D_k s_k \hat\beta_k + w_I D_I s_I = 0$:
the names hold the relative-value tilt (long the names quoted too wide, short those
quoted too tight) and the index position absorbs their factor exposure. $\Sigma$ stacks
the factor and idiosyncratic mark-to-market risk with the one-factor default covariance.
The benchmark is the equal-weighted long-only book of the names, which bears the full
factor exposure.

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
| `horizon` | `1.0` | Horizon of the Merton default probability, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `risk_aversion` | `3.0` | Mean-variance risk aversion. |
| `max_weight` | `0.35` | Position cap per name (long = owning the bond, short = buying protection). |
| `factor_loadings` | `(1.25, 1.15, 1.05, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65)` | Loading of each name's relative spread change on the common credit level factor. |
| `factor_vol` | `0.4` | Annual volatility of the common credit level factor (relative spread change). |
| `idio_vol` | `0.04` | Annual volatility of each name's idiosyncratic relative spread change. |
| `durations` | `(4.5, 4.2, 4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6)` | Spread duration of each name's bond. |
| `index_duration` | `3.5` | Spread duration of the credit index used as the hedge instrument. |
| `index_cap` | `4.0` | Position cap on the index hedge (the names are capped by max_weight). |
| `mean_reversion` | `0.5` | Speed at which a spread reverts to its quoted level, per year. |
| `market_pd_multiple` | `(1.7, 0.6, 1.4, 0.7, 0.8, 1.6, 0.7, 1.5, 1.3, 0.9)` | Ratio of the market's estimate of each name's default probability to the model's (above 1 = quoted too wide, cheap). |
| `risk_premium` | `0.5` | Risk premium embedded in every quoted spread over the market's expected loss. |
| `history_months` | `120` | Length of the simulated spread history the PCA is estimated on. |
| `history_seed` | `99` | Random seed of the simulated spread history. |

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
PCA-Hedged Credit Carry  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.90%   +12.21%    0.483    0.698    -12.18%    -22.30%
benchmark (equal wt)       +1.28%    +9.44%    0.135    0.202     -4.27%    -16.86%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.348   yield +4.62 bps   vol +2.77 bps
vs benchmark          : alpha +5.81% p.a.   beta 0.253
model diagnostics     : carry_net_of_EL=0.0635375, factor_exposure_bench=0.221432, factor_exposure_model=5.86511e-18, gross_name_exposure=2.8, index_hedge_weight=-2.28155, loading_cosine=0.999987, loading_scale=1.10497, pc1_variance_share=0.987641
hit rate (positive yr): 73.8%
BENCHMARK_JSON {"alpha": 0.058113, "ann_vol": 0.122064, "ann_yield": 0.058974, "benchmark_ann_vol": 0.094384, "benchmark_ann_yield": 0.012788, "benchmark_cvar95": -0.042726, "benchmark_sharpe": 0.1355, "beta": 0.2525, "cvar95": -0.121788, "family": "credit", "hit_rate": 0.738, "index": 45, "max_drawdown": -0.223042, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4831, "sharpe_uplift": 0.3476, "slug": "credit-45-pca-hedged-credit-carry", "sortino": 0.6979, "title": "PCA-Hedged Credit Carry", "x_carry_net_of_EL": 0.063537, "x_factor_exposure_bench": 0.221432, "x_factor_exposure_model": 0.0, "x_gross_name_exposure": 2.8, "x_index_hedge_weight": -2.281554, "x_loading_cosine": 0.999987, "x_loading_scale": 1.104972, "x_pc1_variance_share": 0.987641}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.03%    12.13%    0.497
    11       6.14%    12.13%    0.506
    23       6.04%    12.16%    0.497
    41       6.06%    12.20%    0.497
    97       5.96%    12.18%    0.489
mean +/- sd      : 6.04% +/- 0.06%   Sharpe 0.497 +/- 0.006

[sensitivity] factor_vol sweep (n_paths=4000)
    factor_vol   ann yield   ann vol   Sharpe
          0.15       6.03%    10.07%    0.599
          0.25       6.06%    10.44%    0.581
           0.4       6.03%    12.13%    0.497
           0.6       5.19%    17.49%    0.296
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
5.90% with a Sharpe ratio of 0.48, against
1.28% and 0.14 for the benchmark — a
risk-adjusted uplift of +0.35 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`factor_vol`) to show how the yield/risk trade-off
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

The market's error about each name's default probability is a persistent
multiple, so the carry differential between cheap and rich names is a
first-order effect that survives the factor hedge. The loadings are
estimated on a history simulated with a fixed seed, independent of the
simulation seed, so every run uses the same estimated factor. The hedge
instrument is a credit index that carries the level factor and no excess
return; its position is bounded by ``index_cap`` and is reported in the
simulation output. The benchmark is the equal-weighted long-only book on
the same default and spread scenarios.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
