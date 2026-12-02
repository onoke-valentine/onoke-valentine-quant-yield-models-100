# Shot-Noise Default-Intensity Credit Book

**Model 42 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices ten bonds when default is the first jump of a Cox process
whose intensity is a shot-noise process: a long-run level plus the decaying
memory of macro-news and idiosyncratic shocks that arrive as Poisson events
and die out exponentially. Because the intensity is random, the survival
probability is the Laplace transform of the integrated intensity, which has a
closed form in terms of a one-dimensional integral, and the stationary
shot-noise state is a gamma random variable. By Jensen's inequality the
random intensity lowers the one-year default probability below the value
implied by the mean intensity, because defaults cluster in time; the market
quotes every name at a stale estimate of its long-run mean intensity and
ignores this clustering discount, while the model prices the full survival
curve and simulates the shot-noise paths. A long-only mean-variance
book overweights the names whose quote overstates their default intensity
and underweights the shot-sensitive ones; the benchmark is the equal-weighted
book on identical shot-noise scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Shot-noise intensity.** The intensity of name $k$ is
$\lambda_k(t) = \bar\lambda_k + a_k X_c(t) + b_k X_k(t)$ where $X_c$ and $X_k$
are independent shot-noise processes,
$X(t) = \sum_{T_i \le t} Y_i e^{-\delta(t - T_i)}$, driven by Poisson arrivals of
rate $\nu$ and exponential marks $Y_i$ of mean one. Defaults are the first jump
of a Cox process with intensity $\lambda_k$, independent across names given the
shot paths.

**Survival.** By the Cox property,
$S_k(t) = \mathbb{E}\big[e^{-\int_0^t \lambda_k(s)ds}\big] = e^{-\bar\lambda_k t}\, L_{a_k,\nu_c}(t)\, L_{b_k,\nu_i}(t)$
with the Laplace transform of the integrated shot noise

$$
L_{a,\nu}(t) = \exp\Big(-\nu \int_0^t \big[1 - \tfrac{1}{1 + a\, g(t-s)}\big]\,ds\Big), \qquad g(u) = \tfrac{1 - e^{-\delta u}}{\delta},
$$

where $1/(1+v)$ is the Laplace transform of an exponential mark. In stationarity
$X \sim \mathrm{Gamma}(\nu/\delta, 1)$ (shape, scale), with mean $\nu/\delta$
and variance $\nu/\delta$, and the per-period default probability follows from the
stationary Laplace transform $\mathbb{E}[e^{-uX}] = (1+u)^{-\nu/\delta}$.

**Pricing.** The market pays $s_k = \delta\, m_k\bar\lambda_k (1+\pi)$ where $m_k$ is
its (stale) estimate of the long-run mean intensity relative to the truth. By
Jensen's inequality $S_k(t) = \mathbb{E}[e^{-\int_0^t\lambda_k}] \ge e^{-\bar\lambda_k t}$,
so the model's expected loss $1 - S_k(t)$ lies *below* the mean-intensity value
$1 - e^{-\bar\lambda_k t}$ by a clustering discount that grows with $a_k^2$: defaults
arrive in bursts, and fewer names survive the typical year than a smooth
intensity would suggest is dangerous.

**Allocation.** Long-only mean-variance on the model's moments; the common
shot process is the source of default correlation. The benchmark is
equal-weighted on the same shot paths.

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
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `shot_share` | `(0.3, 0.25, 0.22, 0.35, 0.2, 0.25, 0.18, 0.18, 0.15, 0.15)` | Share of every name's long-run mean intensity that comes from the common shot-noise state. |
| `idio_loading_scale` | `0.5` | Idiosyncratic shot-noise sensitivity as a multiple of the common one. |
| `market_intensity_multiple` | `(1.4, 0.7, 1.2, 0.8, 1.5, 0.9, 1.3, 0.7, 1.6, 1.0)` | Ratio of the market's estimate of every name's long-run intensity to the truth. |
| `common_shot_rate` | `1.5` | Annual arrival rate of the common (macro news) shots. |
| `idiosyncratic_shot_rate` | `2.0` | Annual arrival rate of the idiosyncratic shots of every name. |
| `shot_decay` | `3.0` | Exponential decay rate of a shot's effect on the intensity. |
| `lgd` | `0.45` | Loss given default. |
| `risk_premium` | `0.5` | Multiple of the long-run expected loss at which the market quotes the spreads. |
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
Shot-Noise Default-Intensity Credit Book  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.72%    +5.09%    0.730    0.810     -4.09%    -10.28%
benchmark (equal wt)       +1.84%    +2.98%    0.618    0.675     -1.77%     -5.90%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.112   yield +1.88 bps   vol +2.11 bps
vs benchmark          : alpha +1.46% p.a.   beta 1.251
model diagnostics     : PD_1y=0.0820141, intensity_vol=0.0154989, market_PD_1y=0.0820955, spread_carry=0.0780634
hit rate (positive yr): 82.4%
BENCHMARK_JSON {"alpha": 0.014556, "ann_vol": 0.050921, "ann_yield": 0.037174, "benchmark_ann_vol": 0.029819, "benchmark_ann_yield": 0.018417, "benchmark_cvar95": -0.017748, "benchmark_sharpe": 0.6176, "beta": 1.251, "cvar95": -0.040874, "family": "credit", "hit_rate": 0.8241, "index": 42, "max_drawdown": -0.102799, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.73, "sharpe_uplift": 0.1124, "slug": "credit-42-shot-noise-default-intensity", "sortino": 0.8104, "title": "Shot-Noise Default-Intensity Credit Book", "x_PD_1y": 0.082014, "x_intensity_vol": 0.015499, "x_market_PD_1y": 0.082095, "x_spread_carry": 0.078063}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.73%     5.10%    0.730
    11       3.63%     5.17%    0.703
    23       3.59%     5.16%    0.694
    41       3.71%     5.08%    0.729
    97       3.74%     5.07%    0.738
mean +/- sd      : 3.68% +/- 0.07%   Sharpe 0.719 +/- 0.019

[sensitivity] common_shot_rate sweep (n_paths=4000)
common_shot_rate   ann yield   ann vol   Sharpe
           0.5       3.37%     5.37%    0.628
             1       3.63%     5.15%    0.704
           1.5       3.73%     5.10%    0.730
             3       4.12%     4.78%    0.862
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
3.72% with a Sharpe ratio of 0.73, against
1.84% and 0.62 for the benchmark — a
risk-adjusted uplift of +0.11 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`common_shot_rate`) to show how the yield/risk trade-off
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

The shot-noise state is simulated exactly (Poisson counts,
uniform arrival times, exponential marks) and the default draw uses the exact
integrated intensity of the period, so the only discretisation is the period
length. The market's quotes use the long-run mean intensity; the model's
closed-form survival includes both the stationary state and the new shots of
the period.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
