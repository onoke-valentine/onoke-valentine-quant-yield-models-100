# Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation

**Model 28 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Models default contagion with a multivariate Hawkes process: every default
permanently raises the baseline intensity of the defaulting name and of its
sector peers, with an exponential decay. The stationary intensity is the
linear system (I − Α)⁻¹μ, the quoted spreads are set on it and the model sells
protection on the names whose spread most exceeds their stationary expected
loss per unit of clustered-loss volatility.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Hawkes intensity.** The default intensity of name $k$ is

$$
\lambda_k(t) = \mu_k + \sum_{j}\int_{0}^{t} \alpha_{kj}\,e^{-\beta(t-s)}\,dN_j(s),
\qquad
\alpha_{kj} = \begin{cases}\alpha^{\text{self}} & k = j\\ \alpha^{\text{cross}} & \text{same sector},\ k \ne j\\ 0 & \text{otherwise,}\end{cases}
$$

so a default of name $j$ adds $\alpha_{kj}$ to the intensity of name $k$, decaying at rate $\beta$.
Over a sub-step $\Delta$ the intensity is updated exactly in distribution-free form as

$$
\lambda(t+\Delta) = \mu + (\lambda(t) - \mu)e^{-\beta\Delta} + c_\Delta\,\alpha\,\Delta N(t+\Delta),
\qquad \Delta N_k \sim \mathrm{Bernoulli}\big(1 - e^{-\lambda_k(t)\Delta}\big),
$$

where the jump is rescaled by $c_\Delta = (1-e^{-\beta\Delta})/(\beta\Delta)$: an event at the
start of a sub-step adds $c_\Delta\alpha\,\Delta/(1-e^{-\beta\Delta}) = \alpha/\beta$ of
intensity-time over the remaining grid, so the discrete scheme has exactly the
continuous-time stationary intensity $(I - \alpha/\beta)^{-1}\mu$ instead of inflating it.

**Stationary intensity.** Taking expectations, $\mathbb E[\lambda] = \mu + \mathrm{A}\,\mathbb E[\lambda]$
with $\mathrm{A}_{kj} = \alpha_{kj}/\beta$, hence

$$
\bar\lambda = (I - \mathrm{A})^{-1}\mu, \qquad \text{stable iff } \rho(\mathrm{A}) < 1,
$$

$\rho(\mathrm{A})$ the spectral radius (the branching ratio). Clustering makes
the loss distribution over-dispersed: for the same mean its variance exceeds
that of the Poisson model obtained with $\alpha = 0$.

**Allocation.** The quoted spread $s_k$ compensates the stationary expected loss
$\delta\bar\lambda_k$ with a name-specific multiple, so $\mu_k = (s_k - \delta\bar\lambda_k)h$;
the covariance comes from a fixed-seed simulation of the Hawkes losses and the
book is allocated by long-only mean-variance. The benchmark simulation uses the
same intensity paths.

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
| `baseline_intensity` | `(0.02894, 0.05781, 0.0145, 0.10594, 0.01894, 0.14406, 0.04781, 0.0045)` | Exogenous (background) default intensity of every name, per year. |
| `excitation_self` | `0.6` | Intensity added by a name's own default (self-excitation), per year. |
| `excitation_cross` | `0.3` | Intensity added by a default of another name in the same sector, per year. |
| `excitation_decay` | `8.0` | Exponential decay rate of the excitation, per year. |
| `sector_of_name` | `(0, 0, 0, 0, 1, 1, 1, 1)` | Sector index of every name (cross-excitation acts within a sector). |
| `lgd` | `0.45` | Loss given default. |
| `quoted_spreads` | `(4.06, 2.305, 2.8, 3.34, 2.935, 3.7, 5.5, 0.64)` | Quoted CDS spread of every name, in percent. |
| `substeps` | `4` | Simulation sub-steps per period (Ogata thinning is approximated by an Euler grid). |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `5.0` | Mean-variance risk aversion. |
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
Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.09%    +3.72%    0.560    0.647     -4.92%     -7.68%
benchmark (equal wt)       +0.20%    +3.94%    0.050    0.054     -5.61%     -9.90%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.510   yield +1.89 bps   vol -0.21 bps
vs benchmark          : alpha +1.99% p.a.   beta 0.652
model diagnostics     : branching_ratio=0.1875, expected_loss_weighted=0.0180965, simulated_intensity_weighted=0.0398823, stationary_intensity_weighted=0.0402145
hit rate (positive yr): 82.6%
BENCHMARK_JSON {"alpha": 0.019893, "ann_vol": 0.037223, "ann_yield": 0.020857, "benchmark_ann_vol": 0.039356, "benchmark_ann_yield": 0.001961, "benchmark_cvar95": -0.056146, "benchmark_sharpe": 0.0498, "beta": 0.6524, "cvar95": -0.049184, "family": "credit", "hit_rate": 0.8256, "index": 28, "max_drawdown": -0.076786, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5603, "sharpe_uplift": 0.5105, "slug": "credit-28-hawkes-self-exciting-default-intensity", "sortino": 0.6471, "title": "Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation", "x_branching_ratio": 0.1875, "x_expected_loss_weighted": 0.018097, "x_simulated_intensity_weighted": 0.039882, "x_stationary_intensity_weighted": 0.040214}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.06%     3.77%    0.547
    11       2.00%     3.82%    0.525
    23       2.11%     3.69%    0.573
    41       2.14%     3.66%    0.585
    97       2.07%     3.79%    0.546
mean +/- sd      : 2.08% +/- 0.05%   Sharpe 0.555 +/- 0.024

[sensitivity] excitation_cross sweep (n_paths=4000)
excitation_cross   ann yield   ann vol   Sharpe
             0       2.48%     3.29%    0.752
           0.3       2.06%     3.77%    0.547
           0.6       1.58%     4.31%    0.365
             1       0.63%     5.15%    0.122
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
2.09% with a Sharpe ratio of 0.56, against
0.20% and 0.05 for the benchmark — a
risk-adjusted uplift of +0.51 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`excitation_cross`) to show how the yield/risk trade-off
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

Ogata's thinning is approximated by a four-sub-step Euler grid per
month; the branching ratio of the calibrated excitation keeps the process far from
instability. Defaults are treated as renewing events of a
rolling book, so a name can be hit more than once.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
