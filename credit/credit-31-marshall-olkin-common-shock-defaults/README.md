# Marshall-Olkin Common-Shock Default Dependence

**Model 31 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Models default dependence with the Marshall-Olkin shock model: every
name carries an idiosyncratic Poisson default clock, but sector and economy-wide
shocks arrive on their own Poisson processes and trigger several names at once,
so default times share a singular component. The model knows each name's
probability of being carried away by a shock, while the market prices every
name on its sector's average susceptibility plus a premium. The mean-variance
book therefore tilts towards names that are overcharged for shock risk they
do not actually carry, and is compared with an equal-weighted book on the same
shock paths.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Shock model.** Name $k$ in sector $s(k)$ defaults at the first jump of three
independent Poisson processes: its own clock (rate $\lambda_k$), the sector
clock (rate $\lambda_{s}$, a jump carries $k$ away with probability $\pi_k$)
and the global clock (rate $\lambda_g$, susceptibility $\pi_g$). Summing a
geometric series over the number of shocks in $[0,t]$ gives the marginal and
joint survivals

$$
Q_k(t) = \mathbb E\big[(1-\pi_k)^{N_s(t)}(1-\pi_g)^{N_g(t)}\big]e^{-\lambda_k t}
= e^{-\Lambda_k t}, \qquad
\Lambda_k = \lambda_k + \lambda_s\pi_k + \lambda_g\pi_g,
$$

$$
Q_{kj}(t) = e^{-\Lambda_{kj} t}, \qquad
\Lambda_{kj} = \lambda_k + \lambda_j + \lambda_g(2\pi_g - \pi_g^2) +
\begin{cases}
\lambda_s\,(\pi_k + \pi_j - \pi_k\pi_j), & s(k) = s(j) = s,\\
\lambda_{s(k)}\pi_k + \lambda_{s(j)}\pi_j, & \text{otherwise},
\end{cases}
$$

so $\mathbb P(\tau_k \le t, \tau_j \le t) = 1 - Q_k - Q_j + Q_{kj}$ exceeds the
product of the marginals whenever the two names share a clock: the default-time
copula has a singular component (simultaneous defaults) that Gaussian or
Archimedean copulas cannot reproduce.

**Mispricing.** The market quotes $s_k = \delta\,\Lambda^{mkt}_k (1 + \pi)$ with
$\Lambda^{mkt}_k = \lambda_k + \lambda_s \bar\pi_{s(k)} + \lambda_g \pi_g$, the
sector-average susceptibility $\bar\pi_s$. The model's expected loss is
$\delta\,\Lambda_k$, so the per-period carry is $\delta\big[(1+\pi)\Lambda^{mkt}_k - \Lambda_k\big]h$,
positive for names with $\pi_k < \bar\pi_s$.

**Allocation.** $\mu = (s - \delta\,p)h$ with $p_k = 1 - e^{-\Lambda_k h}$; the
covariance of the per-period losses comes from a fixed-seed simulation of the
shock model, which embeds the co-default spikes. Long-only mean-variance with a
position cap; the simulation draws idiosyncratic, sector and global shocks
independently each period (rolling book) for the model and the benchmark alike.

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
| `idiosyncratic_intensity` | `(0.01, 0.012, 0.008, 0.02, 0.015, 0.011, 0.018, 0.006, 0.025, 0.03)` | Idiosyncratic Poisson default intensity of every name, per year. |
| `shock_susceptibility` | `(0.95, 0.85, 0.75, 0.15, 0.1, 0.9, 0.7, 0.5, 0.2, 0.1)` | Probability that name k defaults when its sector shock arrives (the model's information). |
| `sector_of_name` | `(0, 0, 0, 0, 1, 1, 1, 1, 1, 1)` | Sector index of every name (0 or 1); each sector has its own shock process. |
| `sector_shock_rate` | `(0.06, 0.045)` | Annual arrival rate of the common shock of each sector. |
| `global_shock_rate` | `0.02` | Annual arrival rate of the economy-wide shock. |
| `global_susceptibility` | `0.25` | Probability that any name defaults when the global shock arrives. |
| `market_susceptibility` | `(0.56, 0.48)` | Sector-average susceptibility the market attributes to every name in that sector. |
| `lgd` | `0.45` | Loss given default. |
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
Marshall-Olkin Common-Shock Default Dependence  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.95%    +4.12%    0.473    0.582     -4.48%     -7.63%
benchmark (equal wt)       +0.86%    +4.53%    0.191    0.221     -5.44%     -9.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.282   yield +1.08 bps   vol -0.41 bps
vs benchmark          : alpha +1.43% p.a.   beta 0.624
model diagnostics     : EL_annual=0.0151619, PD_weighted=0.0336931, co_default_probability_01=0.042, shock_share_of_EL=0.351192, spread_carry=0.0355671
hit rate (positive yr): 81.6%
BENCHMARK_JSON {"alpha": 0.01427, "ann_vol": 0.041178, "ann_yield": 0.019462, "benchmark_ann_vol": 0.045301, "benchmark_ann_yield": 0.008632, "benchmark_cvar95": -0.054428, "benchmark_sharpe": 0.1906, "beta": 0.6239, "cvar95": -0.044831, "family": "credit", "hit_rate": 0.8157, "index": 31, "max_drawdown": -0.076288, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4726, "sharpe_uplift": 0.2821, "slug": "credit-31-marshall-olkin-common-shock-defaults", "sortino": 0.5815, "title": "Marshall-Olkin Common-Shock Default Dependence", "x_EL_annual": 0.015162, "x_PD_weighted": 0.033693, "x_co_default_probability_01": 0.042, "x_shock_share_of_EL": 0.351192, "x_spread_carry": 0.035567}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.92%     4.10%    0.467
    11       1.90%     4.17%    0.456
    23       1.94%     4.12%    0.471
    41       1.98%     4.07%    0.487
    97       1.97%     4.08%    0.484
mean +/- sd      : 1.94% +/- 0.04%   Sharpe 0.473 +/- 0.013

[sensitivity] risk_premium sweep (n_paths=4000)
  risk_premium   ann yield   ann vol   Sharpe
          0.25       1.31%     4.08%    0.322
           0.5       1.92%     4.10%    0.467
          0.75       2.53%     4.13%    0.612
             1       3.15%     4.16%    0.758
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
1.95% with a Sharpe ratio of 0.47, against
0.86% and 0.19 for the benchmark — a
risk-adjusted uplift of +0.28 Sharpe points.**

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

The shock rates and susceptibilities are illustrative; calibrating
them to co-default frequencies (or to index tranche quotes) would be the
natural extension. The rolling-book convention resets the clocks every period,
so the simulation measures the one-period loss distribution rather than the
multi-year default-time dependence of the Marshall-Olkin copula.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
