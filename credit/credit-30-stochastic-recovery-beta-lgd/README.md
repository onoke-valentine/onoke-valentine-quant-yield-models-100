# Stochastic Recovery: Beta-Distributed Loss Given Default

**Model 30 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices recovery risk explicitly. Each obligor's loss given default is a
beta variable with its own mean and volatility, so the default loss has a
second source of randomness on top of the Bernoulli default event. The
allocation maximises the spread carry net of expected loss with a covariance
that includes the recovery variance — the benchmark ignores it and
over-weights the names with the most uncertain recovery.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Beta recovery.** The loss given default of obligor $k$ is
$\delta_k \sim \mathrm{Beta}(a_k, b_k)$ with mean $m_k$ and volatility $v_k$,

$$
a_k = m_k\Big(\frac{m_k(1-m_k)}{v_k^2} - 1\Big), \qquad b_k = (1-m_k)\Big(\frac{m_k(1-m_k)}{v_k^2} - 1\Big),
\qquad \mathbb E[\delta_k^2] = m_k^2 + v_k^2 .
$$

**Default loss moments.** With $D_k$ the Bernoulli default indicator (Merton
distance-to-default probability $p_k$, Gaussian copula across obligors) the
period loss $L_k = \delta_k D_k$ has

$$
\mathbb E[L_k] = m_k p_k, \qquad
\mathrm{Var}[L_k] = \mathbb E[\delta_k^2]\,p_k - m_k^2 p_k^2 = \underbrace{m_k^2 p_k(1-p_k)}_{\text{default risk}} + \underbrace{v_k^2 p_k}_{\text{recovery risk}},
$$

and across obligors $\mathrm{Cov}[L_i, L_j] = m_i m_j\,\mathrm{Cov}[D_i, D_j]$,
the one-factor copula giving $\mathrm{Cov}[D_i,D_j] \approx \rho\,s_i s_j$ with
$s_k = \sqrt{p_k(1-p_k)}$ and $(1-\rho)$ on the diagonal.

**Allocation.** $\mu_k = (s_k - m_k p_k)h$ and $\Sigma$ as above; long-only
mean-variance. The simulation draws the default indicators from the copula and
an independent beta recovery for every default, so the simulated loss variance
reproduces the decomposition.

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
| `spreads` | `(11.97, 8.14, 11.4, 5.7, 3.91, 2.49, 1.76, 1.86, 0.68, 0.9)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `correlation` | `0.18` | One-factor asset correlation of the Gaussian copula linking the defaults. |
| `lgd_mean` | `(0.55, 0.4, 0.65, 0.3, 0.7, 0.25, 0.5, 0.35, 0.6, 0.45)` | Mean of the beta-distributed loss given default of every obligor. |
| `lgd_vol` | `(0.2, 0.08, 0.25, 0.06, 0.28, 0.05, 0.15, 0.1, 0.22, 0.07)` | Volatility of the beta-distributed loss given default of every obligor. |
| `lgd_vol_scale` | `1.0` | Multiplier applied to every recovery volatility (the sensitivity knob). |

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
Stochastic Recovery: Beta-Distributed Loss Given Default  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.38%    +9.42%    0.359    0.403     -9.67%    -18.85%
benchmark (equal wt)       +1.58%    +5.13%    0.308    0.380     -4.10%    -10.07%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.052   yield +1.81 bps   vol +4.29 bps
vs benchmark          : alpha +1.09% p.a.   beta 1.628
model diagnostics     : EL_annual=0.0601256, PD_weighted=0.0102105, UL_annual=0.116008, expected_lgd_weighted=0.498002
hit rate (positive yr): 76.1%
BENCHMARK_JSON {"alpha": 0.010944, "ann_vol": 0.094209, "ann_yield": 0.033831, "benchmark_ann_vol": 0.051283, "benchmark_ann_yield": 0.015772, "benchmark_cvar95": -0.040986, "benchmark_sharpe": 0.3076, "beta": 1.6282, "cvar95": -0.096698, "family": "credit", "hit_rate": 0.7611, "index": 30, "max_drawdown": -0.18848, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3591, "sharpe_uplift": 0.0515, "slug": "credit-30-stochastic-recovery-beta-lgd", "sortino": 0.4033, "title": "Stochastic Recovery: Beta-Distributed Loss Given Default", "x_EL_annual": 0.060126, "x_PD_weighted": 0.01021, "x_UL_annual": 0.116008, "x_expected_lgd_weighted": 0.498002}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.49%     9.30%    0.375
    11       3.45%     9.39%    0.367
    23       3.36%     9.44%    0.355
    41       3.33%     9.44%    0.352
    97       3.29%     9.49%    0.346
mean +/- sd      : 3.38% +/- 0.08%   Sharpe 0.359 +/- 0.012

[sensitivity] lgd_vol_scale sweep (n_paths=4000)
 lgd_vol_scale   ann yield   ann vol   Sharpe
          0.25       3.46%     9.45%    0.366
           0.5       3.42%     9.47%    0.361
             1       3.49%     9.30%    0.375
           1.5       3.27%     9.51%    0.344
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
3.38% with a Sharpe ratio of 0.36, against
1.58% and 0.31 for the benchmark — a
risk-adjusted uplift of +0.05 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`lgd_vol_scale`) to show how the yield/risk trade-off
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

The volatility sweep scales every recovery volatility by
`lgd_vol_scale` (1.0 at the base case). Recovery draws are independent of the
default event and across obligors; a correlation between recovery and
macroeconomic conditions (bad states → low recoveries) would be the natural
extension.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
