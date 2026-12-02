# CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion

**Model 25 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Runs the CDS–cash basis of ten names: buy the cash bond, buy CDS
protection and earn the asset-swap spread minus the CDS premium while the
basis mean-reverts. Each basis follows a correlated Ornstein–Uhlenbeck process,
so the expected return of a basis position is its carry plus the duration-scaled
reversion pull towards the long-run level, minus a small residual default loss.
The model concentrates on the names whose basis is furthest from its mean per
unit of basis volatility.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Basis dynamics.** The basis of name $k$, $b_k = s^{\text{ASW}}_k - s^{\text{CDS}}_k$
in percent, follows an Ornstein–Uhlenbeck process driven by a common factor and
an idiosyncratic shock,

$$
db_k = \kappa_k\,(\theta_k - b_k)\,dt + \sigma_k\big(\sqrt\rho\,dW + \sqrt{1-\rho}\,dW_k\big),
$$

with mean-reversion speed $\kappa_k$, long-run level $\theta_k$ and volatility
$\sigma_k$. The discretised step over a period $h$ is exact in the mean and
variance: $b_k(t+h) = b_k(t) + \kappa_k(\theta_k - b_k(t))h + \sigma_k\sqrt h\,(\sqrt\rho\,z + \sqrt{1-\rho}\,e_k)$.

**Position P&L.** A long-basis position (long the cash bond, long CDS protection)
earns the basis as carry, is marked to market through the spread duration $D_k$,
and keeps a residual default risk $\eta\,\delta$ that the hedge does not cover
(a recovery mismatch), so per period

$$
R_k(t) = b_k(t)\,h + D_k\,\big(b_k(t+h) - b_k(t)\big) - \eta\,\delta\,\mathbf 1\{\text{default}_k\},
\qquad \mathbb P(\text{default}_k) = \big(1 - e^{-\lambda_k h}\big),
$$

with $\lambda_k$ the CDS-implied intensity. Taking expectations over the OU path, $\mathbb E[b_k(t)] = \theta_k + (b_k(0) - \theta_k)e^{-\kappa_k t}$,
so the expected basis converges within about $1/\kappa_k$ years and the
convergence gain is earned once. Averaged over the $T$ periods the expected
return of name $k$ is

$$
\mu_k = \frac{h}{T}\sum_{t=0}^{T-1} \mathbb E[b_k(t)] + \frac{D_k\,\big(\mathbb E[b_k(T)] - b_k(0)\big)}{T} - \eta\,\delta\,(1 - e^{-\lambda_k h}),
\qquad
\Sigma = \mathrm{diag}(D\sigma\sqrt h)\,\big(\rho\,\mathbf 1\mathbf 1^\top + (1-\rho) I\big)\,\mathrm{diag}(D\sigma\sqrt h),
$$

the OU increment having variance $\sigma_k^2 h$ whatever the current level.

**Allocation.** The book is allocated by long-only mean-variance on these
moments: names far below their long-run level offer a large convergence gain,
names far above face an expected tightening larger than their carry. The
simulation evolves the bases with the exact OU step and realises the carry,
the mark-to-market and the residual default loss, so the expected simulated
reversion equals the model value.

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
| `T` | `36` | Number of simulated periods (horizon = `T / ppy` years). |
| `basis_now` | `(1.2, -0.8, 1.6, -0.35, 2.1, -1.4, 0.9, 1.5, -0.6, 1.8)` | Current CDS-cash basis of each name (asset-swap spread minus CDS spread), in percent. |
| `basis_mean` | `(0.15, 0.2, 0.1, 0.25, 0.05, 0.15, 0.2, 0.1, 0.25, 0.15)` | Long-run level of each basis, in percent. |
| `basis_kappa` | `(1.8, 2.6, 1.5, 3.2, 2.0, 3.0, 2.4, 1.6, 3.6, 2.2)` | Mean-reversion speed of each basis, per year. |
| `basis_vol` | `(0.42, 0.55, 0.38, 0.62, 0.48, 0.35, 0.5, 0.44, 0.58, 0.4)` | Volatility of each basis, in percent per square-root year. |
| `basis_duration` | `(4.0, 5.5, 3.5, 6.0, 4.5, 3.0, 5.0, 3.8, 6.5, 4.2)` | Spread duration scaling the mark-to-market of the basis position. |
| `cds_spreads` | `(2.8, 1.1, 5.5, 1.6, 7.9, 0.8, 3.9, 1.4, 6.4, 2.2)` | CDS spread of each name, in percent (drives the residual default risk). |
| `lgd` | `0.45` | Loss given default of the cash bond. |
| `hedge_residual` | `0.08` | Fraction of the loss given default that the CDS hedge does not cover. |
| `correlation` | `0.3` | Correlation of the basis innovations across names. |
| `mtm_vol` | `0.004` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion. |
| `max_weight` | `0.3` | Long-only position cap per name. |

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
CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion  [credit]
scenarios: 10000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.54%    +2.38%    0.646    1.107     +0.48%     -2.68%
benchmark (equal wt)       -0.52%    +1.56%   -0.336   -0.446     -1.32%     -2.93%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.982   yield +2.06 bps   vol +0.83 bps
vs benchmark          : alpha +2.18% p.a.   beta 1.217
model diagnostics     : current_basis_weighted=-0.00875, expected_reversion_weighted=0.0506159, realised_reversion_weighted=0.0506664, residual_pd_weighted=0.00504269
hit rate (positive yr): 99.8%
BENCHMARK_JSON {"alpha": 0.021824, "ann_vol": 0.02385, "ann_yield": 0.015405, "benchmark_ann_vol": 0.015586, "benchmark_ann_yield": -0.005243, "benchmark_cvar95": -0.013205, "benchmark_sharpe": -0.3364, "beta": 1.2167, "cvar95": 0.004833, "family": "credit", "hit_rate": 0.998, "index": 25, "max_drawdown": -0.026772, "n_paths": 10000, "n_periods": 36, "seed": 7, "sharpe": 0.6459, "sharpe_uplift": 0.9823, "slug": "credit-25-cds-cash-basis-ornstein-uhlenbeck", "sortino": 1.107, "title": "CDS\u2013Cash Basis Trades with Ornstein\u2013Uhlenbeck Mean Reversion", "x_current_basis_weighted": -0.00875, "x_expected_reversion_weighted": 0.050616, "x_realised_reversion_weighted": 0.050666, "x_residual_pd_weighted": 0.005043}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.55%     2.37%    0.652
    11       1.54%     2.40%    0.641
    23       1.52%     2.38%    0.638
    41       1.55%     2.38%    0.651
    97       1.53%     2.38%    0.643
mean +/- sd      : 1.54% +/- 0.01%   Sharpe 0.645 +/- 0.006

[sensitivity] correlation sweep (n_paths=4000)
   correlation   ann yield   ann vol   Sharpe
          0.05       1.55%     2.05%    0.757
           0.3       1.55%     2.37%    0.652
           0.6       1.54%     2.71%    0.568
           0.9       1.53%     3.02%    0.508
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
1.54% with a Sharpe ratio of 0.65, against
-0.52% and -0.34 for the benchmark — a
risk-adjusted uplift of +0.98 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`correlation`) to show how the yield/risk trade-off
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

The basis trade is funded at the same rate on both legs, so the carry is
the basis itself. The residual default loss is a recovery mismatch, not a
full default loss — the CDS hedge covers the principal. The allocation is
myopic (based on the current basis); the simulation holds the position.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
