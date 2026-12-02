# Vasicek Pool Losses and Synthetic CDO Tranche Allocation

**Model 21 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Allocates notional across the tranches of two synthetic collateralised
debt obligations. Each pool's loss fraction follows the Vasicek
large-homogeneous-pool law — conditional on a single systematic factor the
loss is deterministic — so every tranche's expected loss and the whole
tranche covariance matrix are available by Gauss–Hermite quadrature. The
model sells protection on the tranches whose running spread most exceeds the
expected loss per unit of tranche risk.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Vasicek pool loss.** For a pool with default probability $p$, loss given
default $\delta$ and asset correlation $\rho$, conditional on the systematic
factor $Z \sim N(0,1)$ the fraction of the pool lost at maturity is

$$
L(Z) = \delta\,\Phi\!\left(\frac{\Phi^{-1}(p) + \sqrt{\rho}\,Z}{\sqrt{1-\rho}}\right),
$$

the large-homogeneous-pool limit of the Gaussian copula: the law of large
numbers makes the realised default fraction equal to the conditional default
probability. The two pools' factors are correlated by $\rho_F$.

**Tranche loss.** A tranche attaching at $A$ and detaching at $D$ loses

$$
\ell(Z) = \frac{\big(\min(L(Z), D) - A\big)^+}{D - A},
$$

a fraction of its own notional. Its expected loss $\mathbb E[\ell]$ and the
covariance $\mathrm{Cov}(\ell_i, \ell_j)$ across tranches are evaluated with a
$24 \times 24$ Gauss–Hermite grid on the two factors:

$$
\mathbb E[\ell] = \sum_n \omega_n\,\ell(z_n), \qquad
\Sigma_{ij} = \sum_n \omega_n\,\ell_i(z_n)\ell_j(z_n) - \mathbb E[\ell_i]\,\mathbb E[\ell_j].
$$

**Allocation.** The protection seller of tranche $i$ earns the running spread
$s_i$ and pays $\ell_i$, so the per-period moments are $\mu_i = (s_i - \mathbb E[\ell_i])h$
and $\Sigma h^2$, and the book is allocated by long-only mean-variance. The
simulation draws the two factors every period and realises $\ell(Z)$, so the
expected simulated loss equals the quadrature value.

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
| `pool_pd` | `(0.045, 0.012)` | Annual default probability of the obligors of each pool (high-yield, investment-grade). |
| `pool_lgd` | `(0.55, 0.5)` | Loss given default of each pool. |
| `pool_correlation` | `(0.2, 0.08)` | Vasicek asset correlation of each pool. |
| `tranche_pool` | `(0, 0, 0, 1, 1, 1)` | Pool each tranche is issued on. |
| `tranche_attach` | `(0.03, 0.07, 0.15, 0.01, 0.03, 0.07)` | Attachment point of each tranche, as a fraction of the pool notional. |
| `tranche_detach` | `(0.07, 0.15, 0.3, 0.03, 0.07, 0.15)` | Detachment point of each tranche, as a fraction of the pool notional. |
| `tranche_spreads` | `(10.5, 4.2, 0.9, 3.8, 0.75, 0.18)` | Quoted running spread of each tranche, in percent of tranche notional per year. |
| `factor_correlation` | `0.45` | Correlation between the two pool factors. |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.5` | Long-only position cap per tranche. |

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
Vasicek Pool Losses and Synthetic CDO Tranche Allocation  [credit]
scenarios: 10000   periods: 5   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.88%    +1.60%    0.553    1.125     -3.14%     -1.49%
benchmark (equal wt)       -0.30%    +5.76%   -0.051   -0.064    -10.22%     -9.36%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.604   yield +1.18 bps   vol -4.17 bps
vs benchmark          : alpha +0.92% p.a.   beta 0.234
model diagnostics     : expected_loss_weighted=0.00395156, expected_net_spread_weighted=0.00922835, junior_tranche_expected_loss=0.0369227, spread_weighted=0.0131799
hit rate (positive yr): 88.3%
BENCHMARK_JSON {"alpha": 0.009217, "ann_vol": 0.015976, "ann_yield": 0.008838, "benchmark_ann_vol": 0.057632, "benchmark_ann_yield": -0.00295, "benchmark_cvar95": -0.102195, "benchmark_sharpe": -0.0512, "beta": 0.2337, "cvar95": -0.031366, "family": "credit", "hit_rate": 0.8827, "index": 21, "max_drawdown": -0.014884, "n_paths": 10000, "n_periods": 5, "seed": 7, "sharpe": 0.5532, "sharpe_uplift": 0.6044, "slug": "credit-21-vasicek-pool-synthetic-cdo-tranches", "sortino": 1.1253, "title": "Vasicek Pool Losses and Synthetic CDO Tranche Allocation", "x_expected_loss_weighted": 0.003952, "x_expected_net_spread_weighted": 0.009228, "x_junior_tranche_expected_loss": 0.036923, "x_spread_weighted": 0.01318}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.89%     1.57%    0.569
    11       0.92%     1.56%    0.590
    23       0.88%     1.59%    0.552
    41       0.86%     1.60%    0.534
    97       0.87%     1.61%    0.538
mean +/- sd      : 0.88% +/- 0.03%   Sharpe 0.557 +/- 0.023

[sensitivity] factor_correlation sweep (n_paths=4000)
factor_correlation   ann yield   ann vol   Sharpe
           0.1       0.90%     1.59%    0.568
           0.3       0.90%     1.58%    0.569
          0.45       0.89%     1.57%    0.569
           0.7       0.89%     1.56%    0.567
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
0.88% with a Sharpe ratio of 0.55, against
-0.29% and -0.05 for the benchmark — a
risk-adjusted uplift of +0.60 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`factor_correlation`) to show how the yield/risk trade-off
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

The pools are homogeneous and large enough for the Vasicek limit to be
exact, so the model has no idiosyncratic risk — all tranche volatility is
systematic. Spreads are quoted running spreads on the tranche notional; an
upfront payment (common for equity tranches) is not modelled.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
