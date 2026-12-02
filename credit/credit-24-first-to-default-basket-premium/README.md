# First-to-Default Basket Premium Allocation

**Model 24 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Sells first-to-default protection on six overlapping baskets of five
obligors. The fair premium of every basket is obtained from the survival
function of the minimum of the obligors' default times under a one-factor
Gaussian copula (Gauss–Hermite quadrature); quoted premiums are the fair
value times a basket-specific multiple. The model concentrates on the baskets
whose premium most exceeds the expected first-default loss per unit of
risk, accounting for the obligors the baskets share.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**First-to-default survival.** Obligor $k$ defaults at $\tau_k$ with
$Q_k(t) = \mathbb P(\tau_k > t) = e^{-\lambda_k t}$, the intensity being implied
by the CDS spread through the recovery-of-par relation. Under the one-factor
Gaussian copula the asset shocks are $x_k = \sqrt\rho\,Z + \sqrt{1-\rho}\,\epsilon_k$
and, conditional on $Z$, the default times are independent, so the survival
function of the basket's first default is

$$
Q_B(t) = \mathbb E_Z\Big[\prod_{k \in B} \Phi\Big(\frac{\Phi^{-1}(Q_k(t)) - \sqrt\rho\,Z}{\sqrt{1-\rho}}\Big)\Big]
\;\approx\; \sum_n \omega_n \prod_{k \in B} \Phi\Big(\frac{\Phi^{-1}(Q_k(t)) - \sqrt\rho\,z_n}{\sqrt{1-\rho}}\Big),
$$

a Gauss–Hermite sum.

**Fair premium.** The protection seller receives $s_B$ per year while the
basket is alive and pays $\delta$ at the first default. Equating the premium
and default legs over the discretised horizon,

$$
s_B^{\text{fair}} = \frac{\delta\,\big(1 - Q_B(T)\big)}{h \sum_{j=1}^{T} Q_B(t_{j-1})},
\qquad \text{quoted } s_B = m_B\,s_B^{\text{fair}}
$$

with $m_B$ the basket's market multiple. Because $Q_B \le Q_k$ for every member,
the basket premium is at least the fair single-name premium of each of its
obligors. The expected annual return of the basket is
$s_B D_B - \delta\,(1 - Q_B(T))/T$ where $D_B = h\sum_j Q_B(t_{j-1})/T$ is the
expected fraction of the horizon during which the premium is earned.

**Allocation.** The baskets share obligors, so their first-default events are
strongly dependent through the common factor. Their loss covariance is
evaluated with a fixed-seed simulation of the copula default times and the
book is allocated by long-only mean-variance. The benchmark simulation draws
the same default times and realises the premium while alive and the loss at
the first default, so the expected simulated loss equals the model value.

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
| `T` | `3` | Number of simulated periods (horizon = `T / ppy` years). |
| `obligor_spreads` | `(3.2, 1.45, 6.8, 2.1, 9.4, 0.95, 4.6, 1.8, 7.5, 2.6)` | CDS spread of each obligor, in percent. |
| `lgd` | `0.55` | Loss given default paid on the first default. |
| `correlation` | `0.25` | Asset correlation of the Gaussian copula linking the obligors. |
| `baskets` | `((0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (0, 2, 4, 6, 8), (1, 3, 5, 7, 9), (0, 1, 5, 6, 7), (2, 3, 4, 8, 9))` | Obligors (indices) of each first-to-default basket. |
| `premium_multiple` | `(1.3, 0.9, 1.6, 0.85, 1.45, 1.0)` | Quoted premium of each basket as a multiple of its model fair premium. |
| `mtm_vol` | `0.005` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion. |
| `max_weight` | `0.4` | Long-only position cap per basket. |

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
First-to-Default Basket Premium Allocation  [credit]
scenarios: 10000   periods: 3   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.18%   +10.33%    0.308    0.481    -14.12%     -6.95%
benchmark (equal wt)       +1.40%   +10.99%    0.128    0.176    -14.57%     -8.35%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.180   yield +1.78 bps   vol -0.66 bps
vs benchmark          : alpha +1.84% p.a.   beta 0.944
model diagnostics     : expected_first_default_loss_weighted=0.09556, fair_premium_weighted=0.12894, premium_duration_weighted=0.781746, quoted_premium_weighted=0.184552
hit rate (positive yr): 59.6%
BENCHMARK_JSON {"alpha": 0.018405, "ann_vol": 0.103322, "ann_yield": 0.031798, "benchmark_ann_vol": 0.109918, "benchmark_ann_yield": 0.014026, "benchmark_cvar95": -0.145724, "benchmark_sharpe": 0.1276, "beta": 0.9442, "cvar95": -0.141229, "family": "credit", "hit_rate": 0.596, "index": 24, "max_drawdown": -0.069506, "n_paths": 10000, "n_periods": 3, "seed": 7, "sharpe": 0.3078, "sharpe_uplift": 0.1801, "slug": "credit-24-first-to-default-basket-premium", "sortino": 0.4808, "title": "First-to-Default Basket Premium Allocation", "x_expected_first_default_loss_weighted": 0.09556, "x_fair_premium_weighted": 0.12894, "x_premium_duration_weighted": 0.781746, "x_quoted_premium_weighted": 0.184552}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.10%    10.23%    0.303
    11       3.36%    10.21%    0.329
    23       3.39%    10.32%    0.328
    41       3.21%    10.22%    0.314
    97       3.35%    10.19%    0.329
mean +/- sd      : 3.28% +/- 0.12%   Sharpe 0.321 +/- 0.012

[sensitivity] correlation sweep (n_paths=4000)
   correlation   ann yield   ann vol   Sharpe
          0.05       3.84%    10.74%    0.357
          0.25       3.10%    10.23%    0.303
          0.45       2.44%     9.57%    0.255
           0.7       1.90%     8.36%    0.227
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
3.18% with a Sharpe ratio of 0.31, against
1.40% and 0.13 for the benchmark — a
risk-adjusted uplift of +0.18 Sharpe points.**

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

First-to-default baskets are priced off the same obligor curves as the
single-name CDS, so the model's edge comes entirely from the basket multiples:
rich baskets are sold, cheap ones avoided. Default times are drawn once per
scenario (static copula), which is exact for a terminal-time basket.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
