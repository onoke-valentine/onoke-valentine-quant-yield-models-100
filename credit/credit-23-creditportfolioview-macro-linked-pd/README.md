# CreditPortfolioView: Macro-Linked Default Probabilities

**Model 23 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Allocates a bond book across eight rating buckets with Wilson's
CreditPortfolioView model. Each bucket's default probability is a logistic
function of a persistent macro index, so the current macro state and its
autoregressive persistence determine the whole path of conditional default
probabilities. The model tilts towards the buckets whose quoted spread most
exceeds the macro-conditional expected loss, while the benchmark ignores the
macro state entirely.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Macro index.** The standardised macro index follows an AR(1) process

$$
x_t = \varphi\,x_{t-1} + \sqrt{1-\varphi^2}\,\varepsilon_t, \qquad \varepsilon_t \sim N(0,1),
$$

so that conditional on the current state $x_0$, $x_t \sim N(\varphi^t x_0,\; 1 - \varphi^{2t})$
and the index is stationary with unit variance. Negative values are downturns.

**Conditional default probabilities.** For rating bucket $k$ with long-run
default probability $\bar p_k$ and sensitivity $b_k$,

$$
p_k(x) = \Lambda\big(\ln\tfrac{\bar p_k}{1-\bar p_k} - b_k\,x\big), \qquad \Lambda(u) = \frac{1}{1+e^{-u}},
$$

which reproduces $\bar p_k$ at $x = 0$ and shifts the log-odds by $-b_k$ per
unit of the macro index, so a downturn ($x < 0$) raises every probability and
the low ratings most. Conditional on $x_t$ defaults are independent across
buckets, so with loss given default $\delta$ the per-period loss of bucket
$k$ has mean $\delta\,p_k(x_t)$ and the joint moments follow from the
distribution of $x_t$:

$$
\mathbb E[p_k(t)] = \sum_n \omega_n\,p_k(\varphi^t x_0 + \sqrt{1-\varphi^{2t}}\,z_n),
$$
$$
\mathrm{Cov}_{kj}(t) = \delta^2\big(\mathbb E[p_k p_j] - \mathbb E[p_k]\mathbb E[p_j]\big) + \delta^2\,\mathbb E[p_k(1-p_k)]\,\mathbf 1\{k=j\},
$$

evaluated with Gauss–Hermite quadrature and averaged over the horizon.

**Allocation.** The quoted spread $s_k$ compensates the long-run loss with a
risk premium, and the book is allocated by long-only mean-variance on
$\mu_k = \tfrac1T\sum_t (s_k - \delta\,\mathbb E[p_k(t)])h$. The simulation
draws the macro path, the conditional Bernoulli defaults and realises
$s_k - \delta D_k(t)$ each period, so the expected simulated loss equals the
quadrature value.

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
| `rating_pd` | `(0.0005, 0.001, 0.0025, 0.006, 0.012, 0.028, 0.065, 0.12)` | Long-run (unconditional) annual default probability of each rating bucket, from AAA to junk. |
| `rating_sensitivity` | `(0.35, 0.45, 0.6, 0.85, 1.1, 1.5, 2.1, 2.8)` | Slope of the logit default probability with respect to the macro index. |
| `rating_spreads` | `(0.42, 0.7, 1.25, 2.3, 3.6, 6.5, 12.5, 21.0)` | Quoted running spread of each rating bucket, in percent per year. |
| `lgd` | `0.55` | Loss given default. |
| `macro_state` | `-0.6` | Current value of the standardised macro index (negative = downturn). |
| `macro_persistence` | `0.85` | Autoregressive coefficient of the macro index. |
| `mtm_vol` | `0.005` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.3` | Long-only position cap per rating bucket. |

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
CreditPortfolioView: Macro-Linked Default Probabilities  [credit]
scenarios: 10000   periods: 5   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.70%    +2.21%    0.768    1.152     -3.72%     -2.80%
benchmark (equal wt)       +1.18%    +4.43%    0.266    0.407     -8.29%     -7.00%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.502   yield +0.52 bps   vol -2.22 bps
vs benchmark          : alpha +1.37% p.a.   beta 0.299
model diagnostics     : conditional_pd_weighted=0.0188127, expected_net_spread_weighted=0.017463, long_run_pd_weighted=0.00895, realised_pd_weighted=0.0190673
hit rate (positive yr): 82.3%
BENCHMARK_JSON {"alpha": 0.013709, "ann_vol": 0.022123, "ann_yield": 0.017001, "benchmark_ann_vol": 0.044341, "benchmark_ann_yield": 0.011797, "benchmark_cvar95": -0.082923, "benchmark_sharpe": 0.2661, "beta": 0.2988, "cvar95": -0.037191, "family": "credit", "hit_rate": 0.8227, "index": 23, "max_drawdown": -0.027984, "n_paths": 10000, "n_periods": 5, "seed": 7, "sharpe": 0.7685, "sharpe_uplift": 0.5024, "slug": "credit-23-creditportfolioview-macro-linked-pd", "sortino": 1.1523, "title": "CreditPortfolioView: Macro-Linked Default Probabilities", "x_conditional_pd_weighted": 0.018813, "x_expected_net_spread_weighted": 0.017463, "x_long_run_pd_weighted": 0.00895, "x_realised_pd_weighted": 0.019067}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.71%     2.20%    0.777
    11       1.67%     2.24%    0.744
    23       1.65%     2.27%    0.725
    41       1.67%     2.26%    0.737
    97       1.72%     2.18%    0.790
mean +/- sd      : 1.68% +/- 0.03%   Sharpe 0.755 +/- 0.028

[sensitivity] macro_state sweep (n_paths=4000)
   macro_state   ann yield   ann vol   Sharpe
          -1.5       1.02%     1.48%    0.690
          -0.6       1.71%     2.20%    0.777
             0       3.84%     4.45%    0.863
             1       9.47%     4.35%    2.176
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
1.70% with a Sharpe ratio of 0.77, against
1.18% and 0.27 for the benchmark — a
risk-adjusted uplift of +0.50 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`macro_state`) to show how the yield/risk trade-off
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

The macro index is a single composite factor; a multi-factor
CreditPortfolioView would replace the scalar logit by a projection on several
macroeconomic variables. Spreads are quoted on long-run probabilities with a
premium, which is what gives the conditional view its edge.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
