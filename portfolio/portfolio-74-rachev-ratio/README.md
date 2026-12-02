# Rachev-Ratio Portfolio

**Model 74 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Maximises the Rachev (reward-to-risk) ratio: the expected gain in
the best 5% of scenarios divided by the expected loss in the worst 5%.  Both
numerator and denominator are tail quantities, so the rule explicitly trades
right-tail upside against left-tail disaster and is a natural objective for
absolute-return mandates.  Benchmarked against the equal-weighted naive book
on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Ratio.**  With scenario portfolio returns $r_s = \mathbf{w}^{\top}\mathbf{R}_s$
and tail level $\alpha$,

$$
\mathrm{Rachev}_{\alpha}(\mathbf{w}) \;=\;
\frac{\mathbb{E}\big[r_s \mid r_s \ge q_{1-\alpha}(r)\big]}
     {\mathbb{E}\big[-r_s \mid r_s \le q_{\alpha}(r)\big]},
$$

the average of the best $(1-\alpha)$ fraction of outcomes over the magnitude
of the average of the worst $\alpha$ fraction — a tail counterpart of the
Sharpe ratio in which dispersion is replaced by genuine tail expectations.

**Programme.**  On a scenario sample,

$$
\max_{\mathbf{w}}\; \mathrm{Rachev}_{\alpha}(\mathbf{w})
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved by minimising the negative ratio with SLSQP.  The objective is
scale-free in the scenario sample and directly rewards assets with fat right
tails and thin left tails — commodities and equity upside — while penalising
deep-loss exposures.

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
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `4.0` | Unused by the rule (kept for harness compatibility). |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `estimation_scenarios` | `2500` | Size of the scenario sample the ratio is estimated on. |
| `rachev_alpha` | `0.05` | Tail mass of both the gain and the loss tail. |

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
Rachev-Ratio Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.03%    +5.17%    0.779    1.342     -0.87%     -6.93%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.221   yield -2.22 bps   vol -6.03 bps
vs benchmark          : alpha +1.45% p.a.   beta 0.397
model diagnostics     : active_share=1.25, expected_return=0.0404, portfolio_vol=0.0519615
hit rate (positive yr): 95.3%
BENCHMARK_JSON {"alpha": 0.014516, "ann_vol": 0.051714, "ann_yield": 0.040269, "benchmark_ann_vol": 0.112012, "benchmark_ann_yield": 0.062509, "benchmark_cvar95": -0.042911, "benchmark_sharpe": 0.5581, "beta": 0.3966, "cvar95": -0.008705, "family": "portfolio", "hit_rate": 0.9529, "index": 74, "max_drawdown": -0.069294, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7787, "sharpe_uplift": 0.2206, "slug": "portfolio-74-rachev-ratio", "sortino": 1.3416, "title": "Rachev-Ratio Portfolio", "x_active_share": 1.25, "x_expected_return": 0.0404, "x_portfolio_vol": 0.051962}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.05%     5.18%    0.782
    11       4.19%     5.61%    0.746
    23       3.79%     4.95%    0.767
    41       4.27%     6.05%    0.706
    97       4.01%     5.48%    0.731
mean +/- sd      : 4.06% +/- 0.18%   Sharpe 0.746 +/- 0.030

[sensitivity] rachev_alpha sweep (n_paths=4000)
  rachev_alpha   ann yield   ann vol   Sharpe
         0.025       4.14%     5.36%    0.773
          0.05       4.05%     5.18%    0.782
           0.1       4.27%     5.59%    0.763
           0.2       3.95%     5.04%    0.783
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
4.03% with a Sharpe ratio of 0.78, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.22 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`rachev_alpha`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `6` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
