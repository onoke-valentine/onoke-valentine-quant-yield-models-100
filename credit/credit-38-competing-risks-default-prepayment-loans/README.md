# Competing-Risks Default and Prepayment Loan Book

**Model 38 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Values a leveraged-loan book with a competing-risks hazard model:
every loan is exposed to two exponential clocks, default and prepayment, and
whichever rings first ends the loan. Default costs the loss given default,
prepayment costs the lost excess spread and refinancing fees, and the
cause-specific probabilities follow from the ratio of the two hazards. The
market quotes loan spreads on default risk alone; the model's fair spread
adds the prepayment cost times the prepayment hazard, so loans with high
refinancing speed are overpriced. The mean-variance book underweights them
and is benchmarked against equal weights on identical copula default and
prepayment draws.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Competing risks.** Loan $k$ has default hazard $\lambda^D_k$ and prepayment
hazard $\lambda^P_k$; the event time $\tau_k = \min(\tau^D_k, \tau^P_k)$ is
exponential with intensity $\Lambda_k = \lambda^D_k + \lambda^P_k$ and

$$
\mathbb P(\tau_k > t) = e^{-\Lambda_k t}, \qquad
\mathbb P(\tau^D_k \le t,\ \tau^D_k < \tau^P_k) = \frac{\lambda^D_k}{\Lambda_k}\big(1 - e^{-\Lambda_k t}\big) =: F_D(t),
$$

and likewise $F_P(t) = \frac{\lambda^P_k}{\Lambda_k}(1 - e^{-\Lambda_k t})$ for the
prepayment cause. Over a period $h$ the loan either defaults (probability
$F_D(h)$), prepays ($F_P(h)$) or continues.

**Pricing.** The market quotes $s_k = \delta\lambda^D_k(1+\pi)$ — a multiple $\pi$ of the
default-only expected loss, as loan spreads are conventionally quoted.
The model's fair spread is $\delta\lambda^D_k + \chi\lambda^P_k$, where $\chi$ is the
one-off prepayment cost (lost excess spread during the reinvestment gap plus fees),
so the carry per period is $(s_k - \delta F_D(h) - \chi F_P(h))$.

**Allocation.** Long-only mean-variance; defaults are linked by a one-factor
Gaussian copula (asset correlation $\rho$) while prepayments are independent of
each other and of defaults. The rolling-book convention re-opens a loan of the
same type after either event, so the prepayment cost is a one-off charge.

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
| `default_hazard` | `(0.03, 0.027, 0.021, 0.018, 0.015, 0.012, 0.009, 0.007, 0.006, 0.005)` | Cause-specific default hazard of every loan, per year. |
| `prepay_hazard` | `(0.05, 0.08, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)` | Cause-specific prepayment (refinancing) hazard of every loan, per year. |
| `prepay_cost` | `0.05` | One-off cost of a prepayment (lost excess spread during the reinvestment gap plus fees), fraction of notional. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | Asset correlation of the Gaussian copula linking the defaults. |
| `risk_premium` | `2.0` | Multiple of the default-only expected loss at which the market quotes the spreads. |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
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
Competing-Risks Default and Prepayment Loan Book  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.89%    +3.11%    0.606    0.714     -3.92%     -5.95%
benchmark (equal wt)       +0.15%    +2.00%    0.073    0.087     -2.25%     -4.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.533   yield +1.74 bps   vol +1.11 bps
vs benchmark          : alpha +1.72% p.a.   beta 1.385
model diagnostics     : EL_annual=0.0116727, PD_weighted=0.0259394, fair_minus_quoted_weighted=-0.0192747, prepayment_rate_weighted=0.0830503, spread_carry=0.0351721
hit rate (positive yr): 79.8%
BENCHMARK_JSON {"alpha": 0.017202, "ann_vol": 0.031136, "ann_yield": 0.018872, "benchmark_ann_vol": 0.020026, "benchmark_ann_yield": 0.00146, "benchmark_cvar95": -0.022488, "benchmark_sharpe": 0.0729, "beta": 1.3852, "cvar95": -0.039247, "family": "credit", "hit_rate": 0.7977, "index": 38, "max_drawdown": -0.059492, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6061, "sharpe_uplift": 0.5332, "slug": "credit-38-competing-risks-default-prepayment-loans", "sortino": 0.7135, "title": "Competing-Risks Default and Prepayment Loan Book", "x_EL_annual": 0.011673, "x_PD_weighted": 0.025939, "x_fair_minus_quoted_weighted": -0.019275, "x_prepayment_rate_weighted": 0.08305, "x_spread_carry": 0.035172}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.89%     3.12%    0.604
    11       1.86%     3.18%    0.586
    23       1.87%     3.16%    0.594
    41       1.92%     3.09%    0.621
    97       1.87%     3.16%    0.593
mean +/- sd      : 1.88% +/- 0.02%   Sharpe 0.600 +/- 0.014

[sensitivity] prepay_cost sweep (n_paths=4000)
   prepay_cost   ann yield   ann vol   Sharpe
          0.02       2.13%     2.95%    0.721
          0.05       1.89%     3.12%    0.604
          0.08       1.63%     3.34%    0.489
          0.12       1.29%     3.67%    0.351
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
1.89% with a Sharpe ratio of 0.61, against
0.15% and 0.07 for the benchmark — a
risk-adjusted uplift of +0.53 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`prepay_cost`) to show how the yield/risk trade-off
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

Prepayment hazards are constant, so refinancing waves driven by
rate moves are not modelled; linking the prepayment hazard to a simulated
rate path (a refinancing incentive) is the natural extension. The prepayment
cost is a one-off charge under the rolling-book convention.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
