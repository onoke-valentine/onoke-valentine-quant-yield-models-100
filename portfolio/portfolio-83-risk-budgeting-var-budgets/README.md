# Risk-Budgeting Portfolio (Variance Budgets)

**Model 83 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Generalises risk parity to *heterogeneous* risk budgets: each
asset class is assigned an explicit share of portfolio variance — here
inverse-volatility budgets — and weights solve the log-barrier programme
whose first-order condition delivers exactly those risk contributions.  The
rule lets a mandate express risk appetite directly in variance terms and its
risk-adjusted yield is benchmarked against the equal-weighted naive book on
the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Budgets.**  A budget vector $\mathbf{b} > 0$ with
$\mathbf{1}^{\top}\mathbf{b} = 1$ assigns asset $k$ the share $b_k$ of
portfolio variance, i.e. requires the risk contributions
$\mathrm{RC}_k = w_k(\Sigma\mathbf{w})_k$ to satisfy
$\mathrm{RC}_k = b_k\,\sigma_p^2$.

**Programme.**  The budgeted weights are the normalised solution of

$$
\min_{\mathbf{w} > 0}\;
\frac{1}{2}\,\mathbf{w}^{\top}\Sigma\mathbf{w}
   - \sum_{k=1}^{K} b_k \ln w_k,
$$

whose first-order condition
$\Sigma\mathbf{w} = \mathbf{b}/\mathbf{w}$ implies
$w_k(\Sigma\mathbf{w})_k = b_k$ for every $k$ — the requested risk budgets,
up to the common scale fixed by $\sum_k w_k = 1$.  Equal budgets recover
equal risk contribution; the default inverse-volatility budgets tilt the
risk budget towards the low-volatility asset classes, exactly between equal
weighting and full risk parity.

**Risk-adjusted yield.**  The budgeted weights are held over the horizon and
the realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.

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
| `max_weight` | `0.4` | Unused by the rule (kept for harness compatibility). |
| `budgets` | `(0.0528, 0.0487, 0.0745, 0.0845, 0.1056, 0.1408, 0.2113, 0.2818)` | Share of portfolio variance assigned to each asset class. |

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
Risk-Budgeting Portfolio (Variance Budgets)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.04%    +7.69%    0.656    1.098     -2.24%    -10.91%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.098   yield -1.20 bps   vol -3.51 bps
vs benchmark          : alpha +0.72% p.a.   beta 0.676
model diagnostics     : active_share=0.521283, budget_error=0.580019, expected_return=0.0514237, portfolio_vol=0.0772562
hit rate (positive yr): 92.0%
BENCHMARK_JSON {"alpha": 0.007231, "ann_vol": 0.076924, "ann_yield": 0.050446, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.6759, "cvar95": -0.022426, "family": "portfolio", "hit_rate": 0.92, "index": 83, "max_drawdown": -0.109131, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6558, "sharpe_uplift": 0.0981, "slug": "portfolio-83-risk-budgeting-var-budgets", "sortino": 1.0981, "title": "Risk-Budgeting Portfolio (Variance Budgets)", "x_active_share": 0.521283, "x_budget_error": 0.580019, "x_expected_return": 0.051424, "x_portfolio_vol": 0.077256}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.04%     7.69%    0.656
    11       4.94%     7.69%    0.642
    23       4.99%     7.69%    0.649
    41       4.93%     7.70%    0.640
    97       5.09%     7.69%    0.661
mean +/- sd      : 5.00% +/- 0.07%   Sharpe 0.650 +/- 0.009

[sensitivity] factor_vol sweep (n_paths=4000)
    factor_vol   ann yield   ann vol   Sharpe
           0.1       5.14%     5.78%    0.889
          0.15       5.04%     7.69%    0.656
           0.2       4.90%     9.82%    0.499
          0.25       4.68%    12.17%    0.384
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
5.04% with a Sharpe ratio of 0.66, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`factor_vol`) to show how the yield/risk trade-off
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
