# GARCH Volatility-Scaling Portfolio

**Model 89 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Forecasts each asset's next-month variance with a GARCH(1,1)
recursion fitted to the synthetic history and weights the book by inverse
forecast volatility.  Volatility clustering — quiet months breeding quiet
months, turbulence persisting — is exactly what GARCH captures, and the
resulting inverse-volatility book leans into calm assets and away from
recently turbulent ones.  Benchmarked against the equal-weighted naive book
on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Recursion.**  With the sample variance $\tilde\sigma_k^2$ of the history as
the unconditional anchor and parameters $(\alpha, \beta)$ with
$\alpha + \beta < 1$, the GARCH(1,1) variance recursion per asset is

$$
\sigma^2_{t,k} \;=\;
(1 - \alpha - \beta)\,\tilde\sigma_k^2
   + \alpha\,R_{t-1,k}^2
   + \beta\,\sigma^2_{t-1,k},
$$

run over the synthetic history; the one-step forecast
$\sigma^2_{H+1,k}$ is the model's estimate of next month's variance.
Persistence $\alpha + \beta$ near one makes the forecast long-memory; the
unconditional term keeps it stationary.

**Allocation.**  The forecast annual volatilities
$\hat\sigma_k = \sqrt{\text{ppy}\,\sigma^2_{H+1,k}}$ feed the
inverse-volatility rule

$$
w_k \;=\; \frac{1/\hat\sigma_k}{\sum_j 1/\hat\sigma_j}.
$$

**Risk-adjusted yield.**  The scaled weights are held over the simulated
horizon and the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.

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
| `lookback` | `60` | Length of the synthetic history the recursion runs on, in months. |
| `garch_alpha` | `0.1` | ARCH coefficient: reaction to last month's squared return. |
| `garch_beta` | `0.85` | GARCH coefficient: persistence of last month's variance. |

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
GARCH Volatility-Scaling Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.00%    +7.64%    0.655    1.096     -2.22%    -10.85%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.31%    -16.41%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.096   yield -1.25 bps   vol -3.56 bps
vs benchmark          : alpha +0.71% p.a.   beta 0.671
model diagnostics     : active_share=0.508778, avg_forecast_vol=0.128157, expected_return=0.0509898, portfolio_vol=0.0767366
hit rate (positive yr): 91.9%
BENCHMARK_JSON {"alpha": 0.007088, "ann_vol": 0.07641, "ann_yield": 0.050025, "benchmark_ann_vol": 0.112004, "benchmark_ann_yield": 0.062521, "benchmark_cvar95": -0.043088, "benchmark_sharpe": 0.5582, "beta": 0.6709, "cvar95": -0.022206, "family": "portfolio", "hit_rate": 0.9187, "index": 89, "max_drawdown": -0.108496, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6547, "sharpe_uplift": 0.0965, "slug": "portfolio-89-garch-volatility-scaling", "sortino": 1.0959, "title": "GARCH Volatility-Scaling Portfolio", "x_active_share": 0.508778, "x_avg_forecast_vol": 0.128157, "x_expected_return": 0.05099, "x_portfolio_vol": 0.076737}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.01%     7.64%    0.656
    11       4.69%     7.28%    0.644
    23       5.08%     7.89%    0.644
    41       4.86%     7.53%    0.646
    97       5.00%     7.52%    0.665
mean +/- sd      : 4.93% +/- 0.16%   Sharpe 0.651 +/- 0.009

[sensitivity] garch_beta sweep (n_paths=4000)
    garch_beta   ann yield   ann vol   Sharpe
           0.8       5.03%     7.71%    0.653
          0.85       5.01%     7.64%    0.656
           0.9       4.95%     7.50%    0.661
          0.95       4.85%     7.26%    0.669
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
5.00% with a Sharpe ratio of 0.65, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`garch_beta`) to show how the yield/risk trade-off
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
