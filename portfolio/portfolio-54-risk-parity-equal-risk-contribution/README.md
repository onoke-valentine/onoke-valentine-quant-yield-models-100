# Risk Parity: Equal Risk Contribution

**Model 54 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Allocates so that every asset class contributes the same share
of portfolio variance — the equal-risk-contribution (risk parity) rule of
Maillard-Roncalli-Teiletche.  Weights solve a log-barrier programme whose
first-order condition equates the risk contributions w_k times the marginal
variance (Sigma w)_k, giving a book whose risk is spread evenly across the
universe.  Its risk-adjusted yield is benchmarked against the equal-weighted
naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Risk contributions.**  The variance of a portfolio $\mathbf{w}$ under
covariance $\Sigma$ decomposes as
$\sigma_p^2 = \sum_k \mathrm{RC}_k$ with risk contributions
$\mathrm{RC}_k = w_k\,(\Sigma\mathbf{w})_k$.  Risk parity requires
$\mathrm{RC}_k = \sigma_p^2 / K$ for every asset.

**Allocation rule.**  The equal-risk-contribution weights are the normalised
solution of the convex log-barrier programme

$$
\min_{\mathbf{w} > 0}\; \frac{1}{2}\,\mathbf{w}^{\top}\Sigma\mathbf{w}
   - \frac{1}{K}\sum_{k=1}^{K}\ln w_k,
$$

because its first-order condition
$\Sigma\mathbf{w} = \frac{1}{K}\,\mathbf{1}/\mathbf{w}$ implies
$w_k(\Sigma\mathbf{w})_k = 1/K$ for all $k$: the risk contributions are equal
by construction.  The solution is rescaled to $\sum_k w_k = 1$ (risk
contributions are scale-invariant) and held for the whole horizon.

**Risk-adjusted yield.**  Realised period returns
$r_t = \mathbf{w}^{\top}\mathbf{R}_t$ are annualised into the reported Sharpe
ratio and compared with the equal-weight benchmark simulated on the same
shocks; risk parity typically beats equal weight because it under-weights the
high-beta equity blocks.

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
Risk Parity: Equal Risk Contribution  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.23%   +11.16%    0.559    0.916     -4.30%    -16.35%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.001   yield -0.01 bps   vol -0.04 bps
vs benchmark          : alpha +0.01% p.a.   beta 0.996
model diagnostics     : active_share=0.00597338, expected_return=0.0653299, portfolio_vol=0.112018, rc_dispersion=0.069121
hit rate (positive yr): 88.2%
BENCHMARK_JSON {"alpha": 8.9e-05, "ann_vol": 0.111566, "ann_yield": 0.062331, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.9961, "cvar95": -0.042973, "family": "portfolio", "hit_rate": 0.8822, "index": 54, "max_drawdown": -0.163517, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5587, "sharpe_uplift": 0.001, "slug": "portfolio-54-risk-parity-equal-risk-contribution", "sortino": 0.916, "title": "Risk Parity: Equal Risk Contribution", "x_active_share": 0.005973, "x_expected_return": 0.06533, "x_portfolio_vol": 0.112018, "x_rc_dispersion": 0.069121}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.24%    11.14%    0.560
    11       6.10%    11.15%    0.547
    23       6.15%    11.14%    0.552
    41       6.07%    11.16%    0.543
    97       6.31%    11.15%    0.566
mean +/- sd      : 6.17% +/- 0.10%   Sharpe 0.554 +/- 0.009

[sensitivity] factor_vol sweep (n_paths=4000)
    factor_vol   ann yield   ann vol   Sharpe
           0.1       6.44%     8.53%    0.755
          0.15       6.24%    11.14%    0.560
           0.2       5.94%    14.11%    0.421
          0.25       5.49%    17.42%    0.315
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
6.23% with a Sharpe ratio of 0.56, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.00 Sharpe points.**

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
