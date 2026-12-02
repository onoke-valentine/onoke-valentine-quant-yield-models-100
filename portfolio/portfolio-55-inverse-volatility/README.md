# Inverse-Volatility Weighting

**Model 55 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

The simplest risk-based rule: each asset class receives a
weight proportional to the inverse of its volatility.  The book equalises the
*stand-alone* risk budget across assets (ignoring correlations), is fully
analytic — no optimiser, no estimation error beyond the volatilities — and
its risk-adjusted yield is benchmarked against the equal-weighted naive book
on the same simulated scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Allocation rule.**  With annual volatilities
$\sigma_k = \sqrt{\Sigma_{kk}}$ of the asset classes,

$$
w_k \;=\; \frac{1/\sigma_k}{\sum_{j=1}^{K} 1/\sigma_j},
$$

so every position carries the same stand-alone volatility contribution
$w_k\sigma_k = \text{const}$.  Correlations are deliberately ignored; the
rule is the analytic, estimation-robust limit of risk parity and of
minimum-variance weighting when the correlation structure is unknown.

**Risk-adjusted yield.**  The weights are held for the whole horizon,
$r_t = \mathbf{w}^{\top}\mathbf{R}_t$, and the annualised Sharpe ratio is
compared with the equal-weight benchmark on identical shocks.  Tilting away
from the high-volatility equity blocks towards bonds and cash typically
lowers yield but lowers volatility by more, raising the Sharpe ratio.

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
Inverse-Volatility Weighting  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.05%    +7.72%    0.655    1.097     -2.26%    -10.95%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.097   yield -1.19 bps   vol -3.48 bps
vs benchmark          : alpha +0.72% p.a.   beta 0.678
model diagnostics     : active_share=0.517505, expected_return=0.0515284, portfolio_vol=0.0774973, standalone_vol=0.1014
hit rate (positive yr): 92.0%
BENCHMARK_JSON {"alpha": 0.007184, "ann_vol": 0.077165, "ann_yield": 0.050541, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.6782, "cvar95": -0.022556, "family": "portfolio", "hit_rate": 0.9199, "index": 55, "max_drawdown": -0.109507, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.655, "sharpe_uplift": 0.0972, "slug": "portfolio-55-inverse-volatility", "sortino": 1.0965, "title": "Inverse-Volatility Weighting", "x_active_share": 0.517505, "x_expected_return": 0.051528, "x_portfolio_vol": 0.077497, "x_standalone_vol": 0.1014}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.05%     7.71%    0.655
    11       4.95%     7.71%    0.642
    23       5.00%     7.71%    0.648
    41       4.94%     7.73%    0.639
    97       5.09%     7.72%    0.660
mean +/- sd      : 5.01% +/- 0.07%   Sharpe 0.649 +/- 0.009

[sensitivity] factor_vol sweep (n_paths=4000)
    factor_vol   ann yield   ann vol   Sharpe
           0.1       5.15%     5.79%    0.889
          0.15       5.05%     7.71%    0.655
           0.2       4.91%     9.87%    0.497
          0.25       4.69%    12.27%    0.383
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
5.05% with a Sharpe ratio of 0.66, against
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
