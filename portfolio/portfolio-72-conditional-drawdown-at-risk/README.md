# Conditional Drawdown-at-Risk Portfolio

**Model 72 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Minimises the conditional drawdown-at-risk (CDaR) — the mean of
the worst 5% of simulated path drawdowns — subject to matching the benchmark's
expected return.  CDaR is the drawdown analogue of CVaR: a coherent, tail
sensitive risk measure that penalises the depth of the worst paths rather than
average dispersion.  Benchmarked against the equal-weighted naive book on the
same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Measure.**  With per-path maximum drawdowns
$\mathrm{dd}_j(\mathbf{w})$, $j = 1, \dots, J$ (each $\le 0$), ordered
$\mathrm{dd}_{(1)} \le \dots \le \mathrm{dd}_{(J)}$, the conditional
drawdown-at-risk at level $\beta$ is the tail mean

$$
\mathrm{CDaR}_{\beta}(\mathbf{w}) \;=\;
\frac{1}{(1-\beta)J}\sum_{j=1}^{(1-\beta)J} \mathrm{dd}_{(j)}(\mathbf{w}),
$$

i.e. the average of the most severe $(1-\beta)$ fraction of drawdown
realisations.

**Programme.**  Subject to matching the benchmark's expected per-period
return $\tau = \bar{\mathbf{w}}^{\top}\boldsymbol{\mu}_h$,

$$
\min_{\mathbf{w}}\; \mathrm{CDaR}_{\beta}(\mathbf{w})
\quad\text{s.t.}\quad
\boldsymbol{\mu}_h^{\top}\mathbf{w} \ge \tau,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP on a simulated path sample.  Where variance is blind to the
*sequence* of returns, CDaR responds directly to the worst peak-to-trough
experiences, tilting the book towards assets with shallow drawdown profiles.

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
| `estimation_paths` | `800` | Number of simulated paths the drawdown tail is measured on. |
| `cdar_beta` | `0.95` | Tail level of the conditional drawdown-at-risk objective. |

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
Conditional Drawdown-at-Risk Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.21%   +19.52%    0.420    0.671    -10.34%    -29.09%
benchmark (equal wt)       +6.18%   +11.19%    0.552    0.904     -4.63%    -16.53%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.132   yield +2.03 bps   vol +8.34 bps
vs benchmark          : alpha -1.43% p.a.   beta 1.670
model diagnostics     : active_share=1.25, cdar_estimate=-0.543922, expected_return=0.095, portfolio_vol=0.196224
hit rate (positive yr): 80.4%
BENCHMARK_JSON {"alpha": -0.014337, "ann_vol": 0.195219, "ann_yield": 0.082069, "benchmark_ann_vol": 0.111852, "benchmark_ann_yield": 0.061789, "benchmark_cvar95": -0.046332, "benchmark_sharpe": 0.5524, "beta": 1.6699, "cvar95": -0.103427, "family": "portfolio", "hit_rate": 0.8037, "index": 72, "max_drawdown": -0.290897, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4204, "sharpe_uplift": -0.132, "slug": "portfolio-72-conditional-drawdown-at-risk", "sortino": 0.6715, "title": "Conditional Drawdown-at-Risk Portfolio", "x_active_share": 1.25, "x_cdar_estimate": -0.543922, "x_expected_return": 0.095, "x_portfolio_vol": 0.196224}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.05%    19.49%    0.413
    11       8.42%    19.60%    0.430
    23       7.43%    19.20%    0.387
    41       7.47%    19.22%    0.389
    97       8.30%    19.49%    0.426
mean +/- sd      : 7.93% +/- 0.46%   Sharpe 0.409 +/- 0.020

[sensitivity] cdar_beta sweep (n_paths=4000)
     cdar_beta   ann yield   ann vol   Sharpe
           0.9       7.31%    19.10%    0.383
          0.95       8.05%    19.49%    0.413
         0.975       8.05%    19.49%    0.413
          0.99       8.05%    19.49%    0.413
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
8.21% with a Sharpe ratio of 0.42, against
6.18% and 0.55 for the benchmark — a
risk-adjusted uplift of -0.13 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cdar_beta`) to show how the yield/risk trade-off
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
