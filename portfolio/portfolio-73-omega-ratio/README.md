# Omega-Ratio Portfolio

**Model 73 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Maximises the Omega ratio — the probability-weighted gains
above a threshold divided by the probability-weighted losses below it
(Keating-Shadwick).  With the threshold set at the benchmark's expected
return, Omega rewards exactly the part of the distribution that beats the
naive book and punishes exactly the part that lags, using the whole
distribution rather than a variance proxy.  Benchmarked against the
equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Ratio.**  For threshold $L$ (per-period) and portfolio return
$r = \mathbf{w}^{\top}\mathbf{R}$,

$$
\Omega_L(\mathbf{w}) \;=\;
\frac{\mathbb{E}\big[(r - L)^{+}\big]}
     {\mathbb{E}\big[(L - r)^{+}\big]},
$$

the ratio of the expected excess over the threshold to the expected shortfall
below it.  $\Omega_L > 1$ means the book beats the threshold on average;
because both tails enter with their true probabilities, Omega is sensitive to
skewness and tail shape, not just variance.

**Programme.**  On a scenario sample with $L$ equal to the benchmark's mean
per-period return,

$$
\max_{\mathbf{w}}\;
\frac{\frac{1}{S}\sum_s (\mathbf{w}^{\top}\mathbf{R}_s - L)^{+}}
     {\frac{1}{S}\sum_s (L - \mathbf{w}^{\top}\mathbf{R}_s)^{+}}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved by minimising the negative ratio with SLSQP (the positive-part
functions make the objective locally smooth almost everywhere).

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
| `estimation_scenarios` | `2500` | Size of the scenario sample the Omega ratio is estimated on. |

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
Omega-Ratio Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.48%   +14.76%    0.575    0.949     -5.68%    -20.87%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.017   yield +2.23 bps   vol +3.56 bps
vs benchmark          : alpha +0.81% p.a.   beta 1.250
model diagnostics     : active_share=1.25, expected_return=0.0898077, portfolio_vol=0.148231
hit rate (positive yr): 88.6%
BENCHMARK_JSON {"alpha": 0.008113, "ann_vol": 0.147577, "ann_yield": 0.084831, "benchmark_ann_vol": 0.112012, "benchmark_ann_yield": 0.062509, "benchmark_cvar95": -0.042911, "benchmark_sharpe": 0.5581, "beta": 1.2504, "cvar95": -0.056751, "family": "portfolio", "hit_rate": 0.8857, "index": 73, "max_drawdown": -0.20865, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5748, "sharpe_uplift": 0.0168, "slug": "portfolio-73-omega-ratio", "sortino": 0.9489, "title": "Omega-Ratio Portfolio", "x_active_share": 1.25, "x_expected_return": 0.089808, "x_portfolio_vol": 0.148231}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.47%    14.75%    0.574
    11       8.93%    16.80%    0.531
    23       8.88%    18.17%    0.489
    41       8.68%    18.20%    0.477
    97       9.03%    17.63%    0.512
mean +/- sd      : 8.80% +/- 0.22%   Sharpe 0.517 +/- 0.038

[sensitivity] estimation_scenarios sweep (n_paths=4000)
estimation_scenarios   ann yield   ann vol   Sharpe
          1000       8.56%    15.71%    0.545
          2500       8.47%    14.75%    0.574
          5000       9.16%    16.80%    0.545
         1e+04       9.13%    16.80%    0.543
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
8.48% with a Sharpe ratio of 0.57, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`estimation_scenarios`) to show how the yield/risk trade-off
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
