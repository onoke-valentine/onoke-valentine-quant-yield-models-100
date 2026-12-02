# Dynamic Risk-Aversion Allocation

**Model 97 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Lets the risk aversion itself move with the market: the
trailing volatility of the equal-weight book scales the mean-variance penalty
exponentially, so the book de-risks automatically when turbulence rises and
re-riskens when it fades — a volatility-responsive version of the
mean-variance rule executed path-wise on the simulated scenarios.
Benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Adaptive risk aversion.**  With the trailing volatility
$\hat\sigma_t$ of the equal-weight book (window $n$) and a normalising level
$\bar\sigma$ (the first-year realised volatility of the same book), the
period risk aversion is

$$
\gamma_t \;=\; \gamma_0
\left(\frac{\hat\sigma_t}{\bar\sigma}\right)^{\!\kappa},
$$

quantised to the dyadic grid
$\gamma_0 \cdot \{1/4, 1/2, 1, 2, 4\}$ so that only five mean-variance
solves are needed per run.  The sensitivity exponent $\kappa$ controls how
violently the book de-risks: $\kappa = 0$ recovers the static
mean-variance allocation.

**Allocation.**  Each period the book holds the mean-variance weights of the
prevailing quantised risk aversion,

$$
\mathbf{w}_t \;=\;
\arg\max_{\mathbf{w}}\;
\mathbf{w}^{\top}\boldsymbol{\mu}_h
 - \frac{\gamma_t}{2}\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\; 0 \le w_k \le w_{\max},
\qquad
r_t \;=\; \mathbf{w}_t^{\top}\mathbf{R}_t,
$$

so the realised strategy is a volatility-timed sequence of static
mean-variance books rather than one fixed book.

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
| `risk_aversion` | `4.0` | Base risk aversion gamma_0 at the normalising volatility level. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `vol_window` | `6` | Length of the trailing volatility window, in periods. |
| `gamma_sensitivity` | `2.0` | Exponent kappa of the volatility scaling of risk aversion. |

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
Dynamic Risk-Aversion Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.63%   +13.52%    0.564    0.936     -5.35%    -19.22%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.007   yield +1.38 bps   vol +2.32 bps
vs benchmark          : alpha +0.93% p.a.   beta 1.091
model diagnostics     : base_gamma=4
hit rate (positive yr): 88.2%
BENCHMARK_JSON {"alpha": 0.009305, "ann_vol": 0.135205, "ann_yield": 0.076303, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 1.091, "cvar95": -0.053479, "family": "portfolio", "hit_rate": 0.8821, "index": 97, "max_drawdown": -0.192223, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5644, "sharpe_uplift": 0.0066, "slug": "portfolio-97-dynamic-risk-aversion", "sortino": 0.9357, "title": "Dynamic Risk-Aversion Allocation", "x_base_gamma": 4.0}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.58%    13.55%    0.559
    11       7.53%    13.54%    0.556
    23       7.57%    13.54%    0.559
    41       7.43%    13.47%    0.552
    97       7.69%    13.53%    0.568
mean +/- sd      : 7.56% +/- 0.09%   Sharpe 0.559 +/- 0.006

[sensitivity] gamma_sensitivity sweep (n_paths=4000)
gamma_sensitivity   ann yield   ann vol   Sharpe
             0       7.29%    11.80%    0.618
             1       7.67%    13.21%    0.580
             2       7.58%    13.55%    0.559
             3       7.44%    13.57%    0.548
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
7.63% with a Sharpe ratio of 0.56, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.01 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`gamma_sensitivity`) to show how the yield/risk trade-off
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
