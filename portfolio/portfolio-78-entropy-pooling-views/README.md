# Entropy-Pooling Scenario Reweighting

**Model 78 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Implements Attilio Meucci's entropy pooling: instead of
perturbing a covariance matrix, a view on one asset's expected return is
imposed by reweighting the scenario probabilities with the
minimum-relative-entropy tilt that satisfies it.  The tilted scenario set
then feeds the mean-variance programme, so higher moments and tail shape are
conditioned consistently.  Benchmarked against the equal-weighted naive book
on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Problem.**  Given scenario probabilities $p_s = 1/S$ and a view
$\mathbb{E}[R_j] = v$ on asset $j$, find the reweighting $\mathbf{q}$ that
satisfies the view with the smallest relative entropy

$$
\min_{\mathbf{q}}\; \sum_{s} q_s \ln \frac{q_s}{p_s}
\quad\text{s.t.}\quad
\sum_s q_s = 1,\;\; q_s \ge 0,\;\;
\sum_s q_s R_{sj} = v.
$$

**Solution.**  The Lagrangian dual gives the exponential tilting

$$
q_s(\theta) \;=\;
\frac{e^{\theta R_{sj}}}{\sum_{s'} e^{\theta R_{s'j}}},
\qquad
\theta^{\ast} \;=\; \text{root of }
g(\theta) = \sum_s q_s(\theta) R_{sj} - v,
$$

found by bracketing + bisection (brentq); $g$ is monotone increasing in
$\theta$, so the root is unique.

**Allocation.**  The tilted moments
$\boldsymbol{\mu}^{\mathrm{tilt}} = \mathbf{q}^{\top}R$ and
$\Sigma^{\mathrm{tilt}} = \sum_s q_s(\mathbf{R}_s - \boldsymbol{\mu}^{\mathrm{tilt}})
(\mathbf{R}_s - \boldsymbol{\mu}^{\mathrm{tilt}})^{\top}$
replace the model moments in the long-only mean-variance programme.  Because
the tilt acts on whole scenarios, correlations and tails move coherently
with the view — the property analytic view-blending (Black-Litterman) lacks.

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
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `estimation_scenarios` | `4000` | Size of the scenario set that is reweighted. |
| `view_asset` | `1` | Index of the asset class the view is expressed on (1 = EM equity). |
| `view_return` | `0.02` | View: the asset beats its model expected return by this annual amount. |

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
Entropy-Pooling Scenario Reweighting  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.67%   +10.74%    0.621    1.033     -3.56%    -15.22%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.063   yield +0.41 bps   vol -0.46 bps
vs benchmark          : alpha +0.80% p.a.   beta 0.932
model diagnostics     : active_share=0.934733, expected_return=0.0690113, portfolio_vol=0.107863
hit rate (positive yr): 90.7%
BENCHMARK_JSON {"alpha": 0.007987, "ann_vol": 0.107402, "ann_yield": 0.06666, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 0.9318, "cvar95": -0.035618, "family": "portfolio", "hit_rate": 0.9068, "index": 78, "max_drawdown": -0.152206, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6207, "sharpe_uplift": 0.0627, "slug": "portfolio-78-entropy-pooling-views", "sortino": 1.0327, "title": "Entropy-Pooling Scenario Reweighting", "x_active_share": 0.934733, "x_expected_return": 0.069011, "x_portfolio_vol": 0.107863}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.70%    10.73%    0.624
    11       8.20%    14.47%    0.566
    23       7.71%    12.98%    0.594
    41       6.51%    10.97%    0.593
    97       7.96%    13.40%    0.594
mean +/- sd      : 7.41% +/- 0.76%   Sharpe 0.594 +/- 0.020

[sensitivity] view_return sweep (n_paths=4000)
   view_return   ann yield   ann vol   Sharpe
             0       6.39%     9.66%    0.662
          0.01       6.55%    10.16%    0.645
          0.02       6.70%    10.73%    0.624
          0.04       6.96%    12.04%    0.579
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
6.67% with a Sharpe ratio of 0.62, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.06 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`view_return`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `7` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
