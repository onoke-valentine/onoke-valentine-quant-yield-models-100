# Minimum-Correlation Algorithm (Varadi)

**Model 57 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

An iterative heuristic that builds a low-correlation book
without inverting the raw covariance: at each pass the correlation matrix is
reweighted by the current holdings, inverted, clipped to long-only and
renormalised, so assets that co-move with what is already owned are
penalised.  The fixed point is a diversified, estimation-light allocation
benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Algorithm.**  Start from the correlation matrix
$C = D^{-1/2}\Sigma D^{-1/2}$ with $D = \mathrm{diag}(\Sigma)$ and iterate,
for $i = 1, \dots, I$:

$$
\tilde{C}^{(i)} = C \circ \big(\mathbf{w}^{(i-1)}\mathbf{w}^{(i-1)\top}\big)
                 + \varepsilon I,
\qquad
\mathbf{v}^{(i)} = \max\!\big(\tilde{C}^{(i)-1}\mathbf{1},\, 0\big),
\qquad
\mathbf{w}^{(i)} = \mathbf{v}^{(i)} / \mathbf{1}^{\top}\mathbf{v}^{(i)},
$$

starting from $\mathbf{w}^{(0)} = \mathbf{1}/K$.  The elementwise product
$\circ$ scales every pairwise correlation by the product of the two current
weights, so co-movement between *held* assets dominates the inverse and the
next iterate flees it.

**Why it works.**  Inverting the raw correlation matrix (the classic
minimum-correlation heuristic) is dominated by estimation noise in small
cross-sections; the weight-scaled matrix concentrates the inversion on the
correlations that matter for the current book, and the clip-renormalise step
keeps every iterate long-only.

**Risk-adjusted yield.**  The final iterate is held over the horizon and its
annualised Sharpe ratio is compared with the equal-weight benchmark on
identical simulated shocks.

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
| `mca_iterations` | `5` | Number of weight-scaled inversion passes. |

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
Minimum-Correlation Algorithm (Varadi)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.16%   +11.38%    0.542    0.885     -4.53%    -16.81%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.016   yield -0.08 bps   vol +0.18 bps
vs benchmark          : alpha -0.15% p.a.   beta 1.013
model diagnostics     : active_share=0.25, avg_held_correlation=0.566013, expected_return=0.0648572, portfolio_vol=0.114204
hit rate (positive yr): 87.4%
BENCHMARK_JSON {"alpha": -0.001457, "ann_vol": 0.113758, "ann_yield": 0.061633, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 1.0126, "cvar95": -0.045291, "family": "portfolio", "hit_rate": 0.8744, "index": 57, "max_drawdown": -0.16807, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5418, "sharpe_uplift": -0.0159, "slug": "portfolio-57-minimum-correlation-algorithm", "sortino": 0.8849, "title": "Minimum-Correlation Algorithm (Varadi)", "x_active_share": 0.25, "x_avg_held_correlation": 0.566013, "x_expected_return": 0.064857, "x_portfolio_vol": 0.114204}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.17%    11.36%    0.543
    11       6.04%    11.37%    0.531
    23       6.07%    11.36%    0.534
    41       5.99%    11.38%    0.527
    97       6.25%    11.37%    0.550
mean +/- sd      : 6.10% +/- 0.10%   Sharpe 0.537 +/- 0.009

[sensitivity] mca_iterations sweep (n_paths=4000)
mca_iterations   ann yield   ann vol   Sharpe
             1       5.38%    10.32%    0.521
             3       6.17%    11.36%    0.543
             5       6.17%    11.36%    0.543
            10       6.63%    11.94%    0.556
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
6.16% with a Sharpe ratio of 0.54, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of -0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`mca_iterations`) to show how the yield/risk trade-off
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
