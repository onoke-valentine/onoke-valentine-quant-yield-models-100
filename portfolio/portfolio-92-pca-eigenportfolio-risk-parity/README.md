# PCA Eigenportfolio Risk Parity

**Model 92 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Rotates the allocation problem into the principal-component
basis of the scenario covariance: each eigenvector scaled to unit variance is
an 'eigenportfolio', and capital is split across the leading eigenportfolios
by inverse volatility before rotating back to assets.  Diversifying across
statistical factors rather than across correlated asset labels is the
Avellaneda-Lee prescription, and the realised risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Eigenportfolios.**  Diagonalise the scenario covariance
$\hat{S} = V\Lambda V^{\top}$ with eigenvalues
$\lambda_1 \ge \dots \ge \lambda_K$.  The $k$-th eigenportfolio is the
unit-variance combination

$$
\mathbf{u}_k \;=\; \frac{\mathbf{v}_k}{\sqrt{\lambda_k}},
$$

a portfolio whose return is the $k$-th principal component scaled to unit
variance — the $k$-th independent statistical factor of the universe.

**Risk parity across factors.**  Capital is allocated across the leading $m$
eigenportfolios in inverse proportion to their volatility (which is 1 by
construction, so inverse-volatility and equal weighting coincide at the
factor level once rescaled by $\lambda_k$):

$$
b_k \;=\; \frac{1/\sqrt{\lambda_k}}{\sum_{j \le m} 1/\sqrt{\lambda_j}},
\qquad
\mathbf{w} \;=\; V_m\,\mathrm{diag}(b)\,\mathbf{1}
   \;=\; \sum_{k=1}^{m} b_k\,\mathbf{v}_k,
$$

then clipped to long-only and renormalised.  The book therefore spreads risk
across *independent* factors instead of across asset classes whose labels
overstate their diversification.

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
| `estimation_scenarios` | `4000` | Size of the scenario sample the PCA is run on. |
| `n_components` | `4` | Number of leading eigenportfolios held. |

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
PCA Eigenportfolio Risk Parity  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.01%   +17.70%    0.339    0.531    -10.15%    -27.89%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.219   yield -0.25 bps   vol +6.49 bps
vs benchmark          : alpha -2.53% p.a.   beta 1.464
model diagnostics     : active_share=1.27241, effective_n=2.46413, expected_return=0.0708866, portfolio_vol=0.177536
hit rate (positive yr): 75.9%
BENCHMARK_JSON {"alpha": -0.025283, "ann_vol": 0.176959, "ann_yield": 0.060056, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 1.4641, "cvar95": -0.1015, "family": "portfolio", "hit_rate": 0.7587, "index": 92, "max_drawdown": -0.278898, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3394, "sharpe_uplift": -0.2186, "slug": "portfolio-92-pca-eigenportfolio-risk-parity", "sortino": 0.5313, "title": "PCA Eigenportfolio Risk Parity", "x_active_share": 1.272412, "x_effective_n": 2.464127, "x_expected_return": 0.070887, "x_portfolio_vol": 0.177536}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.08%    17.66%    0.344
    11       5.85%    18.78%    0.311
    23       6.70%    21.31%    0.315
    41       5.71%    18.55%    0.308
    97       6.87%    21.62%    0.318
mean +/- sd      : 6.24% +/- 0.52%   Sharpe 0.319 +/- 0.014

[sensitivity] n_components sweep (n_paths=4000)
  n_components   ann yield   ann vol   Sharpe
             2       5.00%    25.88%    0.193
             4       6.08%    17.66%    0.344
             6       6.50%    12.06%    0.539
             8       6.64%    12.40%    0.535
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
6.01% with a Sharpe ratio of 0.34, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of -0.22 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`n_components`) to show how the yield/risk trade-off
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
