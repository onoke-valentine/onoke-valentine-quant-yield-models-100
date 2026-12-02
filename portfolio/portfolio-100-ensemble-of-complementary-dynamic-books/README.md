# Ensemble of Complementary Dynamic Books

**Model 100 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The capstone of the dynamic series: a convex combination of three books that use different information - the signal mean-variance book (forecast only), the GARCH minimum-variance book (covariance only) and the signal book on the GARCH covariance (both).  Averaging books is the portfolio analogue of averaging forecasts: the components' errors are imperfectly correlated, so the ensemble's Sharpe ratio lands at the best component's level or above the average of the three, with lower volatility than the signal-driven books and a quarter less monthly turnover.  The three book weights are parameters, so the ensemble can be tilted towards the information source the investor trusts; the sweep moves the risk aversion common to all three books.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $w^{(1)}_t$, $w^{(2)}_t$, $w^{(3)}_t$ be the three component books, each on the capped simplex, and $\lambda = (\lambda_1, \lambda_2, \lambda_3)$ with $\lambda_i \ge 0$, $\sum_i \lambda_i = 1$.  The ensemble holds

$$ w_t = \sum_{i=1}^{3} \lambda_i\, w^{(i)}_t , $$

a convex combination that lies on the capped simplex itself.  With period returns $r^{(i)}_t = w^{(i)\top}_t R_t$ the ensemble return is $\sum_i \lambda_i r^{(i)}_t$; its variance is $\sum_{ij} \lambda_i \lambda_j \mathrm{cov}(r^{(i)}, r^{(j)})$, which is below the weighted average variance whenever the components are not perfectly correlated - the diversification argument for forecast combination applied to allocations.  The three components use (forecast), (covariance state) and (both) as information, so their errors come from different sources."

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
| `n_paths` | `2000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `36` | Number of simulated periods (horizon = `T / ppy` years). |
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion. |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |
| `ensemble_weights` | `(0.5, 0.25, 0.25)` | Weights of the three component books in the ensemble: signal mean-variance, GARCH minimum-variance, signal mean-variance on the GARCH covariance. |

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
Ensemble of Complementary Dynamic Books  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.99%    +7.66%    0.913    1.637     -2.97%     -7.99%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.356   yield +0.81 bps   vol -3.45 bps
vs benchmark          : alpha +2.92% p.a.   beta 0.630
model diagnostics     : active_share=0.60829, expected_return=0.0509431, mean_factor_variance=0.998807, sharpe_uplift=0.356201
hit rate (positive yr): 92.5%
BENCHMARK_JSON {"alpha": 0.029183, "ann_vol": 0.076566, "ann_yield": 0.069873, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.6296, "cvar95": -0.02974, "family": "portfolio", "hit_rate": 0.9245, "index": 100, "max_drawdown": -0.079936, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9126, "sharpe_uplift": 0.3562, "slug": "portfolio-100-ensemble-of-complementary-dynamic-books", "sortino": 1.6369, "title": "Ensemble of Complementary Dynamic Books", "x_active_share": 0.60829, "x_expected_return": 0.050943, "x_mean_factor_variance": 0.998807, "x_sharpe_uplift": 0.356201}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       6.99%     7.66%    0.913
    11       7.20%     7.70%    0.936
    23       7.37%     7.66%    0.961
    41       7.03%     7.65%    0.918
    97       6.99%     7.63%    0.916
mean +/- sd      : 7.11% +/- 0.17%   Sharpe 0.929 +/- 0.020

[sensitivity] risk_aversion sweep (n_paths=2000)
 risk_aversion   ann yield   ann vol   Sharpe
             2       8.49%    11.02%    0.770
             4       7.97%     9.54%    0.836
             8       6.99%     7.65%    0.914
            16       5.80%     6.08%    0.954
            32       4.73%     5.12%    0.923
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
6.99% with a Sharpe ratio of 0.91, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.36 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_aversion`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `9` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Ensembling is the standard remedy for the instability of optimised portfolios: Michaud's resampling averages books over estimation noise, and this model averages books over *information sets*.  In this data-generating process the two signal-driven books carry almost all the edge and the GARCH covariance changes the book little at this risk aversion, so they are nearly perfectly correlated and the diversification comes from the minimum-variance book, which lowers the ensemble's volatility by more than a tenth at the cost of expected return and leaves its Sharpe ratio at the best component's level rather than above it; the sweep over the risk aversion moves all three components together.  The weights are a natural place for a prior about which information source is reliable.  Extensions: weights chosen by realised performance (online learning / exponentially weighted), a larger ensemble across the whole collection (filters, regime models, insurance overlays), and a combination at the *return* level with a risk-parity rule across the components.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
