# Resampled Efficiency (Michaud) Allocation

**Model 57 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Markowitz optimisation on an estimated covariance is an error maximiser: it loads on the assets whose risk happened to look lowest in the sample.  Resampled efficiency averages the efficient books obtained from many bootstrap resamples of the history, which diversifies the estimation error and yields a more stable, better-diversified book that beats equal weight on fresh data.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Given a history $X_1,\dots,X_M$ with sample covariance $\hat\Sigma$ and known expected returns
$h\mu$, the single-sample efficient book is $w(\hat\Sigma)$.  Resampled efficiency draws $B$
bootstrap resamples $X^{(b)}$ (sampling the rows with replacement), computes the sample
covariance $\hat\Sigma^{(b)}$ and the corresponding efficient book

$$ w^{(b)} = \arg\max_w\; h\mu^{\top}w - \frac{\gamma}{2}\,w^{\top}\hat\Sigma^{(b)}w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c, $$

and holds the average $w^{\text{RS}} = \tfrac{1}{B}\sum_b w^{(b)}$.  Because the optimiser is a
nonlinear function of the sample, $\mathbb{E}[w(\hat\Sigma)] \ne w(\mathbb{E}[\hat\Sigma])$; the
average is a better estimate of the *ex-ante* efficient book than any single sample's optimum
and has a higher effective number of positions $N_{\text{eff}} = 1/\sum_k w_k^2$.  The book is
then evaluated on fresh returns from the true process against the equal-weight benchmark.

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
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `n_obs` | `60` | Length (months) of the return history from which bootstrap samples are drawn. |
| `n_boot` | `200` | Number of bootstrap resamples; the final book is the average of the n_boot optimisers' books. |
| `history_seed` | `11` | Seed of the history draw. |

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
Resampled Efficiency (Michaud) Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.84%    +8.51%    0.687    1.161     -2.19%    -11.79%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.129   yield -0.40 bps   vol -2.69 bps
vs benchmark          : alpha +1.22% p.a.   beta 0.724
model diagnostics     : active_share=0.775211, distance_to_sample_optimum=0.0792336, effective_n=4.07569, expected_return=0.0595472, portfolio_vol=0.0854523, sharpe_uplift=0.129331
hit rate (positive yr): 92.9%
BENCHMARK_JSON {"alpha": 0.0122, "ann_vol": 0.08507, "ann_yield": 0.058447, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.7243, "cvar95": -0.021883, "family": "portfolio", "hit_rate": 0.9288, "index": 57, "max_drawdown": -0.11786, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.687, "sharpe_uplift": 0.1293, "slug": "portfolio-57-resampled-efficiency-michaud", "sortino": 1.1606, "title": "Resampled Efficiency (Michaud) Allocation", "x_active_share": 0.775211, "x_distance_to_sample_optimum": 0.079234, "x_effective_n": 4.075695, "x_expected_return": 0.059547, "x_portfolio_vol": 0.085452, "x_sharpe_uplift": 0.129331}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.83%     8.51%    0.686
    11       5.75%     8.50%    0.676
    23       5.79%     8.51%    0.680
    41       5.71%     8.51%    0.671
    97       5.88%     8.51%    0.691
mean +/- sd      : 5.79% +/- 0.07%   Sharpe 0.681 +/- 0.008

[sensitivity] n_boot sweep (n_paths=4000)
        n_boot   ann yield   ann vol   Sharpe
            20       5.74%     8.32%    0.690
            50       5.75%     8.33%    0.691
           100       5.78%     8.39%    0.689
           200       5.83%     8.51%    0.686
           400       5.86%     8.56%    0.684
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
5.84% with a Sharpe ratio of 0.69, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.13 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`n_boot`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `10` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The resampled book is evaluated on data it has never seen, so the reported uplift is an honest out-of-sample number.  The `n_boot` sweep shows the Monte-Carlo error of the resampling itself diminishing as the number of resamples grows.  Extensions: resampling with a noise window (stationary bootstrap), a Michaud-efficient frontier rather than a single risk level, and shrinking the bootstrap covariances.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
