# Factor-Volatility-Robust Mean-Variance Allocation

**Model 62 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Mean-variance optimisation in which the volatility of the common market factor is only known to within an interval.  Because every asset's variance is increasing in the factor's volatility, the least-favourable covariance is the one at the top of the interval, so the robust book is the mean-variance book computed with an inflated factor volatility.  The uncertainty acts as a penalty on market beta - the risk the equal-weighted benchmark carries most of.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The covariance is $\Sigma(\sigma_F) = \sigma_F^{2}\, b b^{\top} + D$ with $b_k = \beta_k$ the
factor loadings and $D$ the idiosyncratic variances, and the factor volatility is known only up
to $\sigma_F \in [\underline\sigma_F, \overline\sigma_F]$.  For any book $w$ the variance

$$ w^{\top}\Sigma(\sigma_F) w = \sigma_F^{2}\,(b^{\top}w)^{2} + w^{\top}D w $$

is increasing in $\sigma_F$, so the robust problem

$$ \max_{w \in \mathcal{W}}\; \mu^{\top}w - \frac{\gamma}{2}\,\max_{\sigma_F}\, w^{\top}\Sigma(\sigma_F) w $$

collapses to mean-variance with $\overline\sigma_F = \sigma_F(1+\delta)$.  Writing
$\Sigma(\overline\sigma_F) = \Sigma(\sigma_F) + (2\delta + \delta^{2})\sigma_F^{2} bb^{\top}$,
the extra term is a pure penalty on the book's factor exposure, so the robust book carries
less market beta than the nominal one and is evaluated on the true (nominal) process.  The
sweep over $\delta$ moves the book monotonically towards lower beta and higher Sharpe ratio in
this universe, where the defensive assets have the best Sharpe ratios.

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
| `factor_vol_uncertainty` | `0.5` | Relative half-width of the common factor's volatility interval; the robust book uses factor_vol * (1 + factor_vol_uncertainty). |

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
Factor-Volatility-Robust Mean-Variance Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.76%    +4.78%    0.787    1.359     -0.69%     -6.43%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.230   yield -2.48 bps   vol -6.42 bps
vs benchmark          : alpha +1.39% p.a.   beta 0.365
model diagnostics     : active_share=1.1, effective_n=2.93266, expected_return=0.0377111, factor_beta=0.275555, portfolio_vol=0.0480191, sharpe_uplift=0.229545, true_portfolio_vol=0.0480191, worst_case_vol=0.0666437
hit rate (positive yr): 95.7%
BENCHMARK_JSON {"alpha": 0.013919, "ann_vol": 0.047804, "ann_yield": 0.037634, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.3649, "cvar95": -0.006859, "family": "portfolio", "hit_rate": 0.9571, "index": 62, "max_drawdown": -0.064281, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7873, "sharpe_uplift": 0.2295, "slug": "portfolio-62-factor-volatility-robust-mean-variance", "sortino": 1.3591, "title": "Factor-Volatility-Robust Mean-Variance Allocation", "x_active_share": 1.1, "x_effective_n": 2.932656, "x_expected_return": 0.037711, "x_factor_beta": 0.275555, "x_portfolio_vol": 0.048019, "x_sharpe_uplift": 0.229545, "x_true_portfolio_vol": 0.048019, "x_worst_case_vol": 0.066644}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.77%     4.78%    0.788
    11       3.69%     4.78%    0.772
    23       3.74%     4.78%    0.782
    41       3.70%     4.79%    0.772
    97       3.78%     4.78%    0.789
mean +/- sd      : 3.73% +/- 0.04%   Sharpe 0.781 +/- 0.008

[sensitivity] factor_vol_uncertainty sweep (n_paths=4000)
factor_vol_uncertainty   ann yield   ann vol   Sharpe
             0       5.06%     6.87%    0.737
          0.25       4.24%     5.42%    0.782
           0.5       3.77%     4.78%    0.788
             1       3.60%     4.63%    0.777
             2       3.60%     4.63%    0.777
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
3.76% with a Sharpe ratio of 0.79, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`factor_vol_uncertainty`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `11` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Robustness to factor-volatility uncertainty is a parsimonious way to express doubt about the covariance: one scalar moves the whole book along the aggressive-defensive axis by penalising beta rather than individual variances.  Extensions: uncertainty in the betas as well, a factor-volatility interval estimated from a vol-index proxy, and the min-max over a set of factor models.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
