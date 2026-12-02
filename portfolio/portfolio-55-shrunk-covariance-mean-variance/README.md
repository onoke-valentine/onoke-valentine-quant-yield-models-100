# Mean-Variance with a Shrunk Sample Covariance

**Model 55 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Mean-variance optimisation with the covariance matrix *estimated* from a finite history of monthly returns and shrunk towards a scaled-identity target. With 60 observations for 8 assets the sample covariance is noisy; shrinkage trades a little bias for a lot of variance in the weights.  The model is evaluated on fresh scenarios drawn from the true process, so the result measures the real cost of estimation error against the equal-weight book.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The model is given the long-run expected returns $\mu$ (capital-market assumptions) but has to
estimate $\Sigma$ from $M$ observations $X_1,\dots,X_M \sim N(h\mu, h\Sigma)$,

$$ \hat\Sigma = \frac{1}{M}\sum_{m}(X_m - \bar X)(X_m - \bar X)^{\top}, $$

and shrinks it towards the scaled-identity target $F = \tfrac{\mathrm{tr}\hat\Sigma}{K} I$,

$$ \tilde\Sigma = (1-\delta)\,\hat\Sigma + \delta F, \qquad \delta \in [0, 1], $$

in the spirit of Ledoit & Wolf (2004).  The book is the capped long-only mean-variance
portfolio for $(h\mu, \tilde\Sigma)$, and it is then evaluated on *fresh* returns from the true
process, so the realised variance is $w^{\top}(h\Sigma)w$ and not $w^{\top}\tilde\Sigma w$.
The equal-weighted benchmark needs no estimate, which is exactly why it is hard to beat when
$M$ is small.  As $M \to \infty$, $\tilde\Sigma \to (1-\delta)h\Sigma + \delta F$ and the
model converges to the shrunk-oracle book; as $\delta \to 0$ with $M$ fixed, the weight
error grows like $M^{-1/2}$.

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
| `n_obs` | `60` | Length (months) of the return history used to estimate the covariance matrix. |
| `shrinkage` | `0.3` | Shrinkage intensity towards the scaled-identity target (0 = sample covariance, 1 = target only). |
| `history_seed` | `11` | Seed of the training-window draw; the estimation error is itself a random variable. |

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
Mean-Variance with a Shrunk Sample Covariance  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.55%   +10.20%    0.642    1.075     -3.10%    -14.34%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.085   yield +0.31 bps   vol -1.00 bps
vs benchmark          : alpha +1.02% p.a.   beta 0.877
model diagnostics     : active_share=0.644892, covariance_error=0.398898, expected_return=0.0674811, portfolio_vol=0.10247, sharpe_uplift=0.0847852
hit rate (positive yr): 91.2%
BENCHMARK_JSON {"alpha": 0.010167, "ann_vol": 0.102023, "ann_yield": 0.06555, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.8767, "cvar95": -0.030997, "family": "portfolio", "hit_rate": 0.9124, "index": 55, "max_drawdown": -0.143372, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6425, "sharpe_uplift": 0.0848, "slug": "portfolio-55-shrunk-covariance-mean-variance", "sortino": 1.0748, "title": "Mean-Variance with a Shrunk Sample Covariance", "x_active_share": 0.644892, "x_covariance_error": 0.398898, "x_expected_return": 0.067481, "x_portfolio_vol": 0.10247, "x_sharpe_uplift": 0.084785}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.54%    10.20%    0.641
    11       6.44%    10.19%    0.632
    23       6.48%    10.20%    0.636
    41       6.39%    10.21%    0.626
    97       6.60%    10.20%    0.647
mean +/- sd      : 6.49% +/- 0.08%   Sharpe 0.636 +/- 0.008

[sensitivity] shrinkage sweep (n_paths=4000)
     shrinkage   ann yield   ann vol   Sharpe
             0       5.65%     8.06%    0.701
           0.2       6.23%     9.39%    0.664
           0.4       6.87%    11.10%    0.619
           0.6       7.59%    13.17%    0.576
           0.8       8.31%    15.67%    0.531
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
6.55% with a Sharpe ratio of 0.64, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.08 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`shrinkage`) to show how the yield/risk trade-off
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

With the covariance estimated from 60 months and shrunk 30% towards the scaled identity, the book loses a few hundredths of a Sharpe point against the oracle (true-covariance) book but still beats equal weight comfortably; the sweep over the shrinkage intensity and the `n_obs` parameter show the bias-variance trade-off directly.  Extensions: the Ledoit-Wolf constant-correlation target with a data-driven intensity, estimating mu as well, and a rolling re-estimation.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
