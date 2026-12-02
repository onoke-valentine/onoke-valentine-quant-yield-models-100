# Mean-Variance with James-Stein Shrunk Expected Returns

**Model 58 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The optimiser is extremely sensitive to the cross-sectional spread in expected returns, most of which is estimation noise.  James-Stein shrinkage pulls every expected return towards the grand mean, which removes the noise the optimiser would otherwise chase.  Even with the *true* expected returns as input, the shrunk book keeps most of the Sharpe edge over equal weight while holding a far more diversified portfolio.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With $\bar\mu = \tfrac{1}{K}\sum_k\mu_k$ the James-Stein estimator is

$$ \hat\mu^{\text{JS}}_k = (1-c)\,\mu_k + c\,\bar\mu, \qquad c \in [0,1], $$

so that the spread of $\hat\mu^{JS}$ is $(1-c)$ times the spread of $\mu$.  The capped long-only
mean-variance book for $(h\hat\mu^{JS}, h\Sigma)$ then solves

$$ \max_w\; h\,\hat\mu^{JS\top} w - \frac{\gamma}{2} h\, w^{\top}\Sigma w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c_w . $$

Because only the *differences* between expected returns matter for the optimal weights (the
common level scales out), shrinking towards the grand mean is equivalent to raising the
effective risk aversion from $\gamma$ to $\gamma/(1-c)$, which is why the shrunk book is more
diversified.  The benchmark is equal weight, whose implicit expected returns are all equal
($c = 1$).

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
| `shrinkage` | `0.5` | James-Stein shrinkage of the expected returns towards their grand mean (0 = raw, 1 = all equal). |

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
Mean-Variance with James-Stein Shrunk Expected Returns  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.91%    +4.95%    0.790    1.364     -0.71%     -6.64%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.232   yield -2.34 bps   vol -6.25 bps
vs benchmark          : alpha +1.41% p.a.   beta 0.384
model diagnostics     : active_share=1.1, expected_return=0.0391352, portfolio_vol=0.0497041, sharpe_uplift=0.231799, shrunk_mean=0.0655, shrunk_spread=0.0137045
hit rate (positive yr): 95.8%
BENCHMARK_JSON {"alpha": 0.014138, "ann_vol": 0.04948, "ann_yield": 0.039065, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.3836, "cvar95": -0.00707, "family": "portfolio", "hit_rate": 0.9578, "index": 58, "max_drawdown": -0.06639, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7895, "sharpe_uplift": 0.2318, "slug": "portfolio-58-james-stein-shrunk-expected-returns", "sortino": 1.3641, "title": "Mean-Variance with James-Stein Shrunk Expected Returns", "x_active_share": 1.1, "x_expected_return": 0.039135, "x_portfolio_vol": 0.049704, "x_sharpe_uplift": 0.231799, "x_shrunk_mean": 0.0655, "x_shrunk_spread": 0.013704}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.91%     4.95%    0.790
    11       3.83%     4.95%    0.774
    23       3.88%     4.95%    0.783
    41       3.84%     4.96%    0.774
    97       3.92%     4.95%    0.791
mean +/- sd      : 3.87% +/- 0.04%   Sharpe 0.782 +/- 0.008

[sensitivity] shrinkage sweep (n_paths=4000)
     shrinkage   ann yield   ann vol   Sharpe
             0       5.06%     6.87%    0.737
          0.25       4.46%     5.77%    0.772
           0.5       3.91%     4.95%    0.790
          0.75       3.60%     4.63%    0.777
           0.9       3.60%     4.63%    0.777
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
3.91% with a Sharpe ratio of 0.79, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.23 Sharpe points.**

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

James-Stein shrinkage is the simplest member of the shrinkage family and the one with the cleanest interpretation in the optimiser: it is a risk-aversion increase in disguise.  The sweep over the shrinkage intensity shows the trade-off between the Sharpe edge and diversification.  Extensions: the data-driven (positive-part) James-Stein intensity, shrinking towards a factor-model estimate instead of the grand mean, and shrinking Sigma as well.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
