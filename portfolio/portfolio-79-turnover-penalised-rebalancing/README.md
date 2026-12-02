# Turnover-Penalised Mean-Variance Rebalancing

**Model 79 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Adds a quadratic penalty on the change of the book to the per-period mean-variance objective.  The penalty is the simplest model of transaction costs, liquidity and tax: it pulls each month's book towards the previous one, so the strategy trades less and keeps more of its signal edge after costs.  The sweep over the penalty traces the trade-off between forecast responsiveness and turnover, and the model reports annual turnover directly.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With $w_{t-1}$ the previous book, each period solves

$$ w_t = \arg\max_{w \in \mathcal{W}}\; h\,\hat\mu_t^{\top}w - \frac{\gamma}{2}\,h\, w^{\top}\Sigma w
- \frac{\lambda}{2}\,\|w - w_{t-1}\|_2^{2} , $$

whose gradient $-(h\hat\mu_t - \gamma h \Sigma w) - \lambda(w - w_{t-1})$ has Lipschitz constant
$\gamma h\lambda_{\max}(\Sigma) + \lambda$, so the same FISTA step as the unpenalised problem "
"converges with $w_{t-1}$ entering only through the gradient.  With $\lambda \to 0$ the model is "
"the signal-filtered mean-variance strategy; with $\lambda \to \infty$ the book never moves from "
"its initial equal weight.  In between, the penalty is the Lagrange multiplier on an implicit "
"turnover constraint $\|w_t - w_{t-1}\|_2 \le \tau$.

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
| `turnover_penalty` | `2.0` | Lambda of the quadratic turnover penalty (lambda/2) ||w - w_prev||^2 in the per-period objective. |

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
Turnover-Penalised Mean-Variance Rebalancing  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.13%    +8.45%    0.844    1.488     -3.41%     -8.89%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.280   yield +0.82 bps   vol -2.72 bps
vs benchmark          : alpha +2.48% p.a.   beta 0.713
model diagnostics     : active_share=0.532984, annual_turnover=1.05481, avg_turnover=0.0879007, expected_return=0.0542624, sharpe_uplift=0.279513
hit rate (positive yr): 91.7%
BENCHMARK_JSON {"alpha": 0.024793, "ann_vol": 0.084452, "ann_yield": 0.071265, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.7126, "cvar95": -0.034112, "family": "portfolio", "hit_rate": 0.917, "index": 79, "max_drawdown": -0.088913, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.8439, "sharpe_uplift": 0.2795, "slug": "portfolio-79-turnover-penalised-rebalancing", "sortino": 1.4877, "title": "Turnover-Penalised Mean-Variance Rebalancing", "x_active_share": 0.532984, "x_annual_turnover": 1.054809, "x_avg_turnover": 0.087901, "x_expected_return": 0.054262, "x_sharpe_uplift": 0.279513}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       7.13%     8.45%    0.844
    11       7.04%     8.39%    0.840
    23       7.09%     8.43%    0.842
    41       7.02%     8.46%    0.829
    97       7.21%     8.43%    0.855
mean +/- sd      : 7.10% +/- 0.08%   Sharpe 0.842 +/- 0.009

[sensitivity] turnover_penalty sweep (n_paths=2000)
turnover_penalty   ann yield   ann vol   Sharpe
             0       8.09%     8.98%    0.901
           0.5       7.77%     8.55%    0.909
             2       6.99%     8.46%    0.826
             8       6.39%     9.19%    0.696
            32       6.21%    10.40%    0.597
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
7.13% with a Sharpe ratio of 0.84, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.28 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`turnover_penalty`) to show how the yield/risk trade-off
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

A quadratic penalty is a smooth proxy for proportional costs; for realistic cost schedules a linear (L1) penalty or an explicit no-trade band (model 80) is more faithful.  The penalty also models liquidity risk and the discretion a manager has over timing trades.  Extensions: an asymmetric penalty (selling costlier than buying), a penalty in covariance units (tracking the previous book's risk), and a penalty that depends on realised volatility.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
