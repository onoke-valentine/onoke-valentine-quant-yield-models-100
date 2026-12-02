# Capped Long-Only Mean-Variance Allocation

**Model 51 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The textbook Markowitz optimiser with the constraints a real book carries: long-only, fully invested and a hard cap on any single asset class.  Solved exactly with an accelerated projected-gradient method so the weights are feasible to machine precision, and compared against the equal-weighted book on identical asset shocks.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $\mu \in \mathbb{R}^K$ be the annual expected returns of the $K = 8$ asset classes and
$\Sigma = b b^{\top} + D$ their one-factor covariance, with $b_k = \beta_k \sigma_F$ the
factor loadings and $D$ the diagonal of idiosyncratic variances.  With $h = 1/\text{ppy}$
the per-period moments are $h\mu$ and $h\Sigma$ and the optimisation is

$$ w^* = \arg\max_{w} \; w^{\top}\mu - \frac{\gamma}{2}\, w^{\top}\Sigma w
\quad\text{s.t.}\quad \sum_k w_k = 1, \qquad 0 \le w_k \le c, $$

with $\gamma$ the risk aversion and $c$ the position cap.  Because the constraint set is the
intersection of the simplex with the box $[0, c]^K$, the projection

$$ \Pi_C(v) = \arg\min_{w \in C} \|w - v\|_2^2 = \min\big(\max(v + \tau, 0), c\big), $$

where $\tau$ is the unique root of $\sum_k \min(\max(v_k + \tau, 0), c) = 1$, is available in
closed form up to a monotone scalar search.  The optimiser is FISTA: with step $1/L$,
$L = \gamma \lambda_{\max}(\Sigma)$,

$$ w^{(i+1)} = \Pi_C\!\left(y^{(i)} - \tfrac{1}{L}\big(\gamma\Sigma y^{(i)} - \mu\big)\right), \qquad
y^{(i+1)} = w^{(i+1)} + \tfrac{t_i - 1}{t_{i+1}}\big(w^{(i+1)} - w^{(i)}\big), $$

which converges at rate $O(1/i^2)$ and delivers a feasible, KKT-optimal book.  The
benchmark is the equal-weighted $w^{\text{EW}}_k = 1/K$ book on the *same* scenarios; its
Sharpe ratio is what the optimiser has to beat.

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
| `risk_aversion` | `8.0` | Mean-variance risk aversion gamma: higher values pull the book towards the minimum-variance allocation. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |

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
Capped Long-Only Mean-Variance Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.07%    +6.87%    0.738    1.261     -1.39%     -9.34%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.180   yield -1.18 bps   vol -4.33 bps
vs benchmark          : alpha +1.39% p.a.   beta 0.571
model diagnostics     : active_share=0.916677, expected_return=0.051142, portfolio_vol=0.0689841, sharpe_uplift=0.18042
hit rate (positive yr): 94.2%
BENCHMARK_JSON {"alpha": 0.013861, "ann_vol": 0.068668, "ann_yield": 0.050686, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.5713, "cvar95": -0.013912, "family": "portfolio", "hit_rate": 0.9422, "index": 51, "max_drawdown": -0.093441, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7381, "sharpe_uplift": 0.1804, "slug": "portfolio-51-capped-long-only-mean-variance", "sortino": 1.2612, "title": "Capped Long-Only Mean-Variance Allocation", "x_active_share": 0.916677, "x_expected_return": 0.051142, "x_portfolio_vol": 0.068984, "x_sharpe_uplift": 0.18042}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.06%     6.87%    0.737
    11       4.97%     6.87%    0.724
    23       5.02%     6.87%    0.731
    41       4.96%     6.88%    0.722
    97       5.08%     6.87%    0.740
mean +/- sd      : 5.02% +/- 0.05%   Sharpe 0.731 +/- 0.008

[sensitivity] risk_aversion sweep (n_paths=4000)
 risk_aversion   ann yield   ann vol   Sharpe
             2       9.04%    16.81%    0.538
             4       7.29%    11.80%    0.617
             8       5.06%     6.87%    0.737
            12       4.25%     5.44%    0.782
            20       3.74%     4.75%    0.787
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
5.07% with a Sharpe ratio of 0.74, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.18 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_aversion`) to show how the yield/risk trade-off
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

The universe is deliberately small and its parameters illustrative, so the result is a clean demonstration of the optimiser rather than a calibrated investment view.  The gap to the equal-weighted benchmark is the value of *using* the covariance and the caps: the equal-weighted book holds 12.5% in every asset regardless of its volatility or Sharpe ratio.  Natural extensions: transaction costs, a turnover penalty, a sector-neutral version, and estimation error (see the shrinkage models in this collection).

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
