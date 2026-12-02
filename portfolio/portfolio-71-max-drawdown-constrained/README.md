# Max-Drawdown-Constrained Portfolio

**Model 71 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Adds the constraint practitioners actually care about to the
mean-variance programme: the expected maximum drawdown of the book, measured
across a sample of simulated paths, may not exceed a fixed limit
(Chekhlov-Uryasev-Zabarankin).  The programme is solved with SLSQP, the
drawdown constraint entering as a nonlinear inequality, and the resulting
risk-adjusted yield is benchmarked against the equal-weighted naive book on
the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Drawdown.**  On a path of period returns $r_1, \dots, r_T$ with compounded
value $P_t = \prod_{s \le t}(1 + r_s)$, the maximum drawdown is

$$
\mathrm{MaxDD} \;=\; \min_{1 \le t \le T}\;
\frac{P_t}{\max_{s \le t} P_s} - 1 \;\le\; 0.
$$

For weights $\mathbf{w}$ on simulated asset paths
$\{P^{(j)}_{t,k}\}$ the expected maximum drawdown is the path average
$\widehat{\mathrm{MaxDD}}(\mathbf{w}) =
\frac{1}{J}\sum_j \mathrm{MaxDD}^{(j)}(\mathbf{w})$.

**Programme.**  With per-period moments $(\boldsymbol{\mu}_h, \Sigma_h)$ and
drawdown limit $D$,

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}\boldsymbol{\mu}_h
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad
\widehat{\mathrm{MaxDD}}(\mathbf{w}) \;\ge\; -D,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP, the drawdown inequality entering as a nonlinear constraint
evaluated on the path sample.  Tightening $D$ forces the book away from the
high-beta equity blocks exactly as a risk officer's limit would.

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
| `estimation_paths` | `800` | Number of simulated paths the drawdown constraint is measured on. |
| `max_drawdown_limit` | `0.1` | Largest tolerated expected maximum drawdown (fraction of capital). |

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
Max-Drawdown-Constrained Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.14%    +7.11%    0.722    1.228     -1.74%     -9.81%
benchmark (equal wt)       +6.18%   +11.19%    0.552    0.904     -4.63%    -16.53%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.170   yield -1.04 bps   vol -4.07 bps
vs benchmark          : alpha +1.35% p.a.   beta 0.594
model diagnostics     : active_share=0.901616, expected_maxdd=-0.0963344, expected_return=0.0525165, portfolio_vol=0.0714997
hit rate (positive yr): 94.0%
BENCHMARK_JSON {"alpha": 0.013518, "ann_vol": 0.071127, "ann_yield": 0.05136, "benchmark_ann_vol": 0.111852, "benchmark_ann_yield": 0.061789, "benchmark_cvar95": -0.046332, "benchmark_sharpe": 0.5524, "beta": 0.5944, "cvar95": -0.017361, "family": "portfolio", "hit_rate": 0.9396, "index": 71, "max_drawdown": -0.098123, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7221, "sharpe_uplift": 0.1697, "slug": "portfolio-71-max-drawdown-constrained", "sortino": 1.2275, "title": "Max-Drawdown-Constrained Portfolio", "x_active_share": 0.901616, "x_expected_maxdd": -0.096334, "x_expected_return": 0.052517, "x_portfolio_vol": 0.0715}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.07%     7.11%    0.713
    11       5.32%     7.26%    0.733
    23       5.07%     7.06%    0.718
    41       5.22%     7.31%    0.714
    97       5.27%     7.25%    0.727
mean +/- sd      : 5.19% +/- 0.12%   Sharpe 0.721 +/- 0.009

[sensitivity] max_drawdown_limit sweep (n_paths=4000)
max_drawdown_limit   ann yield   ann vol   Sharpe
          0.06       6.11%    11.17%    0.547
          0.08       4.38%     5.82%    0.753
           0.1       5.07%     7.11%    0.713
          0.15       6.55%    10.37%    0.632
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
5.14% with a Sharpe ratio of 0.72, against
6.18% and 0.55 for the benchmark — a
risk-adjusted uplift of +0.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`max_drawdown_limit`) to show how the yield/risk trade-off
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
