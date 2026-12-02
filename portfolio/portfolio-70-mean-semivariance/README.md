# Mean-Semivariance Portfolio

**Model 70 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Markowitz's own preferred refinement: replace variance with
semivariance, the second moment of returns *below* the benchmark's expected
return.  Upside surprises carry no penalty, so the rule shapes the loss tail
deliberately — the mean-variance ancestor of Sortino and downside-risk
investing.  Solved with SLSQP on a scenario sample and benchmarked against
the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Semivariance.**  With a per-period target $\tau$ (the benchmark's mean
scenario return), the semivariance of a portfolio is

$$
\mathrm{SV}(\mathbf{w}) \;=\;
\mathbb{E}\big[\big(\tau - \mathbf{w}^{\top}\mathbf{R}\big)^{+}\!\big)^2\big]
\;=\; \mathbb{E}\big[\min(\mathbf{w}^{\top}\mathbf{R} - \tau,\, 0)^2\big],
$$

which charges only outcomes worse than the target.

**Programme.**  On a scenario sample,

$$
\min_{\mathbf{w}}\;
\frac{1}{S}\sum_{s=1}^{S}\min(\mathbf{w}^{\top}\mathbf{R}_s - \tau,\, 0)^2
\quad\text{s.t.}\quad
\bar{\mathbf{R}}^{\top}\mathbf{w} \ge \tau,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  The objective is convex and continuously differentiable
with gradient $\frac{2}{S}\sum_s \min(\mathbf{w}^{\top}\mathbf{R}_s - \tau, 0)\,\mathbf{R}_s$,
and the return floor keeps the tail-shaping from collapsing the book into
cash.

**Risk-adjusted yield.**  The semivariance-minimal weights are held over the
horizon and the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.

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
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `estimation_scenarios` | `2000` | Size of the scenario sample the semivariance is estimated on. |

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
Mean-Semivariance Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.70%    +8.64%    0.660    1.107     -2.52%    -12.16%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.102   yield -0.55 bps   vol -2.56 bps
vs benchmark          : alpha +1.15% p.a.   beta 0.715
model diagnostics     : active_share=1, expected_return=0.0583478, portfolio_vol=0.0867861
hit rate (positive yr): 92.0%
BENCHMARK_JSON {"alpha": 0.01147, "ann_vol": 0.086411, "ann_yield": 0.056999, "benchmark_ann_vol": 0.111989, "benchmark_ann_yield": 0.062499, "benchmark_cvar95": -0.042857, "benchmark_sharpe": 0.5581, "beta": 0.7155, "cvar95": -0.025224, "family": "portfolio", "hit_rate": 0.9201, "index": 70, "max_drawdown": -0.121592, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6596, "sharpe_uplift": 0.1015, "slug": "portfolio-70-mean-semivariance", "sortino": 1.1065, "title": "Mean-Semivariance Portfolio", "x_active_share": 1.0, "x_expected_return": 0.058348, "x_portfolio_vol": 0.086786}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.75%     8.64%    0.665
    11       6.12%     9.23%    0.663
    23       5.87%     9.38%    0.625
    41       6.09%    10.10%    0.603
    97       6.31%     9.88%    0.639
mean +/- sd      : 6.03% +/- 0.22%   Sharpe 0.639 +/- 0.026

[sensitivity] estimation_scenarios sweep (n_paths=4000)
estimation_scenarios   ann yield   ann vol   Sharpe
          1000       5.02%     7.47%    0.672
          2000       5.75%     8.64%    0.665
          4000       6.16%     9.15%    0.672
          8000       6.02%     9.01%    0.668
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
5.70% with a Sharpe ratio of 0.66, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`estimation_scenarios`) to show how the yield/risk trade-off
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
