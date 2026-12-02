# Kelly Growth-Optimal Portfolio

**Model 58 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Maximises the expected logarithmic growth rate of wealth —
the Kelly (1956) criterion — directly on a scenario sample: weights maximise
the average of $\ln(1 + \mathbf{w}^{	op}\mathbf{R})$ over simulated monthly
returns, capped long-only.  Unlike mean-variance the objective punishes
large losses exponentially, and the realised risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Growth criterion.**  Reinvesting a fraction $\mathbf{w}$ of wealth every
period compounds at $G(\mathbf{w}) = \mathbb{E}\ln(1 + \mathbf{w}^{\top}\mathbf{R})$;
maximising $G$ maximises the long-run growth rate of wealth.  On a scenario
sample $\{\mathbf{R}_s\}_{s=1}^{S}$ drawn from the one-factor model,

$$
\max_{\mathbf{w}}\;
\frac{1}{S}\sum_{s=1}^{S}\ln\!\big(1 + \mathbf{w}^{\top}\mathbf{R}_s\big)
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

The objective is concave with gradient
$-\frac{1}{S}\sum_s \mathbf{R}_s / (1 + \mathbf{w}^{\top}\mathbf{R}_s)$,
so SLSQP converges reliably; the cap $w_{\max}$ tempers the full-Kelly
aggressiveness and keeps every scenario return above $-100\%$.

**Risk-adjusted yield.**  The estimated Kelly weights are held over the
simulated horizon; the annualised Sharpe ratio of
$r_t = \mathbf{w}^{\top}\mathbf{R}_t$ is compared with the equal-weight
benchmark on identical shocks.  Kelly maximises growth, not Sharpe, so its
volatility is visibly higher than the mean-variance book's.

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
| `max_weight` | `0.3` | Position cap tempering the full-Kelly solution. |
| `estimation_scenarios` | `4000` | Size of the scenario sample the log-growth objective is estimated on. |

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
Kelly Growth-Optimal Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.52%   +15.72%    0.542    0.888     -6.42%    -22.45%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.016   yield +2.26 bps   vol +4.52 bps
vs benchmark          : alpha +0.18% p.a.   beta 1.369
model diagnostics     : active_share=1.05, expected_return=0.0915, log_growth=0.0645517, portfolio_vol=0.157842
hit rate (positive yr): 87.2%
BENCHMARK_JSON {"alpha": 0.001784, "ann_vol": 0.157224, "ann_yield": 0.08516, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 1.3692, "cvar95": -0.064238, "family": "portfolio", "hit_rate": 0.8722, "index": 58, "max_drawdown": -0.224498, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5416, "sharpe_uplift": -0.0163, "slug": "portfolio-58-kelly-growth-optimal", "sortino": 0.8876, "title": "Kelly Growth-Optimal Portfolio", "x_active_share": 1.05, "x_expected_return": 0.0915, "x_log_growth": 0.064552, "x_portfolio_vol": 0.157842}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.58%    15.70%    0.546
    11       8.35%    15.70%    0.532
    23       8.44%    15.70%    0.538
    41       8.10%    17.59%    0.460
    97       8.55%    15.71%    0.544
mean +/- sd      : 8.41% +/- 0.19%   Sharpe 0.524 +/- 0.036

[sensitivity] max_weight sweep (n_paths=4000)
    max_weight   ann yield   ann vol   Sharpe
          0.15       6.85%    12.98%    0.528
           0.2       7.55%    14.42%    0.524
           0.3       8.58%    15.70%    0.546
           0.4       9.14%    16.80%    0.544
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
8.52% with a Sharpe ratio of 0.54, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of -0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`max_weight`) to show how the yield/risk trade-off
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
