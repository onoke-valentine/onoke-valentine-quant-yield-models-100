# Tracking-Error-Minimising Outperformance

**Model 67 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

The index-enhancer's programme: minimise the variance of the
gap to the equal-weight benchmark — tracking error — subject to delivering at
least a target excess expected return.  The solution is the closest
risk-managed departure from the naive book that still earns the required
edge, and its risk-adjusted yield is benchmarked against that same book on
the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Programme.**  With benchmark $\bar{\mathbf{w}} = \mathbf{1}/K$, per-period
moments $(\boldsymbol{\mu}_h, \Sigma_h)$ and required annual excess return
$e$, the tracking-error programme is

$$
\min_{\mathbf{w}}\; (\mathbf{w} - \bar{\mathbf{w}})^{\top}\Sigma_h
                     (\mathbf{w} - \bar{\mathbf{w}})
\quad\text{s.t.}\quad
(\mathbf{w} - \bar{\mathbf{w}})^{\top}\boldsymbol{\mu}_h \;\ge\; h\,e,
\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max}.
$$

The objective is the squared tracking error
$\mathrm{TE}^2 = \mathbb{E}[(r_t - r_t^{\mathrm{bench}})^2]$ of the active
return, so the solution is the *smallest* active risk that still delivers the
promised edge — the classical trade-off sold by enhanced-index mandates.

**Risk-adjusted yield.**  The weights are held over the horizon; the model's
annualised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks, and the active share of the book is reported as a
diagnostic.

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
| `excess_target` | `0.01` | Required annual expected excess return over the equal-weight benchmark. |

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
Tracking-Error-Minimising Outperformance  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.16%   +12.75%    0.561    0.922     -4.96%    -18.45%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.003   yield +0.91 bps   vol +1.55 bps
vs benchmark          : alpha +0.13% p.a.   beta 1.132
model diagnostics     : active_share=0.455236, expected_return=0.0755, portfolio_vol=0.128077, tracking_error=0.00582063
hit rate (positive yr): 88.3%
BENCHMARK_JSON {"alpha": 0.001347, "ann_vol": 0.127541, "ann_yield": 0.071553, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 1.1323, "cvar95": -0.049598, "family": "portfolio", "hit_rate": 0.8827, "index": 67, "max_drawdown": -0.184487, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.561, "sharpe_uplift": 0.0033, "slug": "portfolio-67-tracking-error-minimising-outperformance", "sortino": 0.9215, "title": "Tracking-Error-Minimising Outperformance", "x_active_share": 0.455236, "x_expected_return": 0.0755, "x_portfolio_vol": 0.128077, "x_tracking_error": 0.005821}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.15%    12.74%    0.562
    11       7.01%    12.75%    0.550
    23       7.07%    12.74%    0.555
    41       6.96%    12.76%    0.545
    97       7.24%    12.75%    0.568
mean +/- sd      : 7.08% +/- 0.11%   Sharpe 0.556 +/- 0.009

[sensitivity] excess_target sweep (n_paths=4000)
 excess_target   ann yield   ann vol   Sharpe
             0       6.25%    11.19%    0.559
          0.01       7.15%    12.74%    0.562
          0.02       8.03%    14.41%    0.557
          0.03       8.83%    16.53%    0.534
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
7.16% with a Sharpe ratio of 0.56, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.00 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`excess_target`) to show how the yield/risk trade-off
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
