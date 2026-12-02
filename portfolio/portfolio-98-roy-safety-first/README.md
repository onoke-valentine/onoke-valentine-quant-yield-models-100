# Roy Safety-First Portfolio

**Model 98 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Implements Roy's (1952) safety-first criterion — the rule
Markowitz himself called the more defensible twin of his own: maximise the
standardised distance between expected return and a disaster floor,
$(oldsymbol{\mu}^{	op}\mathbf{w} - R_{\min})/
\sqrt{\mathbf{w}^{	op}\Sigma\mathbf{w}}$.  Under normality this minimises
the probability of falling below the floor.  Benchmarked against the
equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Criterion.**  With a per-period disaster floor $R_{\min}$, Roy's
safety-first ratio is the standardised excess return

$$
\mathrm{SFR}(\mathbf{w}) \;=\;
\frac{\boldsymbol{\mu}_h^{\top}\mathbf{w} - R_{\min,h}}
     {\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}}},
\qquad R_{\min,h} = h\,R_{\min},
$$

and for Gaussian returns
$\Pr(\mathbf{w}^{\top}\mathbf{R} < R_{\min,h})
 = \Phi\big({-}\,\mathrm{SFR}(\mathbf{w})\big)$,
so maximising SFR *is* minimising the disaster probability.

**Programme.**

$$
\max_{\mathbf{w}}\;
\frac{\boldsymbol{\mu}_h^{\top}\mathbf{w} - R_{\min,h}}
     {\sqrt{\mathbf{w}^{\top}\Sigma_h\mathbf{w}}}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  With $R_{\min} = 0$ the rule coincides with the
maximum-Sharpe tangency portfolio; a positive disaster floor tilts the
solution towards assets with reliably positive floors, trading Sharpe for
safety — the sensitivity sweep over $R_{\min}$ exhibits the tilt.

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
| `minimum_return` | `0.05` | Annual disaster floor the safety-first ratio refers to. |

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
Roy Safety-First Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +9.07%   +16.82%    0.540    0.885     -6.98%    -23.88%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.018   yield +2.83 bps   vol +5.62 bps
vs benchmark          : alpha +0.57% p.a.   beta 1.411
model diagnostics     : active_share=1.25, expected_return=0.098, portfolio_vol=0.168849
hit rate (positive yr): 86.9%
BENCHMARK_JSON {"alpha": 0.005692, "ann_vol": 0.168161, "ann_yield": 0.090745, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 1.4108, "cvar95": -0.06979, "family": "portfolio", "hit_rate": 0.8688, "index": 98, "max_drawdown": -0.23881, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5396, "sharpe_uplift": -0.0181, "slug": "portfolio-98-roy-safety-first", "sortino": 0.8848, "title": "Roy Safety-First Portfolio", "x_active_share": 1.25, "x_expected_return": 0.098, "x_portfolio_vol": 0.168849}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       9.05%    16.80%    0.539
    11       8.93%    16.81%    0.531
    23       8.97%    16.79%    0.534
    41       8.78%    16.81%    0.523
    97       9.14%    16.80%    0.544
mean +/- sd      : 8.98% +/- 0.14%   Sharpe 0.534 +/- 0.008

[sensitivity] minimum_return sweep (n_paths=4000)
minimum_return   ann yield   ann vol   Sharpe
             0       3.93%     4.97%    0.790
          0.03       8.69%    15.52%    0.560
          0.05       9.05%    16.80%    0.539
          0.08       9.05%    16.86%    0.537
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
9.07% with a Sharpe ratio of 0.54, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of -0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`minimum_return`) to show how the yield/risk trade-off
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
