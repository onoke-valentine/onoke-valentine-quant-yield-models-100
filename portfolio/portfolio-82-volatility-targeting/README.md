# Volatility-Targeting Overlay

**Model 82 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Takes the mean-variance book and rescales it to a fixed annual
volatility target: when the optimised book is riskier than the target the
excess is parked in the cash-like asset, when it is safer the full risk
budget is deployed.  Constant-volacity overlays are the standard
risk-management layer on top of any allocation model, and here they
deliberately trade a little yield for a tightly controlled risk profile.
Benchmarked against the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Overlay.**  Let $\mathbf{w}_{\mathrm{MV}}$ be the long-only mean-variance
weights and $\sigma_p = \sqrt{\mathbf{w}_{\mathrm{MV}}^{\top}\Sigma\,
\mathbf{w}_{\mathrm{MV}}}$ their annualised volatility.  The overlay scales
the risky book to the target $\sigma^{\ast}$ without leverage:

$$
c \;=\; \min\!\Big(1,\; \frac{\sigma^{\ast}}{\sigma_p}\Big),
\qquad
\mathbf{w} \;=\; c\,\mathbf{w}_{\mathrm{MV}} \;+\; (1 - c)\,\mathbf{e}_{\mathrm{cash}}.
$$

**Effect.**  When $c < 1$ the book's volatility is approximately
$\sigma^{\ast}$ (cash being nearly volatility-free), so the realised Sharpe
ratio is preserved while the yield scales down with $c$ — the trade every
volatility-targeting mandate makes.  Because $c$ is capped at 1, the overlay
never leverages up in calm regimes.

**Risk-adjusted yield.**  The scaled weights are held over the simulated
horizon and compared with the equal-weight benchmark on identical shocks.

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
| `risk_aversion` | `4.0` | Mean-variance risk aversion of the underlying book. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `target_vol` | `0.1` | Annualised volatility the overlay scales the book to. |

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
Volatility-Targeting Overlay  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.67%   +10.24%    0.651    1.091     -3.19%    -14.34%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.093   yield +0.42 bps   vol -0.96 bps
vs benchmark          : alpha +1.21% p.a.   beta 0.864
model diagnostics     : active_share=1.01599, expected_return=0.0685314, portfolio_vol=0.10291, scale=0.843296
hit rate (positive yr): 91.6%
BENCHMARK_JSON {"alpha": 0.01208, "ann_vol": 0.102437, "ann_yield": 0.06668, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.8642, "cvar95": -0.031868, "family": "portfolio", "hit_rate": 0.9164, "index": 82, "max_drawdown": -0.143445, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6509, "sharpe_uplift": 0.0932, "slug": "portfolio-82-volatility-targeting", "sortino": 1.091, "title": "Volatility-Targeting Overlay", "x_active_share": 1.015991, "x_expected_return": 0.068531, "x_portfolio_vol": 0.10291, "x_scale": 0.843296}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.64%    10.24%    0.648
    11       6.54%    10.25%    0.639
    23       6.60%    10.24%    0.644
    41       6.50%    10.25%    0.634
    97       6.69%    10.24%    0.654
mean +/- sd      : 6.59% +/- 0.08%   Sharpe 0.644 +/- 0.008

[sensitivity] target_vol sweep (n_paths=4000)
    target_vol   ann yield   ann vol   Sharpe
          0.06       5.16%     7.12%    0.725
          0.08       5.91%     8.63%    0.685
           0.1       6.64%    10.24%    0.648
          0.14       7.29%    11.80%    0.618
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
6.67% with a Sharpe ratio of 0.65, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.09 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`target_vol`) to show how the yield/risk trade-off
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
