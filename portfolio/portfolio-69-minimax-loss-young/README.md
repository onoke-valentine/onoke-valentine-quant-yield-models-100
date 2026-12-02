# Minimax-Loss Portfolio (Young 1998)

**Model 69 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Young's minimax model: maximise the scenario-expected return
subject to a hard bound on the worst one-period loss across every scenario —
a max-min programme that becomes a linear program because the maximum loss
is controlled by one scenario inequality per draw.  The result is the most
aggressive book that never loses more than the allowed amount in any sampled
month, benchmarked against the equal-weighted naive book on the same
scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Programme.**  On a scenario sample $\{\mathbf{R}_s\}_{s=1}^{S}$ with mean
vector $\bar{\mathbf{R}}$ and loss bound $M$, Young's minimax model is

$$
\max_{\mathbf{w}}\; \bar{\mathbf{R}}^{\top}\mathbf{w}
\quad\text{s.t.}\quad
\mathbf{w}^{\top}\mathbf{R}_s \;\ge\; -M
\;\;\forall s,\qquad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

equivalently the LP

$$
\min_{\mathbf{w}}\; -\bar{\mathbf{R}}^{\top}\mathbf{w}
\quad\text{s.t.}\quad
-\mathbf{R}\mathbf{w} \le M\,\mathbf{1},\qquad
\mathbf{1}^{\top}\mathbf{w} = 1,\;\; \mathbf{0} \le \mathbf{w} \le w_{\max}\mathbf{1}.
$$

**Interpretation.**  Whereas variance penalises dispersion symmetrically,
the minimax rule bounds the *left tail directly*: the book takes the
highest expected return compatible with surviving the worst sampled month
with a loss of at most $M$.  As $M$ tightens the solution migrates towards
cash-like assets; as it loosens it converges to the maximum-expected-return
vertex.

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
| `estimation_scenarios` | `2000` | Number of scenarios constrained by the minimax bound. |
| `max_loss` | `0.05` | Largest tolerated one-period loss in any sampled scenario. |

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
Minimax-Loss Portfolio (Young 1998)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.34%    +6.09%    0.713    1.209     -1.42%     -8.44%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.155   yield -1.91 bps   vol -5.11 bps
vs benchmark          : alpha +1.13% p.a.   beta 0.497
model diagnostics     : active_share=1.1, expected_return=0.0438603, portfolio_vol=0.0611503, worst_scenario_return=-0.05
hit rate (positive yr): 93.8%
BENCHMARK_JSON {"alpha": 0.011324, "ann_vol": 0.060879, "ann_yield": 0.04339, "benchmark_ann_vol": 0.111989, "benchmark_ann_yield": 0.062499, "benchmark_cvar95": -0.042857, "benchmark_sharpe": 0.5581, "beta": 0.4971, "cvar95": -0.014204, "family": "portfolio", "hit_rate": 0.9384, "index": 69, "max_drawdown": -0.084394, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7127, "sharpe_uplift": 0.1546, "slug": "portfolio-69-minimax-loss-young", "sortino": 1.2089, "title": "Minimax-Loss Portfolio (Young 1998)", "x_active_share": 1.1, "x_expected_return": 0.04386, "x_portfolio_vol": 0.06115, "x_worst_scenario_return": -0.05}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.38%     6.09%    0.718
    11       4.63%     6.29%    0.737
    23       3.63%     4.76%    0.761
    41       4.38%     5.83%    0.750
    97       3.78%     5.27%    0.718
mean +/- sd      : 4.16% +/- 0.43%   Sharpe 0.737 +/- 0.019

[sensitivity] max_loss sweep (n_paths=4000)
      max_loss   ann yield   ann vol   Sharpe
          0.03       6.28%    11.19%    0.561
          0.05       4.38%     6.09%    0.718
          0.08       5.84%     9.68%    0.603
          0.12       7.58%    13.27%    0.571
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
4.34% with a Sharpe ratio of 0.71, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.15 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`max_loss`) to show how the yield/risk trade-off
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
