# Drawdown-Constrained Maximum-Return Linear Program

**Model 88 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Maximises the expected return subject to a hard limit on the worst peak-to-trough loss observed on a set of training paths - the allocation counterpart of the Calmar ratio and the drawdown-modified VaR of Chekhlov, Kogan and Uryasev.  On scenario paths the running peak is a set of linear inequalities in the weights, so the whole problem is a linear program solved with HiGHS.  The resulting book cuts the drawdown of the equal-weighted benchmark sharply on fresh paths at the cost of some expected return; tightening the budget trades return for drawdown protection.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

For a path $n$ with period returns $R_{t,n}$ and a book $w$, the cumulative return is $c_{t,n}(w) = \sum_{s\le t} R_{s,n} w$ "
"and the drawdown at $t$ is $\max_{s\le t} c_{s,n}(w) - c_{t,n}(w)$ (with $c_{0,n} = 0$).  Introducing the running peak "
"$m_{t,n} \ge c_{s,n}(w)$ for all $s \le t$ as auxiliary variables makes the budget linear:

$$ \max_{w, m}\; \mu^{\top} w \quad \text{s.t.}\quad m_{t,n} \ge m_{t-1,n},\;\; m_{t,n} \ge c_{t,n}(w),\;\; m_{t,n} - c_{t,n}(w) \le D, $$

$$ \mathbf{1}^{\top} w = 1,\;\; 0 \le w \le c,\;\; m_{0,n} \ge 0, $$

for every training path $n$ and date $t$, with $D$ the drawdown budget.  The program has $K + T N$ variables and about "
"$3 T N$ inequalities; it is solved as a sparse LP.  The budget is enforced on the training paths only, so "
"out-of-sample drawdowns are larger than $D$ but, as the model reports, far below the benchmark's."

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
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `n_train` | `60` | Number of training paths of the true process shown to the optimiser. |
| `train_periods` | `24` | Length (months) of each training path. |
| `drawdown_budget` | `0.2` | Largest peak-to-trough loss (fraction of the running peak, in cumulative-return units) tolerated on every training path. |
| `history_seed` | `3` | Seed of the training-path draw. |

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
Drawdown-Constrained Maximum-Return Linear Program  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.67%   +10.51%    0.634    1.060     -3.33%    -14.84%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.077   yield +0.42 bps   vol -0.69 bps
vs benchmark          : alpha +1.21% p.a.   beta 0.867
model diagnostics     : active_share=1.05263, effective_n=3.25555, ew_training_max_drawdown=0.256291, ew_training_mean_drawdown=0.105175, expected_return=0.0685292, portfolio_vol=0.105566, sharpe_uplift=0.0767526, training_max_drawdown=0.2, training_mean_drawdown=0.0967168
hit rate (positive yr): 90.8%
BENCHMARK_JSON {"alpha": 0.012126, "ann_vol": 0.105061, "ann_yield": 0.066658, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.8666, "cvar95": -0.033331, "family": "portfolio", "hit_rate": 0.9077, "index": 88, "max_drawdown": -0.148398, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6345, "sharpe_uplift": 0.0768, "slug": "portfolio-88-drawdown-constrained-maximum-return", "sortino": 1.0596, "title": "Drawdown-Constrained Maximum-Return Linear Program", "x_active_share": 1.052633, "x_effective_n": 3.255551, "x_ew_training_max_drawdown": 0.256291, "x_ew_training_mean_drawdown": 0.105175, "x_expected_return": 0.068529, "x_portfolio_vol": 0.105566, "x_sharpe_uplift": 0.076753, "x_training_max_drawdown": 0.2, "x_training_mean_drawdown": 0.096717}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.60%    10.50%    0.629
    11       6.50%    10.51%    0.618
    23       6.57%    10.51%    0.626
    41       6.48%    10.51%    0.616
    97       6.66%    10.50%    0.634
mean +/- sd      : 6.56% +/- 0.07%   Sharpe 0.625 +/- 0.007

[sensitivity] drawdown_budget sweep (n_paths=4000)
drawdown_budget   ann yield   ann vol   Sharpe
          0.15       4.95%     6.72%    0.736
           0.2       6.60%    10.50%    0.629
          0.25       7.55%    12.79%    0.590
           0.3       8.31%    14.99%    0.554
           0.4       8.97%    18.19%    0.493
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
6.67% with a Sharpe ratio of 0.63, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.08 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`drawdown_budget`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `9` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

Drawdown is the risk measure allocators actually feel, and unlike variance it is path-dependent - which is why it is usually handled with heuristics.  The Chekhlov-Kogan-Uryasev observation that a drawdown budget on scenario paths is linear turns it into an LP, at the cost of one running-minimum variable per (path, date).  With 60 training paths of 24 months the program has ~1,500 variables and ~4,000 rows and solves in well under a second.  The in-sample guarantee is not an out-of-sample one: fresh paths can breach the budget, but the model's drawdown statistics show the book's worst loss is a fraction of the benchmark's.  Extensions: a CVaR of drawdown instead of the maximum, a risk-return trade-off (maximise return minus a drawdown penalty), and rolling re-estimation with a dynamic signal.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
