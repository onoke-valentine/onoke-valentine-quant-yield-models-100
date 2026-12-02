# Mean-CVaR Portfolio (Rockafellar-Uryasev)

**Model 68 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Minimises the 95% conditional value-at-risk of the one-period
return distribution subject to matching the benchmark's expected return, via
the Rockafellar-Uryasev linear programme: CVaR is represented by an
auxiliary variable plus scenario shortfall slacks, turning a coherent tail
risk measure into a linear program solved with HiGHS.  Benchmarked against
the equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**CVaR representation.**  For a loss $L = -\mathbf{w}^{\top}\mathbf{R}$ and
level $\beta$, the Rockafellar-Uryasev identity gives

$$
\mathrm{CVaR}_{\beta}(\mathbf{w})
 = \min_{\alpha \in \mathbb{R}}\;
   \alpha + \frac{1}{(1-\beta)}\,
   \mathbb{E}\big[(L - \alpha)^{+}\big],
$$

and the minimiser $\alpha^{\ast}$ is the $\beta$-VaR.  On a scenario sample
$\{\mathbf{R}_s\}$ the expectation is a finite sum, so the whole tail measure
becomes linear in $(\mathbf{w}, \alpha, \mathbf{u})$ with slacks
$u_s \ge -( \mathbf{w}^{\top}\mathbf{R}_s) - \alpha$, $u_s \ge 0$.

**Programme.**

$$
\min_{\mathbf{w},\alpha,\mathbf{u}}\;
\alpha + \frac{1}{S(1-\beta)}\sum_{s=1}^{S} u_s
\quad\text{s.t.}\quad
u_s \ge -\mathbf{w}^{\top}\mathbf{R}_s - \alpha,\;\;
u_s \ge 0,\;\;
\bar{\mathbf{R}}^{\top}\mathbf{w} \ge \bar{R},
\;\; \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

where $\bar{\mathbf{R}}$ is the scenario mean vector and $\bar{R}$ the
benchmark's mean per-period return, so the tail-minimal book still matches
the naive book's expected yield.  Solved as a linear program with HiGHS.

**Risk-adjusted yield.**  The CVaR-minimal weights are held over the horizon
and the realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.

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
| `estimation_scenarios` | `2000` | Number of scenarios in the CVaR linear programme. |
| `cvar_beta` | `0.95` | Tail level of the conditional value-at-risk objective. |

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
Mean-CVaR Portfolio (Rockafellar-Uryasev)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.72%    +8.65%    0.662    1.111     -2.51%    -12.15%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.104   yield -0.53 bps   vol -2.55 bps
vs benchmark          : alpha +1.16% p.a.   beta 0.717
model diagnostics     : active_share=1, estimated_cvar=0.0465751, expected_return=0.0585444, portfolio_vol=0.0868427
hit rate (positive yr): 92.0%
BENCHMARK_JSON {"alpha": 0.011551, "ann_vol": 0.086466, "ann_yield": 0.057213, "benchmark_ann_vol": 0.111989, "benchmark_ann_yield": 0.062499, "benchmark_cvar95": -0.042857, "benchmark_sharpe": 0.5581, "beta": 0.7174, "cvar95": -0.025075, "family": "portfolio", "hit_rate": 0.9205, "index": 68, "max_drawdown": -0.121518, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6617, "sharpe_uplift": 0.1036, "slug": "portfolio-68-mean-cvar-rockafellar-uryasev", "sortino": 1.1105, "title": "Mean-CVaR Portfolio (Rockafellar-Uryasev)", "x_active_share": 1.0, "x_estimated_cvar": 0.046575, "x_expected_return": 0.058544, "x_portfolio_vol": 0.086843}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.77%     8.65%    0.667
    11       6.12%     9.25%    0.662
    23       5.93%     9.39%    0.632
    41       6.10%    10.14%    0.602
    97       6.32%     9.88%    0.640
mean +/- sd      : 6.05% +/- 0.21%   Sharpe 0.640 +/- 0.026

[sensitivity] cvar_beta sweep (n_paths=4000)
     cvar_beta   ann yield   ann vol   Sharpe
           0.9       5.78%     8.66%    0.668
          0.95       5.77%     8.65%    0.667
         0.975       5.77%     8.65%    0.667
          0.99       5.75%     8.64%    0.665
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
5.72% with a Sharpe ratio of 0.66, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cvar_beta`) to show how the yield/risk trade-off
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
