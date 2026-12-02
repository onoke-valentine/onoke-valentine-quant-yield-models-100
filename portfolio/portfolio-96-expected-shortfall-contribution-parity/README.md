# Expected-Shortfall Contribution Parity

**Model 96 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Equalises contributions to the 95% expected shortfall instead of
to variance: each asset's share of the average tail loss is driven to 1/K by
minimising the squared dispersion of the scenario ES contributions.  Where
risk parity budgets *variance*, ES parity budgets *tail loss* — the quantity
regulators and risk committees actually constrain.  Benchmarked against the
equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Tail contributions.**  On a scenario sample, with portfolio losses
$\ell_s = -\mathbf{w}^{\top}\mathbf{R}_s$ and the $\beta$-VaR threshold
$v = q_{\beta}(\ell)$, the expected shortfall is the tail mean
$\mathrm{ES} = \mathbb{E}[\ell \mid \ell \ge v]$, and asset $k$'s
contribution is its share of the tail scenario losses:

$$
\mathrm{EC}_k(\mathbf{w}) \;=\;
w_k\,\mathbb{E}\big[R_k \mid \ell \ge v\big]
\quad\text{(a negative number: losses),}\qquad
\sum_k \mathrm{EC}_k = -\,\mathrm{ES}.
$$

**Programme.**  Weights minimise the squared dispersion of the
contributions around their equal share:

$$
\min_{\mathbf{w}}\;
\sum_{k=1}^{K}\Big(\mathrm{EC}_k(\mathbf{w})
   - \tfrac{1}{K}\textstyle\sum_j \mathrm{EC}_j(\mathbf{w})\Big)^2
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP from the inverse-volatility start.  At the optimum every
asset contributes the same amount to the *average tail loss*, so a single
name cannot dominate the crash scenarios — a stronger statement than equal
variance contributions when the left tail is what matters.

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
| `estimation_scenarios` | `2000` | Size of the scenario sample the tail contributions are estimated on. |
| `es_beta` | `0.95` | Tail level of the expected-shortfall decomposition. |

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
Expected-Shortfall Contribution Parity  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.73%    +6.93%    0.682    1.150     -1.81%     -9.72%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.29%    -16.40%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.124   yield -1.52 bps   vol -4.27 bps
vs benchmark          : alpha +0.86% p.a.   beta 0.602
model diagnostics     : active_share=0.64828, expected_return=0.0479742, portfolio_vol=0.0695702
hit rate (positive yr): 92.8%
BENCHMARK_JSON {"alpha": 0.00856, "ann_vol": 0.069259, "ann_yield": 0.047255, "benchmark_ann_vol": 0.111989, "benchmark_ann_yield": 0.062499, "benchmark_cvar95": -0.042857, "benchmark_sharpe": 0.5581, "beta": 0.6021, "cvar95": -0.018103, "family": "portfolio", "hit_rate": 0.9277, "index": 96, "max_drawdown": -0.097155, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6823, "sharpe_uplift": 0.1242, "slug": "portfolio-96-expected-shortfall-contribution-parity", "sortino": 1.1495, "title": "Expected-Shortfall Contribution Parity", "x_active_share": 0.64828, "x_expected_return": 0.047974, "x_portfolio_vol": 0.06957}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.75%     6.93%    0.686
    11       4.65%     6.89%    0.674
    23       4.67%     6.83%    0.683
    41       4.67%     7.06%    0.662
    97       4.75%     6.95%    0.683
mean +/- sd      : 4.70% +/- 0.05%   Sharpe 0.678 +/- 0.010

[sensitivity] es_beta sweep (n_paths=4000)
       es_beta   ann yield   ann vol   Sharpe
           0.9       4.75%     6.93%    0.685
          0.95       4.75%     6.93%    0.686
         0.975       4.81%     7.05%    0.682
          0.99       4.79%     7.02%    0.682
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
4.73% with a Sharpe ratio of 0.68, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.12 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`es_beta`) to show how the yield/risk trade-off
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
