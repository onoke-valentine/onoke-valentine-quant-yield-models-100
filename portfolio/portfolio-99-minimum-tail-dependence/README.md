# Minimum Tail-Dependence Portfolio

**Model 99 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Minimises exposure to assets that crash *together*: the
scenario sample yields a matrix of joint tail-event probabilities — how often
each pair of assets lands in its own bottom decile in the same month — and
weights minimise the quadratic form w'Tw of that tail-dependence matrix under
the usual budget and cap constraints.  The rule diversifies crash risk
directly, not variance.  Benchmarked against the equal-weighted naive book
on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Tail-dependence matrix.**  On the scenario sample, mark each asset's tail
events $T_{s,k} = \mathbf{1}\{R_{s,k} \le q_{\alpha}(R_k)\}$ (its own
$\alpha$-quantile) and define the joint tail probability

$$
\mathcal{T}_{jk} \;=\;
\Pr\big(T_{j} \cap T_{k}\big)
\;=\; \frac{1}{S}\sum_{s=1}^{S} T_{s,j}\,T_{s,k},
$$

symmetric with diagonal
$\mathcal{T}_{kk} = \alpha$.  Large off-diagonal entries flag pairs whose
crashes arrive together — the co-movement that kills diversified books in
exactly the states where diversification is needed.

**Programme.**

$$
\min_{\mathbf{w}}\; \mathbf{w}^{\top}\mathcal{T}\mathbf{w}
\quad\text{s.t.}\quad
\sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP (gradient $2\mathcal{T}\mathbf{w}$).  The objective is the
variance of the portfolio's *tail-event exposure* — a quadratic form in
crash co-occurrence rather than in return covariance — so the solution
systematically avoids clusters of assets that share disaster scenarios.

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
| `estimation_scenarios` | `3000` | Size of the scenario sample the tail matrix is estimated on. |
| `tail_quantile` | `0.1` | Alpha of each asset's own tail-event definition. |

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
Minimum Tail-Dependence Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.25%   +11.20%    0.558    0.915     -4.23%    -16.37%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.23%    -16.37%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.000   yield +0.00 bps   vol +0.00 bps
vs benchmark          : alpha -0.00% p.a.   beta 1.000
model diagnostics     : active_share=0, expected_return=0.0655, portfolio_vol=0.112459, tail_exposure=0.000333335
hit rate (positive yr): 88.2%
BENCHMARK_JSON {"alpha": -0.0, "ann_vol": 0.112016, "ann_yield": 0.062514, "benchmark_ann_vol": 0.112016, "benchmark_ann_yield": 0.062514, "benchmark_cvar95": -0.04229, "benchmark_sharpe": 0.5581, "beta": 1.0, "cvar95": -0.04229, "family": "portfolio", "hit_rate": 0.8822, "index": 99, "max_drawdown": -0.163684, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5581, "sharpe_uplift": 0.0, "slug": "portfolio-99-minimum-tail-dependence", "sortino": 0.915, "title": "Minimum Tail-Dependence Portfolio", "x_active_share": 0.0, "x_expected_return": 0.0655, "x_portfolio_vol": 0.112459, "x_tail_exposure": 0.000333}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.26%    11.18%    0.559
    11       6.15%    11.19%    0.550
    23       6.19%    11.19%    0.553
    41       6.08%    11.20%    0.543
    97       6.24%    11.20%    0.557
mean +/- sd      : 6.18% +/- 0.07%   Sharpe 0.553 +/- 0.006

[sensitivity] tail_quantile sweep (n_paths=4000)
 tail_quantile   ann yield   ann vol   Sharpe
          0.05       6.26%    11.18%    0.559
           0.1       6.26%    11.18%    0.559
           0.2       6.26%    11.18%    0.559
           0.3       6.26%    11.18%    0.559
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
6.25% with a Sharpe ratio of 0.56, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.00 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`tail_quantile`) to show how the yield/risk trade-off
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
