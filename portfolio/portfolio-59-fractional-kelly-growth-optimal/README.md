# Fractional Kelly (Growth-Optimal) Allocation

**Model 59 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

The Kelly criterion maximises the expected geometric growth rate of wealth, which for small period returns is the mean-variance objective with unit risk aversion.  Full Kelly is famously aggressive; the fractional Kelly book blends it with the minimum-variance book.  The sweep over the Kelly fraction traces the growth-versus-volatility frontier, and the model reports expected log growth alongside the Sharpe ratio because Kelly optimises the former.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Maximising $\mathbb{E}[\log(1 + w^{\top}R)]$ and expanding to second order gives the
growth-optimal problem

$$ \max_w\; w^{\top}(h\mu) - \frac{1}{2}\,w^{\top}(h\Sigma)w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c, $$

i.e. mean-variance with $\gamma = 1$.  The fractional Kelly book is

$$ w(f) = f\,w^{\text{Kelly}} + (1-f)\,w^{\text{minvar}}, \qquad f \in [0,1], $$

a convex combination of the most and least aggressive long-only books in the collection.  Its
expected log growth is $h\mu^{\top}w - \tfrac12 h w^{\top}\Sigma w$ and its volatility is
$\sqrt{h\, w^{\top}\Sigma w}$; both are monotone in $f$, so the sweep over $f$ traces the
growth/volatility frontier.  The equal-weighted benchmark lies inside that frontier.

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
| `kelly_fraction` | `0.5` | Fraction of the growth-optimal (full Kelly) book held; the rest is in the minimum-variance book. |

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
Fractional Kelly (Growth-Optimal) Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.50%   +10.28%    0.632    1.055     -3.21%    -14.52%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.075   yield +0.25 bps   vol -0.92 bps
vs benchmark          : alpha +0.96% p.a.   beta 0.878
model diagnostics     : active_share=0.6, expected_log_growth=0.0616745, expected_return=0.067, portfolio_vol=0.103204, sharpe_uplift=0.0746107
hit rate (positive yr): 91.0%
BENCHMARK_JSON {"alpha": 0.009623, "ann_vol": 0.102766, "ann_yield": 0.064982, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.8778, "cvar95": -0.032113, "family": "portfolio", "hit_rate": 0.9099, "index": 59, "max_drawdown": -0.145208, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6323, "sharpe_uplift": 0.0746, "slug": "portfolio-59-fractional-kelly-growth-optimal", "sortino": 1.0553, "title": "Fractional Kelly (Growth-Optimal) Allocation", "x_active_share": 0.6, "x_expected_log_growth": 0.061674, "x_expected_return": 0.067, "x_portfolio_vol": 0.103204, "x_sharpe_uplift": 0.074611}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.49%    10.27%    0.631
    11       6.40%    10.26%    0.623
    23       6.43%    10.27%    0.626
    41       6.33%    10.28%    0.616
    97       6.54%    10.27%    0.637
mean +/- sd      : 6.44% +/- 0.08%   Sharpe 0.627 +/- 0.008

[sensitivity] kelly_fraction sweep (n_paths=4000)
kelly_fraction   ann yield   ann vol   Sharpe
             0       3.60%     4.63%    0.777
          0.25       5.08%     7.20%    0.706
           0.5       6.49%    10.27%    0.631
          0.75       7.81%    13.51%    0.578
             1       9.04%    16.81%    0.538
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
6.50% with a Sharpe ratio of 0.63, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.07 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`kelly_fraction`) to show how the yield/risk trade-off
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

Full Kelly has the highest expected growth and the highest volatility; at half Kelly the book gives up a little growth for a lot of volatility, which is the standard practitioners' recommendation.  The Sharpe ratio is not the right score for a growth-optimal book, so the model reports expected log growth as the headline diagnostic.  Extensions: a risk-free asset and leverage, drawdown-based fractional rules, and estimation error in mu.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
