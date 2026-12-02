# Vasicek Single-Factor Economic-Capital Portfolio

**Model 6 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Uses the Vasicek (1987) one-factor credit model in its
large-homogeneous-portfolio limit, where the whole loss distribution collapses
to a single formula, to compute expected loss, unexpected loss and 99.9%
economic capital analytically. Positions are then sized so that the book
maximises yield per unit of economic capital — the RAROC objective — and the
result is compared with an equal-weighted book on simulated Vasicek losses.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Vasicek one-factor loss.** Each obligor defaults when its standardised asset
return falls below $\Phi^{-1}(p_k)$, with $a_k = \sqrt\rho Z+\sqrt{1-\rho}\varepsilon_k$.
Conditional on the systematic factor $Z$ the probability of default is

$$
p_k(Z) = \Phi\!\left(\frac{\Phi^{-1}(p_k) - \sqrt{\rho}\,Z}{\sqrt{1-\rho}}\right),
$$

so the portfolio default rate of a large homogeneous portfolio is itself
$F^{-1}$-distributed and the $\alpha$-quantile of the loss fraction has the
closed form

$$
q_\alpha = \Phi\!\left(\frac{\Phi^{-1}(\bar p) + \sqrt{\rho}\,\Phi^{-1}(\alpha)}{\sqrt{1-\rho}}\right),
\qquad
\mathrm{EL} = \bar p\,\mathrm{LGD},\quad
\mathrm{EC}_{99.9} = \mathrm{LGD}\,(q_{0.999} - \bar p).
$$

**RAROC allocation.** With spread income $s_k$, expected loss
$\mathrm{EL}_k = p_k\mathrm{LGD}$ and idiosyncratic unexpected loss
$\mathrm{UL}_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$ the risk-adjusted return on
capital of obligor $k$ is

$$
\mathrm{RAROC}_k = \frac{s_k - \mathrm{EL}_k}{\mathrm{UL}_k},
$$

and the long-only mean-variance allocation
$\max_{\mathbf w}\mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
with $\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2)$
maximises portfolio RAROC for a given capital budget.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `capital_quantile` | `0.999` | Confidence level of the economic-capital charge. |
| `capital_ratio` | `0.08` | Capital held per unit of unexpected loss (Basel-style). |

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
Vasicek Single-Factor Economic-Capital Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.02%    +6.83%    0.443    0.522     -5.72%    -13.20%
benchmark (equal wt)       +1.24%    +4.83%    0.257    0.321     -3.76%     -9.66%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.185   yield +1.78 bps   vol +2.00 bps
vs benchmark          : alpha +1.77% p.a.   beta 1.089
model diagnostics     : EC_999=0.0132605, EL_annual=0.0336963, PD_annual_weighted=0.0748807, RAROC=0.205199, UL_999=0.165757
hit rate (positive yr): 80.6%
BENCHMARK_JSON {"alpha": 0.01768, "ann_vol": 0.068296, "ann_yield": 0.030226, "benchmark_ann_vol": 0.048315, "benchmark_ann_yield": 0.012432, "benchmark_cvar95": -0.037639, "benchmark_sharpe": 0.2573, "beta": 1.0891, "cvar95": -0.057214, "family": "credit", "hit_rate": 0.806, "index": 6, "max_drawdown": -0.131973, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4426, "sharpe_uplift": 0.1852, "slug": "credit-06-vasicek-single-factor-capital", "sortino": 0.5218, "title": "Vasicek Single-Factor Economic-Capital Portfolio", "x_EC_999": 0.013261, "x_EL_annual": 0.033696, "x_PD_annual_weighted": 0.074881, "x_RAROC": 0.205199, "x_UL_999": 0.165757}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.06%     6.81%    0.449
    11       3.02%     6.84%    0.441
    23       3.08%     6.81%    0.452
    41       3.07%     6.80%    0.451
    97       3.03%     6.82%    0.444
mean +/- sd      : 3.05% +/- 0.03%   Sharpe 0.447 +/- 0.005

[sensitivity] correlation sweep (n_paths=4000)
   correlation   ann yield   ann vol   Sharpe
          0.05       3.13%     7.06%    0.443
          0.15       3.11%     6.85%    0.454
          0.25       3.00%     6.68%    0.450
          0.35       2.88%     6.52%    0.441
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
3.02% with a Sharpe ratio of 0.44, against
1.24% and 0.26 for the benchmark — a
risk-adjusted uplift of +0.19 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`correlation`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `10` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
