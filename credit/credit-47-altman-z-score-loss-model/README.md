# Altman Z'-Score Loss Model

**Model 47 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices a ten-firm high-yield book with the Altman Z' score as the
default model. Each firm's Z' combines five ratios (working capital,
retained earnings, EBIT and sales over assets, book equity over
liabilities) with the published private-firm weights, and a logistic
mapping turns the score into a one-year default probability. The market,
rating-style, prices every firm on leverage alone, so its probability is
the best linear function of one ratio and is wrong name by name wherever
the other four carry information: firms with strong earnings and
liquidity but high leverage are overcharged, firms with weak ones and
moderate leverage are undercharged. Defaults follow a one-factor Gaussian
copula on the Z' probabilities, and the long-only mean-variance book is
built on them. The benchmark is the equal-weighted book on the same
scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Score.** $Z'_k = 0.717\,x_{1k} + 0.847\,x_{2k} + 3.107\,x_{3k} + 0.420\,x_{4k} + 0.998\,x_{5k}$ with
$x_{4k} = (1-\ell_k)/\ell_k$ the book-equity-to-liabilities ratio implied by leverage $\ell_k$.

**Default probability.** $\mathrm{logit}\,P_k = a + b\,Z'_k$ with $b < 0$, anchored so that $P(Z' = 1.8) = 7\%$.

**Market.** The market regresses $\mathrm{logit}\,P_k$ on $x_{4k}$ alone and quotes every name at
$s_k = \delta\,\hat P^{mkt}_k (1+\pi) m_k$; the leverage-only line is right on average and misses
every name whose other ratios move its score.

**Returns and allocation.** The bond earns $s_k h$ per period and loses $\delta$ on default with
per-period probability $1-e^{-\lambda_k h}$, $\lambda_k = -\ln(1-P_k)$: $\mu_k = s_k h - \delta(1-e^{-\lambda_k h})$.
Defaults follow a one-factor Gaussian copula with correlation $\rho$ on those probabilities; the
covariance stacks its default covariance with mark-to-market noise. Long-only mean-variance with a
position cap; the benchmark is the equal-weighted book on the same scenarios.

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
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Total liabilities over total assets of each firm (x4, book equity over total liabilities, is its inverse minus one). |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `x1_working_capital` | `(0.12, 0.05, 0.18, 0.08, 0.02, 0.15, -0.02, 0.1, 0.04, 0.2)` | Working capital over total assets of each firm (x1). |
| `x2_retained_earnings` | `(0.15, 0.05, 0.2, 0.0, -0.05, 0.12, 0.08, 0.18, 0.02, 0.25)` | Retained earnings over total assets of each firm (x2). |
| `x3_ebit` | `(0.05, 0.04, 0.055, 0.045, 0.035, 0.05, 0.045, 0.05, 0.04, 0.06)` | Earnings before interest and taxes over total assets of each firm (x3). |
| `x5_sales` | `(0.9, 0.6, 1.2, 0.5, 0.4, 1.0, 0.8, 1.1, 0.7, 1.3)` | Sales over total assets of each firm (x5). |
| `z_weights` | `(0.717, 0.847, 3.107, 0.42, 0.998)` | Altman Z' coefficients of (x1, x2, x3, x4, x5) for private firms. |
| `logit_slope` | `-1.674` | Slope of the logit of the default probability on the Z' score (negative: a higher score is safer). |
| `logit_scale` | `1.0` | Multiplier of the logit slope (a steeper mapping widens the gap between the Z' model and the leverage-only market). |
| `pd_anchor_z` | `1.8` | Z' score at which the mapping is anchored. |
| `pd_anchor` | `0.07` | Default probability at the anchor score. |
| `market_pd_multiple` | `(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)` | Name-specific error the market adds to its leverage-based default probability (above 1 = quoted too wide). |
| `risk_premium` | `0.5` | Risk premium the market adds to its expected loss. |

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
Altman Z'-Score Loss Model  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.31%    +6.39%    0.988    1.240     -2.01%    -10.96%
benchmark (equal wt)       +1.20%    +7.12%    0.169    0.199     -6.33%    -14.90%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.819   yield +5.11 bps   vol -0.73 bps
vs benchmark          : alpha +5.61% p.a.   beta 0.525
model diagnostics     : EL_annual=0.0326966, PD_ratio_spread=5.60847, PD_weighted_market=0.142575, PD_weighted_z=0.0696813, spread_carry=0.0962382
hit rate (positive yr): 95.1%
BENCHMARK_JSON {"alpha": 0.056103, "ann_vol": 0.063943, "ann_yield": 0.063146, "benchmark_ann_vol": 0.071233, "benchmark_ann_yield": 0.012031, "benchmark_cvar95": -0.063304, "benchmark_sharpe": 0.1689, "beta": 0.525, "cvar95": -0.020134, "family": "credit", "hit_rate": 0.9513, "index": 47, "max_drawdown": -0.109638, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.9875, "sharpe_uplift": 0.8186, "slug": "credit-47-altman-z-score-loss-model", "sortino": 1.24, "title": "Altman Z'-Score Loss Model", "x_EL_annual": 0.032697, "x_PD_ratio_spread": 5.608467, "x_PD_weighted_market": 0.142575, "x_PD_weighted_z": 0.069681, "x_spread_carry": 0.096238}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.37%     6.37%    1.001
    11       6.34%     6.37%    0.995
    23       6.40%     6.33%    1.010
    41       6.37%     6.36%    1.002
    97       6.34%     6.38%    0.994
mean +/- sd      : 6.36% +/- 0.02%   Sharpe 1.000 +/- 0.006

[sensitivity] logit_scale sweep (n_paths=4000)
   logit_scale   ann yield   ann vol   Sharpe
           0.5       3.42%     6.27%    0.546
             1       6.37%     6.37%    1.001
           1.5      10.40%     6.40%    1.625
             2      15.61%     6.47%    2.411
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
6.31% with a Sharpe ratio of 0.99, against
1.20% and 0.17 for the benchmark — a
risk-adjusted uplift of +0.82 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`logit_scale`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `11` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The logistic Z'-to-probability mapping is anchored at one point and its
slope is a parameter; the market's leverage-only line is re-fitted for
every parameter set, so the information gap is always measured against
the market's best single-ratio view. With ``logit_scale`` of zero every
firm maps to the anchor probability and the model has no information
advantage, which is the natural null of the sweep.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
