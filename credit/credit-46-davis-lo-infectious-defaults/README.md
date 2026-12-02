# Davis-Lo Infectious Defaults

**Model 46 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices a ten-name high-yield bond book when defaults are contagious.
Obligors sit on a chain; each first defaults on its own one-factor asset
shock, as in a standard Gaussian copula, but an obligor whose upstream
neighbour has defaulted catches the default with a fixed probability,
the Davis-Lo business-peak extension. The model's default probability
for every obligor is therefore its standalone probability plus the
contagion flowing down the chain, which an exact recursion delivers, and
the mean-variance book is built on those infectious probabilities. The
market quotes every name on its standalone probability with a
name-specific error, so it underprices the expected loss of every
obligor downstream of a weak neighbour. The benchmark is the
equal-weighted book on the same contagious scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Contagion.** Obligor $k$ defaults when its asset shock $a_k = \sqrt{\rho}\,Z + \sqrt{1-\rho}\,\varepsilon_k$
falls below $-\Phi^{-1}(1-p_k)$, with $p_k$ the standalone period probability implied by the
Merton distance to default. On the chain $0 \to 1 \to \dots \to K-1$ an obligor also defaults when
its predecessor defaults and a Bernoulli($\beta$) coin lands heads. The infectious probability is
$P_k = p_k + (1-p_k)\,\beta\,P_{k-1}$ with $P_0 = p_0$, so the recursion is exact and closed form.

**Quotes.** The market quotes name $k$ at $s_k = \delta\,p^{(1y)}_k (1+\pi) m_k$ on the *standalone*
annual probability $p^{(1y)}_k$, with a risk premium $\pi$ and a name-specific error $m_k$.

**Returns and allocation.** The bond earns $s_k h$ per period and loses $\delta$ on default with
infectious probability $P_k$, so $\mu_k = s_k h - \delta P_k$. The covariance stacks the one-factor
default covariance on the infectious probabilities, $\Sigma = \rho\, vv^\top + (1-\rho)\,\mathrm{diag}(v^2)$
with $v_k = \delta\sqrt{P_k(1-P_k)}$, plus mark-to-market noise. Long-only mean-variance with a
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
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Horizon of the Merton default probability, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `infection_prob` | `0.3` | Probability that a default on obligor k-1 triggers a default on obligor k in the same period (Davis-Lo business-peak contagion along the chain 0 -> 1 -> ... -> 9). |
| `market_pd_multiple` | `(1.5, 0.7, 1.4, 0.8, 1.2, 1.3, 0.7, 1.4, 1.3, 0.9)` | Ratio of the market's estimate of each name's standalone default probability to the model's (above 1 = quoted too wide, cheap). |
| `risk_premium` | `0.5` | Risk premium the market adds to the expected loss of every name. |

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
Davis-Lo Infectious Defaults  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.40%    +6.93%    0.346    0.403     -6.45%    -13.73%
benchmark (equal wt)       +0.31%    +6.44%    0.048    0.055     -7.39%    -14.23%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.298   yield +2.09 bps   vol +0.50 bps
vs benchmark          : alpha +2.18% p.a.   beta 0.876
model diagnostics     : EL_annual=0.0393867, PD_ratio_weighted=1.39034, PD_weighted_infectious=0.0073099, PD_weighted_standalone=0.00593147, spread_carry=0.0656142
hit rate (positive yr): 76.4%
BENCHMARK_JSON {"alpha": 0.021767, "ann_vol": 0.069336, "ann_yield": 0.023991, "benchmark_ann_vol": 0.064378, "benchmark_ann_yield": 0.003095, "benchmark_cvar95": -0.073869, "benchmark_sharpe": 0.0481, "beta": 0.8761, "cvar95": -0.064516, "family": "credit", "hit_rate": 0.7645, "index": 46, "max_drawdown": -0.137348, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.346, "sharpe_uplift": 0.2979, "slug": "credit-46-davis-lo-infectious-defaults", "sortino": 0.4032, "title": "Davis-Lo Infectious Defaults", "x_EL_annual": 0.039387, "x_PD_ratio_weighted": 1.390341, "x_PD_weighted_infectious": 0.00731, "x_PD_weighted_standalone": 0.005931, "x_spread_carry": 0.065614}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.33%     6.95%    0.336
    11       2.45%     6.85%    0.358
    23       2.45%     6.84%    0.358
    41       2.31%     6.99%    0.330
    97       2.42%     6.92%    0.349
mean +/- sd      : 2.39% +/- 0.07%   Sharpe 0.346 +/- 0.013

[sensitivity] infection_prob sweep (n_paths=4000)
infection_prob   ann yield   ann vol   Sharpe
             0       4.23%     7.81%    0.541
          0.15       3.32%     7.58%    0.439
           0.3       2.33%     6.95%    0.336
           0.5       1.15%     7.06%    0.162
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
2.40% with a Sharpe ratio of 0.35, against
0.31% and 0.05 for the benchmark — a
risk-adjusted uplift of +0.30 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`infection_prob`) to show how the yield/risk trade-off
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

The contagious default probabilities are an exact recursion on a chain, so
the model's moments need no simulation. The Monte-Carlo draws the
contagion explicitly (own shock, then propagation down the chain), so the
realised default frequencies reproduce the recursion. The market's quotes
ignore contagion by construction: with zero infection the model reduces to
the standard one-factor Gaussian copula and the two agree.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
