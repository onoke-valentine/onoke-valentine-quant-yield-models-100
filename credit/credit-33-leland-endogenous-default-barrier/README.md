# Leland Endogenous-Default-Barrier Credit Portfolio

**Model 33 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Uses the Leland (1994) structural model in which the default barrier is
not a covenant but an optimal decision: equity holders service the perpetual
coupon as long as the equity has value and default when the firm value reaches
the barrier that satisfies value matching and smooth pasting. The barrier is a
closed-form function of the coupon, the tax rate, the payout rate and the
asset volatility, so firms with identical leverage but different coupons
default at different points. The market quotes spreads from the Merton model
(default only at maturity at face value); the model's first-passage
probabilities to the endogenous barrier are lower for moderately couponed
firms, and the mean-variance book buys the names where the Merton quote
overstates the default probability most.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Leland barrier.** With risk-free rate $r$, payout rate $\delta$, tax rate $\tau$
and coupon $C$, the equity of a firm with value $V > V_B$ solves

$$
\tfrac12\sigma^2 V^2 E'' + (r-\delta)V E' - rE + \delta V - C = 0, \qquad E(V_B) = 0,
$$

whose bounded solution is $E(V) = V - (1-\tau)\dfrac{C}{r} + \Big[(1-\tau)\dfrac{C}{r} - V_B\Big]\Big(\dfrac{V}{V_B}\Big)^{-a_1}$,
where $a_1$ is the positive root of $\tfrac12\sigma^2 a(a-1) + (r-\delta)a - r = 0$,

$$
a_1 = \tfrac12 + \frac{r-\delta}{\sigma^2} + \sqrt{\Big(\frac{r-\delta}{\sigma^2} - \tfrac12\Big)^2 + \frac{2r}{\sigma^2}}.
$$

Equity holders choose $V_B$ to maximise $E$; the smooth-pasting condition
$E'(V_B) = 0$ gives the endogenous barrier

$$
V_B = \frac{a_1}{1 + a_1}\,\frac{(1-\tau)C}{r}.
$$

**Default probability.** The annual default probability is the Black-Cox
first-passage probability to $V_B$ under the physical drift
$\nu = (\mu - \delta) - \sigma^2/2$; it is converted into a constant hazard and a
per-period probability $p_k = 1 - e^{-h_k/ppy}$.

**Mispricing and allocation.** The market quotes $s_k = \delta\,PD^{Merton}_k(1+\pi)$
with $PD^{Merton}_k = \Phi(-DD_k)$; carry is $(s_k - \delta\,p_k)h$. Long-only
mean-variance with the one-factor Gaussian copula of default indicators; the
equal-weighted benchmark is simulated on the same scenarios.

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
| `coupon_rate` | `(0.0711, 0.0641, 0.0689, 0.0672, 0.0707, 0.0665, 0.0705, 0.068, 0.0688, 0.0649)` | Annual coupon rate on the face value of every name's perpetual debt. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `payout_rate` | `0.04` | Total payout rate of the firm (fraction of firm value) in the Leland model. |
| `risk_free_rate` | `0.04` | Risk-free interest rate. |
| `tax_rate` | `0.25` | Corporate tax rate (the coupon carries a tax shield). |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `risk_premium` | `0.25` | Spread premium over the Merton expected loss that the market quotes carry. |
| `mtm_vol` | `0.02` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.35` | Long-only position cap per name. |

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
Leland Endogenous-Default-Barrier Credit Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.19%    +4.84%    0.867    1.067     -3.02%     -8.67%
benchmark (equal wt)       +2.07%    +3.30%    0.627    0.806     -1.58%     -5.81%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.239   yield +2.12 bps   vol +1.54 bps
vs benchmark          : alpha +1.69% p.a.   beta 1.222
model diagnostics     : EL_annual=0.0216337, PD_weighted=0.00399214, UL_annual=0.0530165, spread_carry=0.0641667
hit rate (positive yr): 91.3%
BENCHMARK_JSON {"alpha": 0.016862, "ann_vol": 0.048365, "ann_yield": 0.041928, "benchmark_ann_vol": 0.033, "benchmark_ann_yield": 0.020707, "benchmark_cvar95": -0.015811, "benchmark_sharpe": 0.6275, "beta": 1.2224, "cvar95": -0.030204, "family": "credit", "hit_rate": 0.9126, "index": 33, "max_drawdown": -0.086709, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.8669, "sharpe_uplift": 0.2394, "slug": "credit-33-leland-endogenous-default-barrier", "sortino": 1.0668, "title": "Leland Endogenous-Default-Barrier Credit Portfolio", "x_EL_annual": 0.021634, "x_PD_weighted": 0.003992, "x_UL_annual": 0.053017, "x_spread_carry": 0.064167}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.25%     4.80%    0.884
    11       4.24%     4.76%    0.891
    23       4.17%     4.87%    0.856
    41       4.15%     4.89%    0.847
    97       4.16%     4.86%    0.856
mean +/- sd      : 4.19% +/- 0.05%   Sharpe 0.867 +/- 0.019

[sensitivity] tax_rate sweep (n_paths=4000)
      tax_rate   ann yield   ann vol   Sharpe
             0      -7.30%    12.89%   -0.566
          0.15       0.77%     7.16%    0.108
          0.25       4.25%     4.80%    0.884
          0.35       6.09%     3.28%    1.858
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
4.19% with a Sharpe ratio of 0.87, against
2.07% and 0.63 for the benchmark — a
risk-adjusted uplift of +0.24 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`tax_rate`) to show how the yield/risk trade-off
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

The Leland barrier here is the fixed-coupon optimum: the coupon
schedule is given and equity holders choose when to stop servicing it. The
endogenous coupon choice of Leland-Toft (1996) — where the barrier also feeds
back into the optimal capital structure — is the natural extension. Coupons are
illustrative and are chosen so that barriers sit between 40% and 80% of firm
value.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
