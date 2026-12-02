# Option-Based Portfolio Insurance (OBPI)

**Model 84 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Replicates a protective put on the risky signal book with the Black-Scholes delta: the exposure is the call delta on the book's wealth with the floor as strike and a rolling horizon, and the balance sits in cash.  Unlike CPPI's fixed multiplier, the OBPI exposure depends on moneyness, volatility and time to maturity, so the insurance tightens as the horizon approaches and when volatility rises.  The model needs scipy's normal CDF and reports drawdowns alongside the Sharpe ratio.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Let $W_t$ be wealth, $F = \alpha P_t$ the floor and $\tau$ the time to the insurance horizon.  The "
"insured payoff at the horizon is $\max(S_T, F) = F + \max(S_T - F, 0)$, i.e. a bond paying $F$ plus a "
"call on the risky value struck at $F$.  Black-Scholes replication holds $N(d_1)$ units of the risky "
"asset per unit of insured wealth, with

$$ d_1 = \frac{\ln(W_t/F) + \tfrac12 \sigma^2 \tau}{\sigma \sqrt{\tau}}, \qquad
e_t = N(d_1) \in (0, 1), \qquad w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}} , $$

where $\sigma$ is the ex-ante volatility of the risky book.  The exposure is increasing in moneyness "
"$W_t/F$ and, for an at-the-money or out-of-the-money position, increasing in $\sigma\sqrt{\tau}$; "
"as $\tau \to 0$ the delta tends to the indicator $\{W_t > F\}$, so the rule converges to CPPI with a "
"very large multiplier near the horizon.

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
| `n_paths` | `2000` | Number of Monte-Carlo scenarios. |
| `seed` | `7` | Random seed of the base case (results are reproducible). |
| `ppy` | `12` | Periods per year used for annualisation. |
| `T` | `36` | Number of simulated periods (horizon = `T / ppy` years). |
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `cost_bps` | `5.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |
| `protection_level` | `0.9` | Fraction of the running peak wealth guaranteed at the end of the insurance horizon (the strike). |
| `insurance_horizon` | `1.0` | Time to maturity of the implicit protective option, in years. |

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
Option-Based Portfolio Insurance (OBPI)  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.97%    +7.88%    0.885    1.569     -3.24%     -8.07%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.320   yield +0.67 bps   vol -3.29 bps
vs benchmark          : alpha +2.82% p.a.   beta 0.630
model diagnostics     : active_share=0.400674, annual_turnover=3.94982, avg_exposure=0.869993, expected_return=0.0485904, max_drawdown_mean=0.0807314, mean_drawdown=0.027353, sharpe_uplift=0.320291
hit rate (positive yr): 89.7%
BENCHMARK_JSON {"alpha": 0.028216, "ann_vol": 0.078797, "ann_yield": 0.069706, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.6298, "cvar95": -0.032365, "family": "portfolio", "hit_rate": 0.897, "index": 84, "max_drawdown": -0.080731, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.8846, "sharpe_uplift": 0.3203, "slug": "portfolio-84-option-based-portfolio-insurance", "sortino": 1.569, "title": "Option-Based Portfolio Insurance (OBPI)", "x_active_share": 0.400674, "x_annual_turnover": 3.949816, "x_avg_exposure": 0.869993, "x_expected_return": 0.04859, "x_max_drawdown_mean": 0.080731, "x_mean_drawdown": 0.027353, "x_sharpe_uplift": 0.320291}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       6.97%     7.88%    0.885
    11       6.89%     7.76%    0.888
    23       6.90%     7.83%    0.881
    41       6.75%     7.84%    0.862
    97       6.96%     7.74%    0.900
mean +/- sd      : 6.90% +/- 0.09%   Sharpe 0.883 +/- 0.014

[sensitivity] protection_level sweep (n_paths=2000)
protection_level   ann yield   ann vol   Sharpe
           0.7       7.85%     8.97%    0.874
           0.8       7.76%     8.87%    0.875
           0.9       6.78%     7.82%    0.867
          0.95       5.30%     6.22%    0.851
             1       3.10%     3.72%    0.832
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
6.97% with a Sharpe ratio of 0.88, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.32 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`protection_level`) to show how the yield/risk trade-off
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

OBPI is the *option-replicating* answer to portfolio insurance; CPPI is its stop-loss cousin.  Here the delta is computed with the ex-ante volatility of the risky book under the one-factor model; in practice one would use an implied volatility surface and a true exchange-traded put.  The model's drawdown statistics are the quantity to compare with CPPI's, not only the Sharpe ratio.  Extensions: a stochastic volatility delta, a ratcheting strike, and a multi-period horizon with early exercise.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
