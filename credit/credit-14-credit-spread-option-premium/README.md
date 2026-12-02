# Credit-Spread Option Premium Harvesting

**Model 14 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

A yield-enhancement model that sells calls on credit spreads across the
volatility skew. Each option is valued with the Black-76 formula on the spread
forward, the expected payoff is valued with the *physical* spread volatility,
and notional is allocated across the strikes where implied volatility most
exceeds the volatility that actually realises — the volatility risk premium.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Black-76 on the spread forward.** A European call on the credit spread with
strike $K$ and maturity $T$ is worth

$$
C(\sigma) = e^{-rT}\big[F\,\Phi(d_1) - K\,\Phi(d_2)\big], \qquad
d_{1,2} = \frac{\ln(F/K) \pm \tfrac12\sigma^2 T}{\sigma\sqrt T},
$$

with $F$ the forward spread and $\sigma$ the spread volatility. The seller
receives $C(\sigma_{\text{imp}})$ up front and pays $\max(S_T-K,0)$ at expiry,
where under the physical measure

$$
S_T = F\,e^{-\frac12\sigma_P^2T + \sigma_P\sqrt T\,Z}, \qquad Z\sim N(0,1),
\qquad
\mathbb E[\max(S_T-K,0)] = C(\sigma_P)\big|_{r=0}.
$$

**Expected edge per cycle.** Selling one option and holding it to expiry earns

$$
\mu = e^{-rT}C(\sigma_{\text{imp}}) - C(\sigma_P),
$$

which is positive exactly when the implied volatility sold exceeds the physical
volatility realised, net of the discounting of the premium. Each period of the
simulation is one full option cycle, so the reported yield is the annualised
return of a continuously rolled short-call programme.

**Allocation across the skew.** The payoff of option $i$ has spread elasticity
(dollar delta) $\Delta_i = F\,\Phi(d_{1,i})$, so the covariance of the payoffs
is driven by the common spread factor,

$$
\Sigma = \boldsymbol\Delta\,\boldsymbol\Delta^\top\,\sigma_P^2 T
+ \mathrm{diag}\big(\sigma_{\text{idio}}^2\,\boldsymbol\Delta^2\big),
$$

and notional is allocated by long-only mean-variance optimisation
$\max_{\mathbf w}\mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
subject to $\sum_i w_i = 1$ and $0 \le w_i \le w_{\max}$.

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
| `ppy` | `1` | Periods per year used for annualisation. |
| `T` | `5` | Number of simulated periods (horizon = `T / ppy` years). |
| `forward_spread` | `2.4` | Forward credit spread of the underlying, in percent. |
| `strikes` | `(2.0, 2.4, 2.8, 3.2)` | Strike of each sold call option, in percent. |
| `implied_vols` | `(0.72, 0.88, 1.02, 1.18)` | Implied volatility at which each strike is sold (the skew). |
| `physical_vol` | `0.45` | Volatility of the spread that actually realises. |
| `maturity_years` | `1.0` | Maturity of every option cycle, in years. |
| `risk_free` | `0.03` | Risk-free discount rate applied to the premium received. |
| `idio_vol` | `0.12` | Idiosyncratic volatility of each option's payoff. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.5` | Long-only position cap per strike. |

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
Credit-Spread Option Premium Harvesting  [credit]
scenarios: 10000   periods: 5   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.57%    +0.44%    1.298    2.545     -0.33%     -0.42%
benchmark (equal wt)       +0.42%    +0.57%    0.729    1.323     -0.56%     -0.61%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.569   yield +0.15 bps   vol -0.13 bps
vs benchmark          : alpha +0.22% p.a.   beta 0.848
model diagnostics     : expected_edge_weighted=0.00584157, expected_payoff_weighted=0.0024187, premium_weighted=0.00826028, vol_premium_weighted=0.65
hit rate (positive yr): 94.4%
BENCHMARK_JSON {"alpha": 0.002162, "ann_vol": 0.004394, "ann_yield": 0.005703, "benchmark_ann_vol": 0.005724, "benchmark_ann_yield": 0.004174, "benchmark_cvar95": -0.005613, "benchmark_sharpe": 0.7293, "beta": 0.8479, "cvar95": -0.003347, "family": "credit", "hit_rate": 0.9439, "index": 14, "max_drawdown": -0.004239, "n_paths": 10000, "n_periods": 5, "seed": 7, "sharpe": 1.2981, "sharpe_uplift": 0.5687, "slug": "credit-14-credit-spread-option-premium", "sortino": 2.5453, "title": "Credit-Spread Option Premium Harvesting", "x_expected_edge_weighted": 0.005842, "x_expected_payoff_weighted": 0.002419, "x_premium_weighted": 0.00826, "x_vol_premium_weighted": 0.65}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.57%     0.45%    1.274
    11       0.57%     0.43%    1.341
    23       0.57%     0.43%    1.321
    41       0.57%     0.44%    1.283
    97       0.56%     0.45%    1.259
mean +/- sd      : 0.57% +/- 0.00%   Sharpe 1.296 +/- 0.034

[sensitivity] physical_vol sweep (n_paths=4000)
  physical_vol   ann yield   ann vol   Sharpe
           0.3       0.69%     0.23%    3.026
          0.45       0.57%     0.45%    1.274
          0.65       0.38%     0.77%    0.491
           0.9       0.13%     1.22%    0.110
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
0.57% with a Sharpe ratio of 1.30, against
0.42% and 0.73 for the benchmark — a
risk-adjusted uplift of +0.57 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`physical_vol`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
