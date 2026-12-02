# Collateralised CVA with Margin Thresholds

**Model 19 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices counterparty credit risk *after* collateral: exposure above a
threshold is collateralised, leaving only the threshold plus the volatility
driven by the margin period of risk exposed. The model shows how the collateral
terms (threshold, minimum transfer amount, margin period of risk) cut the CVA
charge and how the freed-up risk budget is re-allocated across counterparties.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Collateralised exposure.** Under the credit support annex the counterparty
posts collateral whenever the exposure exceeds the threshold $H_k$, so the
unsecured part of the exposure is $\min(EE_k(t), H_k)$. Margin is not posted
continuously: over the margin period of risk $\mathit{MPR}$ the exposure can move
by $\sigma_k\sqrt{\mathit{MPR}}$, the gap risk that collateral cannot cover. The
exposure that survives collateralisation is therefore

$$
E_k^{\text{coll}}(t) = \min\Big(\min\big(EE_k(t), H_k\big) + \underbrace{\sigma_k\sqrt{\mathit{MPR}}}_{\text{gap risk}},\ EE_k(t)\Big),
$$

where the outer cap makes sure that collateralising a contract can never
increase the exposure. A tighter threshold or a shorter margin period both
reduce the charge.

**Collateralised CVA.**

$$
\mathrm{CVA}^{\text{coll}}_k = \delta \int_0^T E_k^{\text{coll}}(t)\,dQ_k(t),
\qquad
\text{benefit} = \mathrm{CVA}_k - \mathrm{CVA}^{\text{coll}}_k \ge 0 .
$$

**Allocation.** The contract pays its fee while the counterparty is alive,
$y_k D_k$ with $D_k = (1-e^{-\lambda_k T})/(\lambda_k T)$, so the collateral-adjusted
net yield is $y_k D_k - \mathrm{CVA}^{\text{coll}}_k/T$ and the book is allocated
by long-only mean-variance on it. The model reports the collateral benefit per
counterparty — the reduction in the credit charge obtained by tightening the
credit support annex — and the simulation realises the losses on the
collateralised exposure, so the expected simulated loss equals the charge.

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
| `horizon` | `1.0` | Maturity of the counterparty contracts, in years; the expected exposure is integrated over this horizon. |
| `counterparty_spreads` | `(3.2, 1.45, 6.8, 2.1, 9.4, 0.95, 4.6, 1.8)` | CDS spread of each counterparty, in percent. |
| `exposure_vols` | `(0.18, 0.11, 0.25, 0.15, 0.32, 0.07, 0.21, 0.13)` | Annual volatility of the derivative exposure of each counterparty. |
| `contract_yields` | `(1.85, 1.05, 3.4, 1.4, 4.1, 0.7, 2.3, 1.2)` | Annual fee/carry earned on each counterparty's contract, in percent. |
| `cva_lgd` | `0.6` | Loss given default of the bank on counterparty exposure. |
| `correlation` | `0.2` | One-factor correlation of counterparty defaults. |
| `mtm_vol` | `0.01` | Annual volatility of residual mark-to-market noise. |
| `risk_aversion` | `10.0` | Mean-variance risk aversion. |
| `max_weight` | `0.3` | Long-only position cap per counterparty. |
| `threshold` | `(0.1, 0.05, 0.25, 0.08, 0.35, 0.02, 0.18, 0.06)` | Collateral threshold of each counterparty (uncollateralised exposure allowed). |
| `margin_period_risk` | `0.0833` | Margin period of risk, in years (2 weeks = 0.0833). |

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
Collateralised CVA with Margin Thresholds  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.08%    +1.24%    0.870    1.319     -0.60%     -1.92%
benchmark (equal wt)       +0.91%    +1.56%    0.581    0.754     -0.87%     -2.97%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.289   yield +0.17 bps   vol -0.33 bps
vs benchmark          : alpha +0.59% p.a.   beta 0.536
model diagnostics     : CVA_collateralised=0.0164698, CVA_uncollateralised=0.0287023, collateral_benefit=0.0122325
hit rate (positive yr): 91.6%
BENCHMARK_JSON {"alpha": 0.005858, "ann_vol": 0.012356, "ann_yield": 0.010756, "benchmark_ann_vol": 0.01564, "benchmark_ann_yield": 0.009092, "benchmark_cvar95": -0.008691, "benchmark_sharpe": 0.5813, "beta": 0.5357, "cvar95": -0.005999, "family": "credit", "hit_rate": 0.9164, "index": 19, "max_drawdown": -0.01915, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.8705, "sharpe_uplift": 0.2891, "slug": "credit-19-collateralised-cva-margin", "sortino": 1.3193, "title": "Collateralised CVA with Margin Thresholds", "x_CVA_collateralised": 0.01647, "x_CVA_uncollateralised": 0.028702, "x_collateral_benefit": 0.012232}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.06%     1.25%    0.853
    11       1.07%     1.23%    0.865
    23       1.06%     1.24%    0.855
    41       1.05%     1.25%    0.841
    97       1.09%     1.23%    0.883
mean +/- sd      : 1.06% +/- 0.01%   Sharpe 0.859 +/- 0.016

[sensitivity] margin_period_risk sweep (n_paths=4000)
margin_period_risk   ann yield   ann vol   Sharpe
        0.0417       1.10%     1.23%    0.892
        0.0833       1.06%     1.25%    0.853
        0.1667       1.02%     1.27%    0.800
        0.3333       0.97%     1.33%    0.726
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
1.08% with a Sharpe ratio of 0.87, against
0.91% and 0.58 for the benchmark — a
risk-adjusted uplift of +0.29 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`margin_period_risk`) to show how the yield/risk trade-off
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
