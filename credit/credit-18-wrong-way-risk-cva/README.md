# Wrong-Way-Risk CVA Portfolio

**Model 18 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Charges CVA under *wrong-way risk*: the exposure of each contract is driven
by the same factor that drives the counterparty's default probability, so
exposure is largest exactly when the counterparty is most likely to fail.
The model quantifies how much WWR adds to the CVA charge relative to the
independent-exposure case and re-optimises the book accordingly.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Wrong-way risk.** A single standard normal factor $Z$ drives both the exposure
and the default trigger of every counterparty,

$$
E_k(t \mid Z) = EE_k(t)\,e^{\beta Z - \frac12\beta^2},
\qquad
\tau_k \le t \;\Leftrightarrow\; \beta Z + \sqrt{1-\beta^2}\,\epsilon_k \;\ge\; \Phi^{-1}\big(1 - Q_k(t)\big),
$$

so that a large positive $Z$ raises the exposure and brings the default forward
with elasticity $\beta > 0$. Marginally $x_k = \beta Z + \sqrt{1-\beta^2}\,\epsilon_k$
is standard normal, so every counterparty keeps its own default distribution
$Q_k(t) = e^{-\lambda_k t}$; conditional on $Z$ the survival probability is

$$
Q_k(t \mid Z) = \Phi\!\left(\frac{\Phi^{-1}(1 - Q_k(t)) - \beta Z}{\sqrt{1-\beta^2}}\right),
$$

and the wrong-way CVA is

$$
\mathrm{CVA}^{\mathrm{WWR}}_k
= \delta\,\mathbb E_Z\Big[\sum_j \min\big(E_k(t_j \mid Z), 1\big)\,\big(Q_k(t_{j-1} \mid Z) - Q_k(t_j \mid Z)\big)\Big]
\;\ge\; \mathrm{CVA}^{\text{ind}}_k ,
$$

the inequality being the mathematical statement of wrong-way risk: exposure and
default probability are comonotone in $Z$, so the product of two positively
dependent quantities exceeds the product of their means (up to the notional cap).

**Quantification.** The model reports both charges and their ratio; the excess
$\mathrm{CVA}^{\mathrm{WWR}} - \mathrm{CVA}^{\text{ind}}$ is the wrong-way-risk
add-on that the allocation has to pay for.

**Allocation.** The contract pays its fee while the counterparty is alive,
$y_k D_k$ with $D_k = (1-e^{-\lambda_k T})/(\lambda_k T)$, so the WWR-adjusted
net yield is $y_k D_k - \mathrm{CVA}^{\mathrm{WWR}}_k/T$ and the book is
allocated by long-only mean-variance on $\mu_k$ built from it, with the
counterparty default covariance inflated by the wrong-way multiplier
$m_k = \mathrm{CVA}^{\mathrm{WWR}}_k / \mathrm{CVA}^{\text{ind}}_k$. The
simulation draws $Z$, the default times and the exposure at default exactly as
defined above, so the expected simulated loss equals the WWR CVA.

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
| `wwr_beta` | `0.65` | Elasticity of both exposure and default intensity to the common factor. |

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
Wrong-Way-Risk CVA Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.86%    +1.08%    0.799    1.304     -0.38%     -1.58%
benchmark (equal wt)       +0.98%    +1.56%    0.628    0.833     -0.91%     -2.92%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.171   yield -0.12 bps   vol -0.48 bps
vs benchmark          : alpha +0.47% p.a.   beta 0.396
model diagnostics     : CVA_independent_weighted=0.0128189, CVA_wwr_weighted=0.0218714, wwr_addon_weighted=0.00905254
hit rate (positive yr): 93.4%
BENCHMARK_JSON {"alpha": 0.004721, "ann_vol": 0.010787, "ann_yield": 0.008615, "benchmark_ann_vol": 0.015599, "benchmark_ann_yield": 0.009795, "benchmark_cvar95": -0.009052, "benchmark_sharpe": 0.6279, "beta": 0.3962, "cvar95": -0.003808, "family": "credit", "hit_rate": 0.9337, "index": 18, "max_drawdown": -0.015808, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7986, "sharpe_uplift": 0.1707, "slug": "credit-18-wrong-way-risk-cva", "sortino": 1.3038, "title": "Wrong-Way-Risk CVA Portfolio", "x_CVA_independent_weighted": 0.012819, "x_CVA_wwr_weighted": 0.021871, "x_wwr_addon_weighted": 0.009053}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.86%     1.08%    0.798
    11       0.85%     1.07%    0.789
    23       0.86%     1.08%    0.798
    41       0.84%     1.08%    0.783
    97       0.87%     1.07%    0.807
mean +/- sd      : 0.86% +/- 0.01%   Sharpe 0.795 +/- 0.009

[sensitivity] wwr_beta sweep (n_paths=4000)
      wwr_beta   ann yield   ann vol   Sharpe
             0       0.75%     1.25%    0.600
          0.35       0.78%     1.17%    0.662
          0.65       0.86%     1.08%    0.798
             1       0.98%     1.00%    0.971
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
0.86% with a Sharpe ratio of 0.80, against
0.98% and 0.63 for the benchmark — a
risk-adjusted uplift of +0.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`wwr_beta`) to show how the yield/risk trade-off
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
