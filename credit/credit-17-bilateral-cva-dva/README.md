# Bilateral CVA / DVA Counterparty Portfolio

**Model 17 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Extends the unilateral CVA model to a bilateral valuation: the bank
charges its counterparties for *their* default risk (CVA) and credits its own
default risk (DVA), so the net funding benefit of each contract is
CVA − DVA. Allocation then maximises fee income net of the bilateral adjustment.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Bilateral adjustment.** The bilateral credit valuation adjustment of a contract
with counterparty $k$ is

$$
\mathrm{BCVA}_k = \underbrace{\delta_c \int_0^T EE_k(t)\,dQ_k(t)}_{\mathrm{CVA}_k}
- \underbrace{\delta_b \int_0^T NEE_k(t)\,dQ_b(t)}_{\mathrm{DVA}_k},
$$

where $Q_b$ is the *bank's own* survival probability, $\delta_b$ the bank's loss
given default and $NEE_k(t)$ the negative expected exposure — the amount the
counterparty would lose if the bank defaulted. With a symmetric exposure profile
$NEE_k(t) = \kappa\, EE_k(t)$ for an exposure skew $\kappa$.

**Own default intensity.** $Q_b(t) = e^{-\lambda_b t}$ with $\lambda_b$ implied
by the bank's own CDS spread through the same recovery-of-par relation.

**First-to-default netting.** Each leg is only due if the other party is still
alive when the default happens, so with $Q_k$ the counterparty's and $Q_b$ the
bank's survival probability,

$$
\mathrm{CVA}_k = \delta_c \sum_j EE_k(t_j)\,Q_b(t_{j-1})\,[Q_k(t_{j-1}) - Q_k(t_j)],
\qquad
\mathrm{DVA}_k = \kappa\,\delta_b \sum_j EE_k(t_j)\,Q_k(t_{j-1})\,[Q_b(t_{j-1}) - Q_b(t_j)] .
$$

**Net yield and allocation.** The contract earns its fee only while both
parties are alive, $y_k D^{\text{joint}}_k$ with
$D^{\text{joint}}_k = (1 - e^{-(\lambda_k+\lambda_b)T})/((\lambda_k+\lambda_b)T)$,
so its net yield is $y_k D^{\text{joint}}_k - (\mathrm{CVA}_k - \mathrm{DVA}_k)/T$
and the book is allocated by long-only mean-variance on that quantity. The
simulation draws the counterparty default times from the one-factor copula and
the bank's own default time independently, and realises the fee, the loss and
the DVA gain exactly as defined above.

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
| `own_spread` | `1.1` | CDS spread of the bank itself, in percent (drives the DVA). |
| `own_lgd` | `0.55` | Loss given default of the bank, as seen by its counterparties. |
| `exposure_skew` | `0.85` | Negative expected exposure as a fraction of the positive exposure. |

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
Bilateral CVA / DVA Counterparty Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.89%    +1.54%    0.576    0.974     -0.89%     -2.25%
benchmark (equal wt)       +0.80%    +2.15%    0.370    0.523     -1.39%     -3.92%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.206   yield +0.09 bps   vol -0.61 bps
vs benchmark          : alpha +0.45% p.a.   beta 0.540
model diagnostics     : BCVA_weighted=0.00769342, CVA_weighted=0.0152756, DVA_weighted=0.00758221
hit rate (positive yr): 86.8%
BENCHMARK_JSON {"alpha": 0.004543, "ann_vol": 0.015365, "ann_yield": 0.008853, "benchmark_ann_vol": 0.02149, "benchmark_ann_yield": 0.00795, "benchmark_cvar95": -0.013856, "benchmark_sharpe": 0.3699, "beta": 0.54, "cvar95": -0.008914, "family": "credit", "hit_rate": 0.8676, "index": 17, "max_drawdown": -0.02249, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5762, "sharpe_uplift": 0.2062, "slug": "credit-17-bilateral-cva-dva", "sortino": 0.9736, "title": "Bilateral CVA / DVA Counterparty Portfolio", "x_BCVA_weighted": 0.007693, "x_CVA_weighted": 0.015276, "x_DVA_weighted": 0.007582}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.89%     1.54%    0.573
    11       0.88%     1.54%    0.571
    23       0.86%     1.54%    0.556
    41       0.86%     1.55%    0.558
    97       0.90%     1.55%    0.581
mean +/- sd      : 0.88% +/- 0.02%   Sharpe 0.568 +/- 0.011

[sensitivity] own_spread sweep (n_paths=4000)
    own_spread   ann yield   ann vol   Sharpe
           0.4       0.80%     1.37%    0.588
           1.1       0.89%     1.54%    0.573
           2.5       1.07%     1.94%    0.551
             5       1.29%     2.43%    0.534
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
0.89% with a Sharpe ratio of 0.58, against
0.80% and 0.37 for the benchmark — a
risk-adjusted uplift of +0.21 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`own_spread`) to show how the yield/risk trade-off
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
