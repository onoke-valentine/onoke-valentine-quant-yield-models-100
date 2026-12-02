# KMV Expected-Default-Frequency RAROC Portfolio

**Model 2 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Uses the KMV/Moody's mapping from distance to default to an *empirical*
expected default frequency (EDF) instead of the theoretical Merton probability,
then sizes positions by risk-adjusted return on capital: each obligor is held
in proportion to the spread it earns above its expected loss, per unit of
unexpected loss. Economic capital is the 99.9% Vasicek-style tail of the loss
distribution.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**KMV empirical EDF.** The theoretical Merton default probability
$\Phi(-\mathrm{DD})$ systematically overstates investment-grade default
experience, so KMV maps the distance to default through a calibrated curve

$$
\mathrm{EDF}_k \;=\; \exp\!\left(-c_0 - c_1\,\mathrm{DD}_k\right), \qquad
\mathrm{DD}_k = \frac{-\ln L_k + (\mu-\tfrac12\sigma_k^2)h}{\sigma_k\sqrt{h}},
$$

clipped to $[0,1]$. Expected and unexpected loss per unit of exposure are

$$
\mathrm{EL}_k = \mathrm{EDF}_k\cdot \mathrm{LGD}, \qquad
\mathrm{UL}_k = \mathrm{LGD}\sqrt{\mathrm{EDF}_k(1-\mathrm{EDF}_k)} .
$$

**Economic capital and RAROC.** With one-factor correlation $\rho$ the
99.9% quantile of the standardised portfolio loss is

$$
q_{99.9} = \Phi\!\left(\frac{\Phi^{-1}(\bar p) + \sqrt{\rho}\,\Phi^{-1}(0.999)}{\sqrt{1-\rho}}\right),
\qquad \mathrm{EC} = \mathrm{LGD}\,(q_{99.9} - \bar p),
$$

and the risk-adjusted return on capital of the book is

$$
\mathrm{RAROC} \;=\; \frac{\text{spread income} - \mathrm{EL}}{\mathrm{EC}} .
$$

**Allocation.** Weights solve the long-only mean-variance problem with the
EDF-based moments, $\max_{\mathbf w} \mathbf w^\top\boldsymbol\mu - \tfrac{\gamma}{2}\mathbf w^\top\Sigma\mathbf w$
with $\mu_k = s_k h - \mathrm{EL}_k$ and $\Sigma$ the one-factor covariance of
$\mathrm{UL}$. The reported RAROC, EL and economic capital appear in the
benchmark diagnostics.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent. |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `edf_c0` | `1.4` | Intercept of the KMV EDF curve EDF = exp(-c0 - c1*DD). |
| `edf_c1` | `1.1` | Slope of the KMV EDF curve. |
| `correlation` | `0.15` | One-factor default correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion. |
| `max_weight` | `0.35` | Long-only position cap per obligor. |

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
KMV Expected-Default-Frequency RAROC Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.71%    +6.76%    0.844    1.038     -3.46%    -12.01%
benchmark (equal wt)       +2.28%    +4.26%    0.536    0.719     -2.09%     -7.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.308   yield +3.42 bps   vol +2.50 bps
vs benchmark          : alpha +2.86% p.a.   beta 1.260
model diagnostics     : EC_999=0.138008, EDF_weighted=0.0678986, EL_annual=0.0305544, RAROC=0.42879
hit rate (positive yr): 92.1%
BENCHMARK_JSON {"alpha": 0.02859, "ann_vol": 0.067627, "ann_yield": 0.057058, "benchmark_ann_vol": 0.042648, "benchmark_ann_yield": 0.022847, "benchmark_cvar95": -0.020903, "benchmark_sharpe": 0.5357, "beta": 1.2605, "cvar95": -0.034587, "family": "credit", "hit_rate": 0.9212, "index": 2, "max_drawdown": -0.120087, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.8437, "sharpe_uplift": 0.308, "slug": "credit-02-kmv-expected-loss-raroc", "sortino": 1.0379, "title": "KMV Expected-Default-Frequency RAROC Portfolio", "x_EC_999": 0.138008, "x_EDF_weighted": 0.067899, "x_EL_annual": 0.030554, "x_RAROC": 0.42879}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.64%     6.86%    0.823
    11       5.75%     6.76%    0.849
    23       5.72%     6.77%    0.845
    41       5.72%     6.75%    0.847
    97       5.71%     6.75%    0.845
mean +/- sd      : 5.71% +/- 0.04%   Sharpe 0.842 +/- 0.011

[sensitivity] edf_c1 sweep (n_paths=4000)
        edf_c1   ann yield   ann vol   Sharpe
           0.8       3.99%     7.73%    0.516
           1.1       5.64%     6.86%    0.823
           1.4       6.72%     5.88%    1.142
           1.7       7.46%     5.13%    1.455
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
5.71% with a Sharpe ratio of 0.84, against
2.28% and 0.54 for the benchmark — a
risk-adjusted uplift of +0.31 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`edf_c1`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
