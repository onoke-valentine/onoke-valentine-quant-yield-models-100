# Merton Distance-to-Default Credit Portfolio

**Model 1 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices a corporate bond portfolio with the Merton (1974) structural model:
each obligor defaults when its asset value falls below the face value of debt
at horizon, so the probability of default is the negative of a standard normal
of the *distance to default*. Weights are then chosen by long-only
mean-variance optimisation on the default-risky bond returns, and the
risk-adjusted yield is benchmarked against an equal-weighted book.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Structural default.** Obligor $k$ has asset value $V_k$ following geometric
Brownian motion with drift $\mu$ and volatility $\sigma_k$, and debt of face
value $F_k = L_k V_k$ (leverage $L_k$). Over the calibration horizon
$\tau$ (one year) the distance to default is

$$
\mathrm{DD}_k \;=\; \frac{\ln(V_k/F_k) + (\mu - \tfrac{1}{2}\sigma_k^2)\,\tau}{\sigma_k\sqrt{\tau}}
\;=\; \frac{-\ln L_k + (\mu - \tfrac{1}{2}\sigma_k^2)\,\tau}{\sigma_k\sqrt{\tau}},
$$

and the annual probability of default is $P_k = \Phi(-\mathrm{DD}_k)$ where
$\Phi$ is the standard normal CDF. The annual probability is converted into the
per-period probability used by the monthly simulation through the implied
constant hazard $\lambda_k = -\ln(1-P_k)/\tau$,

$$
p_k \;=\; 1 - e^{-\lambda_k h}, \qquad h = 1/\text{ppy}, \qquad
\mathrm{DD}^{(h)}_k = \Phi^{-1}(1-p_k).
$$

Defaults are correlated through a one-factor Gaussian copula: the standardised
asset shock of obligor $k$ is $a_k = \sqrt{\rho}\,Z + \sqrt{1-\rho}\,\varepsilon_k$
and obligor $k$ defaults in a period when $a_k < -\mathrm{DD}^{(h)}_k$.

**Per-period return of obligor $k$.**

$$
X_k \;=\; s_k h \;+\; \eta_k \;-\; \mathrm{LGD}\,\mathbf{1}\{\text{default}_k\},
$$

i.e. credit-spread carry plus mark-to-market noise $\eta_k\sim N(0,\sigma_{\text{mtm}}^2 h)$
minus the loss given default.

**Portfolio optimisation.** With $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$ and
the one-factor covariance $\Sigma = \rho\,\mathbf{s}\mathbf{s}^{\top} + (1-\rho)\,\mathrm{diag}(\mathbf{s}^2) + \sigma_{\text{mtm}}^2 h\,I$,
where $s_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$, weights solve

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}\boldsymbol{\mu} - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP. $\gamma$ is the risk aversion; larger $\gamma$ spreads risk
more evenly. The reported yield is the annualised mean of
$r_t = \mathbf{w}^{\top}\mathbf{X}_t$ and the headline risk-adjusted yield is
its Sharpe ratio, compared with the equal-weighted benchmark
$\bar{\mathbf{w}} = \mathbf{1}/K$.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (e.g. 11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | Asset-return correlation of the one-factor copula. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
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
Merton Distance-to-Default Credit Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.02%    +6.81%    0.444    0.524     -5.58%    -13.21%
benchmark (equal wt)       +1.22%    +4.83%    0.252    0.314     -3.74%     -9.74%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.192   yield +1.81 bps   vol +1.98 bps
vs benchmark          : alpha +1.80% p.a.   beta 1.087
model diagnostics     : EL_annual=0.0352396, PD_annual_weighted=0.0748807, UL_annual=0.0683188, capital_999=0.162801, spread_carry=0.0677094
hit rate (positive yr): 80.8%
BENCHMARK_JSON {"alpha": 0.017998, "ann_vol": 0.068082, "ann_yield": 0.030242, "benchmark_ann_vol": 0.048279, "benchmark_ann_yield": 0.012169, "benchmark_cvar95": -0.037441, "benchmark_sharpe": 0.2521, "beta": 1.087, "cvar95": -0.055814, "family": "credit", "hit_rate": 0.8076, "index": 1, "max_drawdown": -0.132089, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4442, "sharpe_uplift": 0.1921, "slug": "credit-01-merton-distance-to-default", "sortino": 0.5237, "title": "Merton Distance-to-Default Credit Portfolio", "x_EL_annual": 0.03524, "x_PD_annual_weighted": 0.074881, "x_UL_annual": 0.068319, "x_capital_999": 0.162801, "x_spread_carry": 0.067709}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.00%     6.87%    0.437
    11       3.11%     6.80%    0.457
    23       3.07%     6.80%    0.451
    41       2.96%     6.87%    0.431
    97       3.09%     6.77%    0.456
mean +/- sd      : 3.04% +/- 0.06%   Sharpe 0.446 +/- 0.012

[sensitivity] correlation sweep (n_paths=4000)
   correlation   ann yield   ann vol   Sharpe
          0.05       3.10%     7.12%    0.436
          0.15       3.04%     6.91%    0.440
          0.25       2.94%     6.74%    0.436
          0.35       2.85%     6.55%    0.434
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
1.22% and 0.25 for the benchmark — a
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
