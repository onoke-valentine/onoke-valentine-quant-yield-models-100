# Signal-Filtered Mean-Variance Rebalancing

**Model 71 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

A monthly-rebalanced mean-variance book whose expected-return forecasts are the long-run capital-market assumptions tilted by an observable predictor of a persistent, latent drift in each asset's expected return.  The equal-weighted benchmark cannot react to the predictor; the model can, and the Sharpe uplift grows with the predictor's signal-to-noise ratio.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

Each asset's annual expected return is $\mu_k + x_{t,k}$ where the latent deviation follows
the stationary AR(1)

$$ x_{t} = \phi\, x_{t-1} + \sqrt{1-\phi^{2}}\;\sigma_x\,\varepsilon_t, \qquad \varepsilon_t \sim N(0, I_K), $$

so that $x_t$ has cross-sectional standard deviation $\sigma_x$ and autocorrelation $\phi$.
Before period $t$'s shock is realised the model observes the predictor

$$ s_t = x_t + \frac{\sigma_x}{\mathrm{snr}}\,\eta_t, \qquad \eta_t \sim N(0, I_K), $$

and forms the forecast $\hat\mu_t = \mu + s_t$.  With $h = 1/\text{ppy}$ and the known
one-factor covariance $\Sigma$, the book is re-solved every period,

$$ w_t = \arg\max_{w}\; h\,w^{\top}\hat\mu_t - \frac{\gamma}{2}\,h\,w^{\top}\Sigma w
\quad\text{s.t.}\quad \mathbf{1}^{\top}w = 1,\ 0 \le w_k \le c, $$

using the accelerated projected-gradient method on all scenario rows at once.  The
realised return is $r_{t} = \sum_k w_{t,k}\big(h(\mu_k + x_{t,k}) + \varepsilon_{t,k}\big)$,
and the benchmark is the equal-weighted book on the *same* $x_t$ and shocks.  Because the
predictor error is independent of the realised shock, the model's edge is a pure
forecasting edge: the larger $\mathrm{snr}$, the closer $w_t$ is to the book that would
have been optimal with $x_t$ known.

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
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor: higher = the model sees the latent drift more clearly. |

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
Signal-Filtered Mean-Variance Rebalancing  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.18%    +8.94%    0.915    1.647     -3.14%     -9.19%
benchmark (equal wt)       +6.30%   +11.17%    0.564    0.932     -7.27%    -13.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.350   yield +1.88 bps   vol -2.23 bps
vs benchmark          : alpha +3.41% p.a.   beta 0.725
model diagnostics     : active_share=1.25, expected_return=0.0560899, sharpe_uplift=0.350413
hit rate (positive yr): 93.6%
BENCHMARK_JSON {"alpha": 0.034099, "ann_vol": 0.089416, "ann_yield": 0.081794, "benchmark_ann_vol": 0.111679, "benchmark_ann_yield": 0.063025, "benchmark_cvar95": -0.072746, "benchmark_sharpe": 0.5643, "beta": 0.7253, "cvar95": -0.031369, "family": "portfolio", "hit_rate": 0.936, "index": 71, "max_drawdown": -0.091857, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.9148, "sharpe_uplift": 0.3504, "slug": "portfolio-71-signal-filtered-mean-variance-rebalancing", "sortino": 1.6469, "title": "Signal-Filtered Mean-Variance Rebalancing", "x_active_share": 1.25, "x_expected_return": 0.05609, "x_sharpe_uplift": 0.350413}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.09%     8.98%    0.901
    11       8.16%     8.94%    0.913
    23       8.08%     8.94%    0.904
    41       8.18%     8.96%    0.913
    97       8.23%     8.95%    0.919
mean +/- sd      : 8.15% +/- 0.06%   Sharpe 0.910 +/- 0.007

[sensitivity] signal_snr sweep (n_paths=4000)
    signal_snr   ann yield   ann vol   Sharpe
           0.5       7.17%    10.06%    0.713
             1       7.78%     9.26%    0.840
           1.5       8.09%     8.98%    0.901
             2       8.24%     8.85%    0.931
             3       8.38%     8.74%    0.958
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
8.18% with a Sharpe ratio of 0.91, against
6.30% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.35 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`signal_snr`) to show how the yield/risk trade-off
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

The predictor is deliberately abstract (it could be a valuation ratio, a carry measure or a nowcast); what matters is that it carries information about a slow drift the benchmark ignores.  With no estimation error in the covariance, the edge is entirely the forecasting edge, which is why it is monotone in the signal-to-noise ratio.  Extensions: estimating Sigma as well, adding transaction costs, and letting the drift be correlated across assets.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
