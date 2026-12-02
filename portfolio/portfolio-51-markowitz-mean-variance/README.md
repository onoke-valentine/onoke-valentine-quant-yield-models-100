# Markowitz Mean-Variance Allocation

**Model 51 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Allocates across eight asset classes with the Markowitz (1952)
mean-variance rule: expected returns and the one-factor covariance of the
universe are annualised, and long-only weights maximise expected return minus
a risk-aversion penalty on portfolio variance, subject to a per-asset cap.
The resulting risk-adjusted yield is benchmarked against the equal-weighted
naive book on the same simulated scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Per-period moments.**  With annual expected returns $\boldsymbol{\mu}$ and
the one-factor covariance
$\Sigma = \boldsymbol{\beta}\boldsymbol{\beta}^{\top}\sigma_f^2 + \mathrm{diag}(\mathbf{d})$
(where $\beta_k$ loads asset $k$ on the common market factor of volatility
$\sigma_f$ and $d_k$ is its idiosyncratic variance), the monthly moments used
by the optimiser are $\boldsymbol{\mu}_h = h\,\boldsymbol{\mu}$ and
$\Sigma_h = h\,\Sigma$ with $h = 1/\text{ppy}$.

**Allocation rule.**  Weights solve the long-only quadratic programme

$$
\max_{\mathbf{w}}\; \mathbf{w}^{\top}\boldsymbol{\mu}_h
   - \frac{\gamma}{2}\,\mathbf{w}^{\top}\Sigma_h\mathbf{w}
\quad\text{s.t.}\quad \sum_k w_k = 1,\;\; 0 \le w_k \le w_{\max},
$$

solved with SLSQP.  $\gamma$ is the risk aversion: $\gamma \to 0$ concentrates
in the highest-$\mu$ assets, larger $\gamma$ spreads risk towards the
minimum-variance book.

**Risk-adjusted yield.**  The model holds $\mathbf{w}$ for the whole horizon;
its period return is $r_t = \mathbf{w}^{\top}\mathbf{R}_t$ where
$\mathbf{R}_t$ is the vector of asset returns in period $t$, and the reported
Sharpe ratio of the annualised yield is compared with the equal-weight
benchmark $\bar{\mathbf{w}} = \mathbf{1}/K$ simulated on identical shocks.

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
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset class. |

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
Markowitz Mean-Variance Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +7.33%   +11.80%    0.621    1.035     -4.03%    -16.63%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.063   yield +1.09 bps   vol +0.60 bps
vs benchmark          : alpha +1.09% p.a.   beta 0.998
model diagnostics     : active_share=1, expected_return=0.0760631, portfolio_vol=0.118582, utility=0.0479395
hit rate (positive yr): 90.6%
BENCHMARK_JSON {"alpha": 0.010895, "ann_vol": 0.118044, "ann_yield": 0.073332, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.9981, "cvar95": -0.04027, "family": "portfolio", "hit_rate": 0.9057, "index": 51, "max_drawdown": -0.166264, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6212, "sharpe_uplift": 0.0635, "slug": "portfolio-51-markowitz-mean-variance", "sortino": 1.0349, "title": "Markowitz Mean-Variance Allocation", "x_active_share": 1.0, "x_expected_return": 0.076063, "x_portfolio_vol": 0.118582, "x_utility": 0.04794}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       7.29%    11.80%    0.618
    11       7.19%    11.81%    0.609
    23       7.24%    11.80%    0.614
    41       7.13%    11.81%    0.604
    97       7.36%    11.80%    0.624
mean +/- sd      : 7.24% +/- 0.09%   Sharpe 0.614 +/- 0.008

[sensitivity] risk_aversion sweep (n_paths=4000)
 risk_aversion   ann yield   ann vol   Sharpe
             1       9.05%    16.80%    0.539
             2       9.05%    16.80%    0.539
             4       7.29%    11.80%    0.618
             8       5.06%     6.87%    0.737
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
7.33% with a Sharpe ratio of 0.62, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.06 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_aversion`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `7` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
