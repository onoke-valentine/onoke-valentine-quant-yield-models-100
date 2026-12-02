# Black-Litterman Portfolio with Explicit Views

**Model 61 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

The full Black-Litterman model with two absolute views — EM
equity outperforms its equilibrium return by two points, commodities
underperform by one and a half — whose confidence is encoded in the
Omega matrix.  Expected returns are the precision-weighted posterior between
the equilibrium prior and the views, and long-only mean-variance weights on
that posterior are benchmarked against the equal-weighted naive book on the
same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Views.**  With prior $\boldsymbol{\pi} = \gamma\Sigma\mathbf{w}_{\mathrm{eq}}$
and view matrix $P$ (one row per view), the views state
$P\boldsymbol{\mu} = \mathbf{q} + \boldsymbol{\varepsilon}$,
$\boldsymbol{\varepsilon} \sim N(0, \Omega)$, with the Idzorek-style
confidence $\Omega = \tau\,\mathrm{diag}(P\Sigma P^{\top})$.

**Posterior.**  The Black-Litterman posterior expected returns are

$$
\boldsymbol{\mu}_{\mathrm{BL}}
 = \boldsymbol{\pi}
   + \tau\Sigma P^{\top}\big(P\,\tau\Sigma\,P^{\top} + \Omega\big)^{-1}
     \big(\mathbf{q} - P\boldsymbol{\pi}\big),
$$

a precision-weighted compromise: confident views move the posterior a long
way, diffuse views barely dent the prior.

**Allocation.**  Long-only mean-variance on the per-period posterior
moments $(h\,\boldsymbol{\mu}_{\mathrm{BL}},\, h\Sigma)$ under the shared
risk aversion and position caps, held over the horizon and compared with the
equal-weight benchmark on identical simulated shocks.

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
| `risk_aversion` | `4.0` | Risk aversion used in the reverse optimisation and the allocation. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `tau` | `0.05` | Black-Litterman scaling of the prior covariance. |
| `view_edge_em` | `0.02` | Absolute view: EM equity beats its equilibrium return by this annual amount. |
| `view_edge_cmd` | `-0.015` | Absolute view: commodities lag their equilibrium return by this annual amount. |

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
Black-Litterman Portfolio with Explicit Views  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.83%   +10.89%    0.536    0.873     -4.38%    -16.19%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe -0.022   yield -0.42 bps   vol -0.32 bps
vs benchmark          : alpha -0.18% p.a.   beta 0.963
model diagnostics     : active_share=0.310771, expected_return=0.061345, portfolio_vol=0.10928, posterior_dispersion=0.0283493
hit rate (positive yr): 87.3%
BENCHMARK_JSON {"alpha": -0.001791, "ann_vol": 0.10885, "ann_yield": 0.058309, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.9631, "cvar95": -0.043845, "family": "portfolio", "hit_rate": 0.8732, "index": 61, "max_drawdown": -0.161939, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5357, "sharpe_uplift": -0.022, "slug": "portfolio-61-black-litterman-explicit-views", "sortino": 0.8733, "title": "Black-Litterman Portfolio with Explicit Views", "x_active_share": 0.310771, "x_expected_return": 0.061345, "x_portfolio_vol": 0.10928, "x_posterior_dispersion": 0.028349}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.85%    10.87%    0.538
    11       5.71%    10.88%    0.525
    23       5.74%    10.87%    0.528
    41       5.68%    10.89%    0.522
    97       5.93%    10.89%    0.544
mean +/- sd      : 5.78% +/- 0.10%   Sharpe 0.532 +/- 0.009

[sensitivity] tau sweep (n_paths=4000)
           tau   ann yield   ann vol   Sharpe
          0.02       5.85%    10.87%    0.538
          0.05       5.85%    10.87%    0.538
           0.1       5.85%    10.87%    0.538
           0.2       5.85%    10.87%    0.538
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
5.83% with a Sharpe ratio of 0.54, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of -0.02 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`tau`) to show how the yield/risk trade-off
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
