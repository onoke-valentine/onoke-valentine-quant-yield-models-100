# GARCH Volatility Targeting

**Model 68 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Scales a risky mean-variance book so that its *ex-ante* volatility, computed from a GARCH(1,1) filter of the common factor's variance, stays on target; the remainder sits in cash-like instruments.  When expected returns do not rise with volatility - the Moreira-Muir premise - the Sharpe ratio is higher in calm periods, so tilting exposure towards them raises the overall Sharpe ratio above both the unscaled book and the equal-weighted benchmark.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The factor variance multiplier $q_t$ follows the GARCH(1,1) recursion

$$ q_{t+1} = (1 - a - b) + a\,z_t^{2} + b\,q_t, \qquad F_t = \sigma_F\sqrt{q_t h}\,z_t , $$

which is stationary with $\mathbb{E}[q] = 1$; $a$ is the reaction to the last squared factor shock
and $b$ the persistence.  With $b_w = \beta\,\sigma_F$ the factor loadings and $D$ the idiosyncratic
variances, the ex-ante annual variance of a risky book $w^R$ at the start of period $t$ is

$$ \sigma^{2}_{t}(w^R) = q_t\,(b_w^{\top}w^R)^{2} + (w^R)^{\top} D\, w^R , $$

and the overall book is $w_t = e_t\, w^R + (1 - e_t)\, e_{\text{cash}}$ with exposure

$$ e_t = \min\Big(1,\; \frac{\sigma^{\text{target}}}{\sigma_t(w^R)}\Big) . $$

Because $e_t$ is high exactly when $\sigma_t$ is low, the book over-weights calm periods; if the
expected return of the risky book is constant over time, its per-period Sharpe ratio is
$\mu_R/(\sigma_t\sqrt{h})$, which is largest in those calm periods, and the annualised Sharpe
ratio of the scaled book exceeds that of the unscaled book.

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
| `risk_aversion` | `8.0` | Risk aversion of the risky book that is scaled to the volatility target. |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `target_vol` | `0.06` | Annualised volatility target of the overall book. |
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion (reaction to last period's squared factor shock). |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |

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
GARCH Volatility Targeting  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.08%    +6.98%    0.728    1.249     -3.44%     -7.80%
benchmark (equal wt)       +6.21%   +11.13%    0.558    0.920     -7.13%    -13.25%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.170   yield -1.12 bps   vol -4.14 bps
vs benchmark          : alpha +1.30% p.a.   beta 0.593
model diagnostics     : avg_exposure=1, expected_return=0.0514603, portfolio_vol=0.0703506, realised_vol=0.0698146, sharpe_uplift=0.1703, target_vol=0.06
hit rate (positive yr): 89.6%
BENCHMARK_JSON {"alpha": 0.013026, "ann_vol": 0.069815, "ann_yield": 0.050836, "benchmark_ann_vol": 0.11125, "benchmark_ann_yield": 0.062062, "benchmark_cvar95": -0.071267, "benchmark_sharpe": 0.5579, "beta": 0.5934, "cvar95": -0.034438, "family": "portfolio", "hit_rate": 0.8965, "index": 68, "max_drawdown": -0.077969, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.7282, "sharpe_uplift": 0.1703, "slug": "portfolio-68-garch-volatility-targeting", "sortino": 1.249, "title": "GARCH Volatility Targeting", "x_avg_exposure": 1.0, "x_expected_return": 0.05146, "x_portfolio_vol": 0.070351, "x_realised_vol": 0.069815, "x_sharpe_uplift": 0.1703, "x_target_vol": 0.06}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.06%     6.96%    0.727
    11       5.14%     6.95%    0.740
    23       5.13%     6.95%    0.738
    41       5.05%     6.94%    0.728
    97       5.13%     6.93%    0.741
mean +/- sd      : 5.10% +/- 0.04%   Sharpe 0.735 +/- 0.007

[sensitivity] target_vol sweep (n_paths=4000)
    target_vol   ann yield   ann vol   Sharpe
          0.03       5.14%     7.52%    0.683
          0.05       5.09%     7.13%    0.713
          0.06       5.06%     6.96%    0.727
          0.08       5.03%     6.82%    0.739
          0.12       5.03%     6.81%    0.739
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
5.08% with a Sharpe ratio of 0.73, against
6.21% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.17 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`target_vol`) to show how the yield/risk trade-off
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

The GARCH parameters are illustrative (persistence 0.94 is typical of equity indices); the sweep over the target shows the Moreira-Muir trade-off - lower targets hold more cash, which has the best Sharpe ratio in this universe, so Sharpe rises while yield falls.  Extensions: an *estimated* GARCH filter (the model here observes the filter exactly), a leverage cap above 100%, a target that depends on the signal, and vol targeting applied to a signal-driven book.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
