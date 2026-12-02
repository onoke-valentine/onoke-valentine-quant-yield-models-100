# Moment-Robust Mean-Variance Allocation (Delage-Li)

**Model 65 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Distributionally robust optimisation in which only the first two moments of returns are trusted, and even those only up to a tolerance: the mean lies in an ellipsoid and the covariance in a trace-bounded set around their estimates.  The worst-case mean-variance utility has a closed form, and maximising it penalises volatility twice - once through the variance and once through the square root of the variance that the mean-uncertainty term contributes.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With $\hat\mu, \hat\Sigma$ the estimates and the uncertainty sets

$$ \mathcal{U}_\mu = \{\mu : (\mu - \hat\mu)^{\top}\hat\Sigma^{-1}(\mu - \hat\mu) \le \gamma_1\}, \qquad
\mathcal{U}_\Sigma = \{\Sigma \succeq 0 : \mathrm{tr}(\hat\Sigma^{-1}\Sigma) \le K + \gamma_2\}, $$

the worst-case expected return of a book $w$ is $\hat\mu^{\top}w - \sqrt{\gamma_1\, w^{\top}\hat\Sigma w}$
and its worst-case variance is $(1 + \gamma_2/K')\,w^{\top}\hat\Sigma w$ in the trace-normalised
geometry (Delage & Li, 2010).  The robust objective

$$ U(w) = \hat\mu^{\top}w - \sqrt{\gamma_1}\,\sqrt{w^{\top}\hat\Sigma w} - \frac{\gamma}{2}(1 + \gamma_2)\, w^{\top}\hat\Sigma w $$

is concave on the feasible set (the negative square root of a positive quadratic is concave),
so the robust book is found by solving $\max_{w \in \mathcal{W}} U(w)$ with an SQP method.  With
$\gamma_1 = \gamma_2 = 0$ it reduces to the nominal mean-variance book; the sweep over $\gamma_1$
shows the book becoming more defensive as the mean uncertainty grows.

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
| `risk_aversion` | `8.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `mean_uncertainty` | `0.5` | Squared Mahalanobis radius gamma_1 of the mean vector's uncertainty set. |
| `covariance_uncertainty` | `0.25` | Relative radius gamma_2 of the covariance's uncertainty set. |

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
Moment-Robust Mean-Variance Allocation (Delage-Li)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.66%    +4.68%    0.783    1.349     -0.68%     -6.31%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.225   yield -2.59 bps   vol -6.52 bps
vs benchmark          : alpha +1.37% p.a.   beta 0.353
model diagnostics     : active_share=1.18981, effective_n=2.859, expected_return=0.0366621, nominal_utility=0.0278352, portfolio_vol=0.046976, sharpe_uplift=0.224906, worst_case_utility=-0.00758865
hit rate (positive yr): 95.6%
BENCHMARK_JSON {"alpha": 0.013696, "ann_vol": 0.046767, "ann_yield": 0.036601, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.3525, "cvar95": -0.006793, "family": "portfolio", "hit_rate": 0.9561, "index": 65, "max_drawdown": -0.063077, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7826, "sharpe_uplift": 0.2249, "slug": "portfolio-65-moment-robust-mean-variance", "sortino": 1.3495, "title": "Moment-Robust Mean-Variance Allocation (Delage-Li)", "x_active_share": 1.189806, "x_effective_n": 2.858999, "x_expected_return": 0.036662, "x_nominal_utility": 0.027835, "x_portfolio_vol": 0.046976, "x_sharpe_uplift": 0.224906, "x_worst_case_utility": -0.007589}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.67%     4.68%    0.783
    11       3.59%     4.67%    0.767
    23       3.63%     4.68%    0.776
    41       3.60%     4.69%    0.768
    97       3.67%     4.68%    0.784
mean +/- sd      : 3.63% +/- 0.04%   Sharpe 0.776 +/- 0.008

[sensitivity] mean_uncertainty sweep (n_paths=4000)
mean_uncertainty   ann yield   ann vol   Sharpe
             0       4.58%     5.98%    0.765
          0.25       3.73%     4.74%    0.787
           0.5       3.67%     4.68%    0.783
             1       3.61%     4.64%    0.778
             2       3.60%     4.63%    0.777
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
3.66% with a Sharpe ratio of 0.78, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.22 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`mean_uncertainty`) to show how the yield/risk trade-off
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

The Delage-Li formulation is attractive because the worst case is available in closed form: no minimax inner loop is needed and the robust problem is a smooth concave programme.  The extra square-root term is the price of not trusting the mean: it behaves like a Sharpe-ratio penalty and makes the book more defensive than nominal mean-variance at the same risk aversion.  Extensions: data-driven radii from a sample, a support constraint, and the Sharpe-maximising version of the robust problem.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
