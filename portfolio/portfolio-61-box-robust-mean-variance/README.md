# Box-Robust Mean-Variance Allocation

**Model 61 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Mean-variance optimisation that treats the expected returns as uncertain: each mu_k is only known to within an estimation-error band proportional to the asset's volatility.  The worst case for a long-only book subtracts the band from every held asset, so the robust solution penalises exactly the assets whose expected returns are least reliably estimated and tilts the book towards the assets with the best *risk-adjusted* evidence.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

The expected-return estimates carry estimation error of order $\sigma_k/\sqrt{M}$ for $M$
observations.  The uncertainty set is the box $\mathcal{U}_\mu = \{\mu - \varepsilon \le \tilde\mu \le \mu + \varepsilon\}$
with $\varepsilon_k = \kappa\,\sigma_k/\sqrt{M}$, and the robust problem is

$$ \max_{w \in \mathcal{W}}\; \min_{\tilde\mu \in \mathcal{U}_\mu} \tilde\mu^{\top}w - \frac{\gamma}{2} w^{\top}\Sigma w . $$

For a long-only, fully-invested book the inner minimisation is solved by $\tilde\mu = \mu - \varepsilon$
(every held asset is pushed to its lower bound), so the robust book equals the nominal
mean-variance book for $\mu - \varepsilon$.  Because $\varepsilon_k$ is proportional to
$\sigma_k$, the robust book penalises volatile assets over and above the risk term: the
effective expected return of asset $k$ is $\mu_k - \kappa\sigma_k/\sqrt{M}$, a
volatility-adjusted return.  The benchmark is the equal-weighted book.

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
| `n_obs` | `60` | Sample size behind the expected-return estimates; the box half-width of asset k is uncertainty_scale * sigma_k / sqrt(n_obs). |
| `uncertainty_scale` | `1.0` | Size of the expected-return uncertainty box (0 = nominal mean-variance). |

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
Box-Robust Mean-Variance Allocation  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.43%    +5.73%    0.773    1.332     -0.93%     -7.71%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.216   yield -1.82 bps   vol -5.47 bps
vs benchmark          : alpha +1.46% p.a.   beta 0.458
model diagnostics     : active_share=1.04688, box_half_width_max=0.0335659, effective_n=3.16339, expected_return=0.0444399, expected_return_loss=0.00953944, portfolio_vol=0.0575257, sharpe_uplift=0.215697
hit rate (positive yr): 95.4%
BENCHMARK_JSON {"alpha": 0.014591, "ann_vol": 0.05726, "ann_yield": 0.044286, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.4582, "cvar95": -0.009349, "family": "portfolio", "hit_rate": 0.9539, "index": 61, "max_drawdown": -0.07709, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7734, "sharpe_uplift": 0.2157, "slug": "portfolio-61-box-robust-mean-variance", "sortino": 1.3319, "title": "Box-Robust Mean-Variance Allocation", "x_active_share": 1.046876, "x_box_half_width_max": 0.033566, "x_effective_n": 3.163388, "x_expected_return": 0.04444, "x_expected_return_loss": 0.009539, "x_portfolio_vol": 0.057526, "x_sharpe_uplift": 0.215697}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.42%     5.73%    0.772
    11       4.34%     5.73%    0.758
    23       4.39%     5.73%    0.766
    41       4.34%     5.74%    0.757
    97       4.43%     5.73%    0.774
mean +/- sd      : 4.39% +/- 0.04%   Sharpe 0.765 +/- 0.008

[sensitivity] uncertainty_scale sweep (n_paths=4000)
uncertainty_scale   ann yield   ann vol   Sharpe
             0       5.06%     6.87%    0.737
           0.5       4.74%     6.28%    0.755
             1       4.42%     5.73%    0.772
             2       4.06%     5.17%    0.787
             4       3.65%     4.66%    0.782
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
4.43% with a Sharpe ratio of 0.77, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.22 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`uncertainty_scale`) to show how the yield/risk trade-off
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

The box model is the simplest robust formulation and has a closed-form reduction to a nominal problem, which makes the mechanism transparent: uncertainty acts as a volatility-proportional haircut on expected returns.  Extensions: ellipsoidal uncertainty (which couples assets through Sigma), a data-driven box width, and robustness with short sales allowed.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
