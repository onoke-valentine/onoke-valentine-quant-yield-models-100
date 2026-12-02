# CreditGrades Uncertain-Barrier First-Passage Credit

**Model 32 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices default with the CreditGrades model: the firm value follows a
geometric Brownian motion and default occurs on the first passage below a
barrier that is a random fraction of the face value (lognormal multiplier with
unit mean and a log-variance that differs across firms). Averaging the Black-Cox first-passage survival over the barrier
distribution gives non-zero short-term default probabilities that a
deterministic-barrier model cannot produce. The market quotes spreads from the
Merton model (default only at maturity) while the model knows each name's
barrier uncertainty; the mean-variance book buys the names whose quotes
overstate their model default probability and is benchmarked against equal
weights on identical copula scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Barrier uncertainty.** The unit firm value follows $dV/V = \mu\,dt + \sigma dW$ and
default is the first passage below $B = Z\,(1-\delta)F$ with $F$ the face value,
$\delta$ the loss given default and $Z$ lognormal with $\mathbb E[Z] = 1$ and
$\mathrm{Var}(\ln Z) = v_k$ (the CreditGrades barrier variance). Conditional on $Z$, the Black-Cox survival is

$$
S_{BC}(t; B) = 1 - \Phi\!\Big(\frac{\ln B - \nu t}{\sigma\sqrt t}\Big)
- B^{2\nu/\sigma^2}\,\Phi\!\Big(\frac{\ln B + \nu t}{\sigma\sqrt t}\Big),
\qquad \nu = \mu - \tfrac12\sigma^2,\quad B < 1,
$$

and zero when $B \ge 1$ (immediate default). The CreditGrades survival is the
Gauss-Hermite expectation $Q(t) = \mathbb E_Z\big[S_{BC}(t; Z(1-\delta)F)\big]$.
Because $S_{BC}$ is convex in $\ln B$ around the mean, uncertainty lowers
survival: $\mathbb E_Z[S_{BC}] < S_{BC}(\mathbb E_Z[B])$.

**Mispricing.** The market quotes $s_k = \delta\,PD^{Merton}_k(1+\pi)$ with
$PD^{Merton}_k = \Phi(-DD_k)$, $DD_k = \big(-\ln F_k + (\mu - \sigma_k^2/2)\tau\big)/(\sigma_k\sqrt\tau)$.
The model's annual default probability is $1 - Q_k(\tau)$, converted into a
constant hazard $h_k = -\ln Q_k(\tau)/\tau$ and a per-period probability
$1 - e^{-h_k/ppy}$. Carry per period is $(s_k - \delta\, p_k)h$.

**Allocation.** Long-only mean-variance on a one-factor Gaussian copula of the
default indicators (asset correlation $\rho$) with the model probabilities; the
same copula scenarios drive the equal-weighted benchmark.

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
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `barrier_variance` | `(0.1, 0.1, 0.15, 0.2, 0.25, 0.3, 0.2, 0.3, 0.4, 0.5)` | Variance of ln Z, the lognormal barrier multiplier with E[Z] = 1, of every name. |
| `barrier_variance_scale` | `1.0` | Multiplier applied to every barrier variance. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `risk_premium` | `0.4` | Spread premium over the Merton expected loss that the market quotes carry. |
| `mtm_vol` | `0.02` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `6.0` | Mean-variance risk aversion. |
| `max_weight` | `0.35` | Long-only position cap per name. |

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
CreditGrades Uncertain-Barrier First-Passage Credit  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +6.42%    +4.12%    1.560    2.179     -0.21%     -6.32%
benchmark (equal wt)       +2.00%    +3.65%    0.547    0.677     -2.11%     -6.70%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +1.014   yield +4.43 bps   vol +0.46 bps
vs benchmark          : alpha +4.77% p.a.   beta 0.776
model diagnostics     : EL_annual=0.0144307, PD_weighted=0.00265844, UL_annual=0.0462914, spread_carry=0.0779694
hit rate (positive yr): 98.1%
BENCHMARK_JSON {"alpha": 0.047712, "ann_vol": 0.04118, "ann_yield": 0.064247, "benchmark_ann_vol": 0.036536, "benchmark_ann_yield": 0.019971, "benchmark_cvar95": -0.021145, "benchmark_sharpe": 0.5466, "beta": 0.7761, "cvar95": -0.002072, "family": "credit", "hit_rate": 0.9808, "index": 32, "max_drawdown": -0.06317, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 1.5602, "sharpe_uplift": 1.0135, "slug": "credit-32-creditgrades-uncertain-default-barrier", "sortino": 2.1793, "title": "CreditGrades Uncertain-Barrier First-Passage Credit", "x_EL_annual": 0.014431, "x_PD_weighted": 0.002658, "x_UL_annual": 0.046291, "x_spread_carry": 0.077969}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       6.43%     4.11%    1.563
    11       6.48%     4.03%    1.609
    23       6.43%     4.11%    1.563
    41       6.43%     4.12%    1.562
    97       6.43%     4.11%    1.564
mean +/- sd      : 6.44% +/- 0.02%   Sharpe 1.572 +/- 0.020

[sensitivity] barrier_variance_scale sweep (n_paths=4000)
barrier_variance_scale   ann yield   ann vol   Sharpe
           0.5       7.10%     3.23%    2.202
             1       6.43%     4.11%    1.563
           1.5       5.77%     4.82%    1.196
             2       5.17%     5.39%    0.958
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
6.42% with a Sharpe ratio of 1.56, against
2.00% and 0.55 for the benchmark — a
risk-adjusted uplift of +1.01 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`barrier_variance_scale`) to show how the yield/risk trade-off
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

The Gauss-Hermite grid (200 nodes) integrates the barrier
distribution exactly for practical purposes; the CreditGrades closed form of
Finger et al. (2002) is the analytic limit of the same expectation. Barrier
variances are illustrative — calibrating them to short-dated CDS quotes would
be the natural extension.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
