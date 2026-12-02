# Frye-Jacobs Systematic Loss-Given-Default Book

**Model 40 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices a book of ten bonds when the loss given default is
systematic, as in Frye and Jacobs (2012): every name's LGD is a linear
function of the same factor that drives defaults, clipped to [0, 1], so
losses are largest exactly when defaults cluster. The one-factor Gaussian
copula then gives conditional default probabilities and conditional LGDs, and
Gauss-Hermite quadrature over the factor delivers the expected loss, the full
loss covariance and the stressed LGD and loss in closed form. The market
quotes every name at a flat premium over its own recovery-study LGD times the
Merton probability of default, ignoring the systematic component, so the
names whose LGD is most cycle-sensitive are the most underpriced for their
tail. The model's long-only mean-variance book is compared with the
equal-weighted book on identical annual scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Systematic LGD.** With $Z$ the single systematic factor (standard normal),
name $k$ defaults with probability

$$
p_k(z) = \Phi\Big(\frac{\Phi^{-1}(p_k) - \sqrt\rho\, z}{\sqrt{1-\rho}}\Big), \qquad
\mathrm{LGD}_k(z) = \min\big(\max(a_k - b_k z,\,0),\,1\big),
$$

so that low realisations of $z$ (many defaults) come with high LGDs. The
default probabilities $p_k$ come from the Merton distance to default of the
shared universe; defaults are independent conditional on $z$.

**Moments by quadrature.** With Gauss-Hermite nodes $z_j$ and weights
$\omega_j$ (for the standard normal), the per-name expected loss is
$EL_k = \sum_j \omega_j p_k(z_j)\,\mathrm{LGD}_k(z_j)$ and, writing
$m_k(z) = p_k(z)\mathrm{LGD}_k(z)$, the loss covariance is

$$
\Sigma = \mathrm{Cov}_z\big(m(z)\big) + \mathrm{diag}\Big(\mathbb{E}_z\big[p_k(z)(1-p_k(z))\,\mathrm{LGD}_k(z)^2\big]\Big).
$$

Without clipping the expected loss has the closed form
$EL_k = a_k p_k + b_k\sqrt\rho\,\phi(\Phi^{-1}(p_k))$: the second term is the
systematic-LGD premium that an independent-LGD model misses.

**Stress.** Conditioning on the worst $\alpha$ of the factor, $z \le \Phi^{-1}(\alpha)$,
gives the stressed LGD $\mathbb{E}[\mathrm{LGD}_k \mid z \le c] = a_k + b_k\phi(c)/\Phi(c)$
(without clipping) and the stressed loss $\mathbb{E}[m_k(z) \mid z \le c]$.

**Pricing and allocation.** The market quotes $s_k = \delta^{mkt}_k p_k (1+\pi)$
with a flat premium $\pi$ over its recovery-study LGD $\delta^{mkt}_k$ times the
Merton PD. The model maximises $w^\top\mu - \tfrac{\gamma}{2} w^\top\Sigma w$ with
$\mu_k = s_k h - EL_k$, long-only with a cap; periods are annual so that the
within-period covariance between defaults and LGDs is the one Frye and Jacobs
measure.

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
| `ppy` | `1` | Periods per year used for annualisation. |
| `T` | `10` | Number of simulated periods (horizon = `T / ppy` years). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd_intercept` | `(0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45)` | Intercept a_k of the systematic loss given default, LGD_k = clip(a_k - b_k Z, 0, 1). |
| `lgd_sensitivity` | `(0.25, 0.2, 0.15, 0.3, 0.1, 0.25, 0.2, 0.15, 0.3, 0.1)` | Sensitivity b_k of the loss given default to the systematic factor (high defaults = high LGD). |
| `lgd_scale` | `1.0` | Multiplier applied to every LGD sensitivity. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `market_lgd` | `(0.6, 0.3, 0.55, 0.3, 0.6, 0.38, 0.58, 0.32, 0.56, 0.4)` | Loss given default the market assumes for every name (recovery study, no systematic component). |
| `risk_premium` | `1.5` | Multiple of its own expected loss at which the market quotes the spread. |
| `mtm_vol` | `0.03` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `8.0` | Mean-variance risk aversion. |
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
Frye-Jacobs Systematic Loss-Given-Default Book  [credit]
scenarios: 10000   periods: 10   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.72%    +8.32%    0.687    1.321     -2.61%    -12.73%
benchmark (equal wt)       +2.91%    +6.79%    0.429    0.746     -3.57%    -11.83%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.258   yield +2.81 bps   vol +1.53 bps
vs benchmark          : alpha +2.99% p.a.   beta 0.990
model diagnostics     : EL=0.0412327, EL_independent=0.0319888, spread_carry=0.102493, stress_LGD_95=0.77541, stress_loss_95=0.195875, systematic_share=0.224189
hit rate (positive yr): 94.1%
BENCHMARK_JSON {"alpha": 0.029919, "ann_vol": 0.083215, "ann_yield": 0.057165, "benchmark_ann_vol": 0.067871, "benchmark_ann_yield": 0.029083, "benchmark_cvar95": -0.035731, "benchmark_sharpe": 0.4285, "beta": 0.9899, "cvar95": -0.026111, "family": "credit", "hit_rate": 0.9414, "index": 40, "max_drawdown": -0.127344, "n_paths": 10000, "n_periods": 10, "seed": 7, "sharpe": 0.687, "sharpe_uplift": 0.2584, "slug": "credit-40-frye-jacobs-systematic-lgd", "sortino": 1.3207, "title": "Frye-Jacobs Systematic Loss-Given-Default Book", "x_EL": 0.041233, "x_EL_independent": 0.031989, "x_spread_carry": 0.102493, "x_stress_LGD_95": 0.77541, "x_stress_loss_95": 0.195875, "x_systematic_share": 0.224189}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.72%     8.35%    0.684
    11       5.73%     8.28%    0.693
    23       5.73%     8.26%    0.694
    41       5.71%     8.34%    0.685
    97       5.68%     8.36%    0.680
mean +/- sd      : 5.71% +/- 0.02%   Sharpe 0.687 +/- 0.006

[sensitivity] lgd_scale sweep (n_paths=4000)
     lgd_scale   ann yield   ann vol   Sharpe
             0       8.63%     7.95%    1.086
           0.5       7.55%     8.80%    0.858
             1       5.72%     8.35%    0.684
             2       3.58%     7.48%    0.479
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
5.72% with a Sharpe ratio of 0.69, against
2.91% and 0.43 for the benchmark — a
risk-adjusted uplift of +0.26 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`lgd_scale`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `12` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

With clipping at zero and one the closed forms hold only
approximately, which is why the moments are computed by quadrature and the
closed form is used as a test on an unclipped configuration. Periods are
annual so that the default-LGD covariance is the within-year quantity Frye
and Jacobs measure; with monthly periods and an independently redrawn factor
the systematic premium would be overstated.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
