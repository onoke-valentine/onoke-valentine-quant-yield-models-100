# Clayton-Copula Gamma-Frailty Credit Portfolio

**Model 10 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Generates default correlation with an Archimedean Clayton copula
through its gamma-frailty representation: a single gamma-drawn frailty scales
every obligor's intensity, which produces the asymmetric, lower-tail-dependent
clustering of defaults that Archimedean copulas are used for. The frailty
parameter is calibrated from a target Kendall's tau and the implied tail
dependence is reported alongside the risk-adjusted yield.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Gamma-frailty representation of the Clayton copula.** Let
$V \sim \Gamma\big(\tfrac{1}{\theta}, \theta\big)$ (shape $1/\theta$, scale
$\theta$) and, conditional on $V$, let the default times be independent
exponentials,

$$
\tau_k \mid V \;\sim\; \mathrm{Exp}\!\left(\lambda_k V\right).
$$

Then

$$
P(\tau_1 > t_1,\dots,\tau_K > t_K) = \mathbb E\big[e^{-V\sum_k \lambda_k t_k}\big]
= \psi\Big(\textstyle\sum_k \lambda_k t_k\Big), \qquad
\psi(s) = (1+\theta s)^{-1/\theta},
$$

i.e. the joint law of the default times is *exactly* the Clayton copula with
parameter $\theta$; the marginal survival is
$P(\tau_k > t) = (1+\theta\lambda_k t)^{-1/\theta}$.

**Dependence measures.** Kendall's tau and the lower tail dependence coefficient
of the Clayton copula are

$$
\tau_K = \frac{\theta}{\theta + 2},
\qquad
\lambda_L = 2^{-1/\theta},
$$

so the frailty parameter is calibrated from a target tau via
$\theta = 2\tau_K/(1-\tau_K)$. Unlike the Gaussian and t copulas the Clayton
copula is *asymmetric*: defaults cluster in the high-frailty (bad) state, and
$\lambda_L \to 1$ as $\theta \to \infty$.

**Allocation.** Long-only mean-variance with the per-period default probability
$p_k = 1-e^{-\lambda_k h}$ and the frailty covariance

$$
\Sigma = \theta\,(\mathrm{LGD}\,\mathbf p)(\mathrm{LGD}\,\mathbf p)^\top
+ \mathrm{diag}\!\big(\mathrm{LGD}^2\,\mathbf p(1-\mathbf p)\big) + \sigma^2_{\text{mtm}} h\,I,
$$

where the moment-matching condition $\mathbb V\mathrm{ar}(V) = \theta$ links the
frailty dispersion to the Clayton parameter.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `kendall_tau` | `0.12` | Target Kendall's tau of the Clayton copula (calibrates theta). |
| `max_renewals` | `3` | Maximum number of defaults simulated per obligor over the horizon. |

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
Clayton-Copula Gamma-Frailty Credit Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.28%    +6.86%    0.478    0.569     -7.00%    -13.24%
benchmark (equal wt)       +1.33%    +4.63%    0.288    0.367     -4.90%     -9.43%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.191   yield +1.95 bps   vol +2.23 bps
vs benchmark          : alpha +1.86% p.a.   beta 1.139
model diagnostics     : EL_annual=0.0372708, UL_annual=0.0702179, tail_dependence=0.0787451, theta_clayton=0.272727
hit rate (positive yr): 79.8%
BENCHMARK_JSON {"alpha": 0.018648, "ann_vol": 0.068595, "ann_yield": 0.032803, "benchmark_ann_vol": 0.046344, "benchmark_ann_yield": 0.01333, "benchmark_cvar95": -0.048997, "benchmark_sharpe": 0.2876, "beta": 1.139, "cvar95": -0.070016, "family": "credit", "hit_rate": 0.798, "index": 10, "max_drawdown": -0.132373, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4782, "sharpe_uplift": 0.1906, "slug": "credit-10-clayton-copula-frailty", "sortino": 0.5694, "title": "Clayton-Copula Gamma-Frailty Credit Portfolio", "x_EL_annual": 0.037271, "x_UL_annual": 0.070218, "x_tail_dependence": 0.078745, "x_theta_clayton": 0.272727}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.31%     6.85%    0.484
    11       3.19%     6.92%    0.462
    23       3.18%     6.96%    0.457
    41       3.28%     6.84%    0.480
    97       3.13%     6.98%    0.448
mean +/- sd      : 3.22% +/- 0.07%   Sharpe 0.466 +/- 0.015

[sensitivity] kendall_tau sweep (n_paths=4000)
   kendall_tau   ann yield   ann vol   Sharpe
          0.05       3.21%     6.98%    0.460
          0.12       3.31%     6.85%    0.484
          0.25       3.41%     6.62%    0.516
          0.45       3.45%     6.36%    0.543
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
3.28% with a Sharpe ratio of 0.48, against
1.33% and 0.29 for the benchmark — a
risk-adjusted uplift of +0.19 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`kendall_tau`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
