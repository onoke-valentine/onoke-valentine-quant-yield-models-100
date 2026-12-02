# t-Copula Tail-Dependent Credit Portfolio

**Model 9 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Replaces the Gaussian copula with a multivariate Student-t copula, the
standard fix for the fact that Gaussian copulas have *no* tail dependence and
therefore understate the clustering of defaults in stress periods. Tail
dependence is computed analytically, defaults are simulated from the exact
t-copula construction, and the extra tail risk is charged to the allocation.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**t-copula defaults.** Draw $Z_k = \sqrt\rho\,F + \sqrt{1-\rho}\,\varepsilon_k$
with $F,\varepsilon_k \sim N(0,1)$ iid, divide by the square root of a
chi-square mixing variable $W \sim \chi^2_\nu/\nu$ and map through the Student-t
CDF:

$$
U_k = t_\nu\!\left(\frac{Z_k}{\sqrt W}\right), \qquad
\text{default}_k \iff U_k < p_k \iff \frac{Z_k}{\sqrt W} < t_\nu^{-1}(p_k).
$$

Because $W$ is common to the whole basket, small draws of $W$ push *all*
obligors towards default simultaneously — the credit-contagion behaviour the
Gaussian copula cannot produce.

**Tail dependence.** For a pair with correlation $\rho$ the coefficient of tail
dependence is available in closed form,

$$
\lambda_U(\nu,\rho) = 2\,t_{\nu+1}\!\left(-\sqrt{\frac{(\nu+1)(1-\rho)}{1+\rho}}\right),
\qquad
\lambda_U(\infty,\rho) = 0,
$$

which is reported as a diagnostic: it quantifies how much more often two
obligors default together than under a Gaussian copula. Note that
$\lambda_U(\nu, 0) > 0$: the t-copula has tail dependence even for uncorrelated
obligors, purely through the common mixing variable.

**Allocation.** Long-only mean-variance on $\mu_k = s_k h - p_k\mathrm{LGD}$ with
the tail-adjusted correlation
$\rho_{\text{eff}} = \rho + \lambda_U$ in
$\Sigma = \rho_{\text{eff}}\,\mathbf s\mathbf s^\top + (1-\rho_{\text{eff}})\mathrm{diag}(\mathbf s^2)$,
$s_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$.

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
| `dof` | `4.0` | Degrees of freedom of the Student-t copula (lower = fatter joint tails). |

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
t-Copula Tail-Dependent Credit Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.80%    +6.91%    0.406    0.479     -7.17%    -13.34%
benchmark (equal wt)       +1.12%    +5.57%    0.202    0.242     -5.92%    -11.36%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.204   yield +1.68 bps   vol +1.34 bps
vs benchmark          : alpha +1.71% p.a.   beta 1.045
model diagnostics     : EL_annual=0.0333192, UL_annual=0.0730684, rho_effective=0.301342, tail_dependence=0.121342
hit rate (positive yr): 78.7%
BENCHMARK_JSON {"alpha": 0.017145, "ann_vol": 0.069107, "ann_yield": 0.028023, "benchmark_ann_vol": 0.055702, "benchmark_ann_yield": 0.011235, "benchmark_cvar95": -0.059208, "benchmark_sharpe": 0.2017, "beta": 1.0448, "cvar95": -0.071705, "family": "credit", "hit_rate": 0.7867, "index": 9, "max_drawdown": -0.133366, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.4055, "sharpe_uplift": 0.2038, "slug": "credit-09-t-copula-tail-dependence", "sortino": 0.4789, "title": "t-Copula Tail-Dependent Credit Portfolio", "x_EL_annual": 0.033319, "x_UL_annual": 0.073068, "x_rho_effective": 0.301342, "x_tail_dependence": 0.121342}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.84%     6.86%    0.414
    11       2.78%     6.92%    0.402
    23       2.90%     6.85%    0.424
    41       2.86%     6.83%    0.419
    97       2.85%     6.86%    0.416
mean +/- sd      : 2.85% +/- 0.04%   Sharpe 0.415 +/- 0.008

[sensitivity] dof sweep (n_paths=4000)
           dof   ann yield   ann vol   Sharpe
             3       2.82%     6.77%    0.417
             4       2.84%     6.86%    0.414
             6       2.95%     6.83%    0.432
            12       2.95%     6.93%    0.426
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
2.80% with a Sharpe ratio of 0.41, against
1.12% and 0.20 for the benchmark — a
risk-adjusted uplift of +0.20 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`dof`) to show how the yield/risk trade-off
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
