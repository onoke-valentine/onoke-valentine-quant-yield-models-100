# Jarrow-Turnbull Reduced-Form Intensity Portfolio

**Model 4 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Takes the observed credit spreads as given and inverts the
Jarrow-Turnbull (1995) reduced-form pricing formula to recover each obligor's
risk-neutral default intensity, then scales it by a per-name risk-premium
multiple to obtain physical default times. Default times are drawn *exactly*
from exponentials with a lognormal frailty, so the model reproduces the observed
term structure of spreads and only differs from the market in the risk premium
it assigns to each name.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Reduced-form pricing.** Under the Jarrow-Turnbull recovery-of-par model a
defaultable zero-coupon bond with recovery $\delta$ and risk-neutral intensity
$\lambda^{\mathbb Q}_k$ is worth

$$
P_k(0,\tau) = e^{-r\tau}\left[\delta + (1-\delta)e^{-\lambda^{\mathbb Q}_k \tau}\right] = e^{-(r+s_k)\tau},
$$

where $s_k$ is the observed credit spread. Equating the two expressions and
solving for the intensity gives the *spread-implied risk-neutral hazard*

$$
\lambda^{\mathbb Q}_k \;=\; -\frac{1}{\tau}\ln\!\left(\frac{e^{-s_k\tau}-\delta}{1-\delta}\right).
$$

**Physical default times.** The risk-neutral intensity is scaled by the
name-specific risk-premium multiple $m_k$ to obtain the physical intensity
$\lambda_k = m_k\lambda^{\mathbb Q}_k$. Default times are drawn exactly from

$$
\tau_k \sim \mathrm{Exp}\!\left(\lambda_k\, e^{\sigma_F Z_n - \sigma_F^2/2}\right),
\qquad Z_n \sim N(0,1),
$$

so a scenario-wide lognormal frailty induces default correlation, with
$P(\tau_k \le \tau) = 1 - e^{-\lambda_k \tau}$ and tail dependence controlled
by $\sigma_F$. Expected loss per period is $p_k\,\mathrm{LGD}$ with
$p_k = 1-e^{-\lambda_k h}$.

**Optimisation.** Long-only mean-variance on $\mu_k = s_k h - p_k\mathrm{LGD}$
and the frailty-induced covariance
$\Sigma = \mathbf s\mathbf s^\top\,(e^{\sigma_F^2}-1) + \mathrm{diag}(\mathbf s^2) + \sigma^2_{\text{mtm}} h I$
with $s_k = \mathrm{LGD}\sqrt{p_k(1-p_k)}$.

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
| `recovery` | `0.55` | Recovery of par in the Jarrow-Turnbull pricing formula. |
| `frailty_vol` | `0.6` | Volatility of the lognormal scenario frailty (drives default correlation). |
| `premium_multiple` | `(0.8, 0.98, 0.75, 1.0, 0.45, 1.0, 0.3, 0.99, 0.4, 1.0)` | Physical over risk-neutral intensity of each obligor (cheap names below one). |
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
Jarrow-Turnbull Reduced-Form Intensity Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.66%    +4.81%    0.344    0.440     -5.87%     -9.16%
benchmark (equal wt)       +0.82%    +4.85%    0.169    0.210     -6.47%    -10.74%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.176   yield +0.84 bps   vol -0.04 bps
vs benchmark          : alpha +1.08% p.a.   beta 0.750
model diagnostics     : EL_annual=0.0216771, UL_annual=0.0441549, hazard_P_weighted=0.0503836, hazard_Q_weighted=0.0906468, spread_carry=0.0392674
hit rate (positive yr): 76.8%
BENCHMARK_JSON {"alpha": 0.010815, "ann_vol": 0.048097, "ann_yield": 0.01656, "benchmark_ann_vol": 0.048494, "benchmark_ann_yield": 0.008174, "benchmark_cvar95": -0.064715, "benchmark_sharpe": 0.1686, "beta": 0.7502, "cvar95": -0.05867, "family": "credit", "hit_rate": 0.7678, "index": 4, "max_drawdown": -0.091603, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3443, "sharpe_uplift": 0.1757, "slug": "credit-04-jarrow-turnbull-reduced-form", "sortino": 0.44, "title": "Jarrow-Turnbull Reduced-Form Intensity Portfolio", "x_EL_annual": 0.021677, "x_UL_annual": 0.044155, "x_hazard_P_weighted": 0.050384, "x_hazard_Q_weighted": 0.090647, "x_spread_carry": 0.039267}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.67%     4.82%    0.347
    11       1.62%     4.82%    0.336
    23       1.58%     4.88%    0.323
    41       1.61%     4.82%    0.335
    97       1.56%     4.92%    0.317
mean +/- sd      : 1.61% +/- 0.04%   Sharpe 0.332 +/- 0.012

[sensitivity] frailty_vol sweep (n_paths=4000)
   frailty_vol   ann yield   ann vol   Sharpe
           0.3       1.63%     4.89%    0.333
           0.6       1.67%     4.82%    0.347
           0.9       1.76%     4.69%    0.375
           1.2       1.88%     4.49%    0.419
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
1.66% with a Sharpe ratio of 0.34, against
0.82% and 0.17 for the benchmark — a
risk-adjusted uplift of +0.18 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`frailty_vol`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
