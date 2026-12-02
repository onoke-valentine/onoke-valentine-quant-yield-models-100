# Merton Inverse-Variance Scaling of a Signal Book

**Model 85 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Scales the risky signal book by the continuous-time Merton rule: exposure proportional to the forecast excess return over cash divided by the ex-ante variance, with the balance in cash-like instruments.  Unlike volatility targeting it uses the *forecast* in the numerator, so the book takes more risk when the signal is strong and less when it is weak, and unlike Kelly it divides by risk aversion squared.  The result is a Sharpe-driven allocation rule in which the signal enters both the composition and the size of the risky position.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

For an investor with relative risk aversion $\gamma$ and a risky opportunity with expected excess "
"return $\mu^e_t$ and variance $\sigma_t^{2}$, the Merton share is

$$ e_t^{\ast} = \frac{\mu^e_t}{\gamma\,\sigma_t^{2}} , $$

capped at one (no leverage) and floored at zero (long-only).  Here $\mu^e_t = w^R_t{}^{\top}(\hat\mu_t - r_f)$ "
"is the forecast excess return of the risky signal book $w^R_t$ over the cash return and "
"$\sigma_t^{2} = q_t\sigma_F^{2}(\beta^{\top}w^R_t)^{2} + (w^R_t)^{\top} D\, w^R_t$ is its GARCH ex-ante "
"variance.  The overall book is $w_t = e_t\, w^R_t + (1 - e_t)\, e_{\text{cash}}$.  The rule is the "
"exact solution of the unconstrained continuous-time problem and the first-order approximation of "
"the discrete one; the cap binds when the signal is strong, which is when volatility targeting and "
"Merton scaling differ most.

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
| `risk_aversion` | `6.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `drift_persistence` | `0.9` | AR(1) persistence of the latent deviation of each asset's expected return from its long-run value. |
| `drift_sd` | `0.04` | Cross-sectional standard deviation of the latent expected-return deviation (annual, decimal). |
| `signal_snr` | `1.5` | Signal-to-noise ratio of the observable predictor of the latent drift. |
| `cost_bps` | `0.0` | Proportional transaction cost in basis points per unit of turnover (half the L1 change of the book). |
| `garch_alpha` | `0.06` | ARCH coefficient of the factor variance recursion. |
| `garch_beta` | `0.88` | GARCH coefficient (persistence of the factor variance). |
| `cash_return` | `0.028` | Annual risk-free-like return used as the opportunity cost in the Merton numerator. |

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
Merton Inverse-Variance Scaling of a Signal Book  [portfolio]
scenarios: 2000   periods: 36   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.52%    +9.92%    0.859    1.522     -4.41%    -10.45%
benchmark (equal wt)       +6.18%   +11.10%    0.556    0.914     -7.77%    -13.46%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.303   yield +2.35 bps   vol -1.18 bps
vs benchmark          : alpha +3.26% p.a.   beta 0.821
model diagnostics     : active_share=0.352339, avg_exposure=0.929515, expected_return=0.0604214, mean_factor_variance=0.998807, sharpe_uplift=0.302974
hit rate (positive yr): 90.9%
BENCHMARK_JSON {"alpha": 0.032585, "ann_vol": 0.099195, "ann_yield": 0.085245, "benchmark_ann_vol": 0.111035, "benchmark_ann_yield": 0.061779, "benchmark_cvar95": -0.077735, "benchmark_sharpe": 0.5564, "beta": 0.8209, "cvar95": -0.044051, "family": "portfolio", "hit_rate": 0.909, "index": 85, "max_drawdown": -0.104504, "n_paths": 2000, "n_periods": 36, "seed": 7, "sharpe": 0.8594, "sharpe_uplift": 0.303, "slug": "portfolio-85-merton-inverse-variance-scaling", "sortino": 1.5223, "title": "Merton Inverse-Variance Scaling of a Signal Book", "x_active_share": 0.352339, "x_avg_exposure": 0.929515, "x_expected_return": 0.060421, "x_mean_factor_variance": 0.998807, "x_sharpe_uplift": 0.302974}

[robustness] independent seeds (n_paths=2000)
  seed   ann yield   ann vol   Sharpe
     7       8.52%     9.92%    0.859
    11       8.83%     9.99%    0.883
    23       9.05%     9.94%    0.911
    41       8.63%     9.93%    0.869
    97       8.54%     9.89%    0.863
mean +/- sd      : 8.71% +/- 0.22%   Sharpe 0.877 +/- 0.021

[sensitivity] risk_aversion sweep (n_paths=2000)
 risk_aversion   ann yield   ann vol   Sharpe
             1      10.27%    14.59%    0.704
             2      10.05%    13.50%    0.745
             4       9.33%    11.42%    0.818
             6       8.54%     9.92%    0.861
            12       7.06%     8.30%    0.850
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
8.52% with a Sharpe ratio of 0.86, against
6.18% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.30 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_aversion`) to show how the yield/risk trade-off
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

The Merton rule is the reference point for every sizing decision in this collection: volatility targeting drops the numerator, Kelly sets gamma to one and uses total variance, and the capped mean-variance optimiser distributes the Merton share across assets.  With a leverage cap of one the rule only de-risks; allowing leverage would make the Sharpe ratio flat in the signal while raising yield and volatility.  Extensions: a two-factor opportunity set, estimation error in the variance, and an intertemporal hedging term when the risk premium is predictable.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
