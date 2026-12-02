# CDO Tranche-Skew Relative Value

**Model 43 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices the four standard tranches (0-3, 3-6, 6-9 and 9-15%) of a
five-year collateralised debt obligation on an investment-grade ten-name
universe with a one-factor Student-t copula, computing the loss
distribution of every tranche exactly by enumerating the default subsets of
the pool under a quadrature over the common factor and the chi-square
mixing variable. The market quotes the same pool with the Gaussian copula
at the same asset correlation plus a premium that is large in the equity
tranche and small in the senior one; the base correlation implied by each
quote through the large-pool Vasicek formula is the market's skew, and
inverting the same formula on the model's fair spreads gives the skew the
model believes in. Heavy default clustering makes equity protection
cheaper and senior protection dearer than the Gaussian market thinks, so
a mean-variance book sells protection on the tranches whose quotes exceed
the model's expected loss the most per unit of risk and buys the senior
tranche, whose quote is below its expected loss, as the tail hedge; the
benchmark is an equal-weighted position in the four tranches on identical
default scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**The pool.** Ten investment-grade obligors with Merton hazard rates $\lambda_k$,
exposures $w_k$ and loss given default $\delta$. Under the one-factor t-copula
with $\nu$ degrees of freedom and asset correlation $\rho$,
$X_k = (\sqrt\rho Z_0 + \sqrt{1-\rho} Z_k)/\sqrt{W/\nu}$ with $W \sim \chi^2_\nu$
and $\tau_k = -\ln(1 - t_\nu(X_k))/\lambda_k$, so that $P(\tau_k > t) = e^{-\lambda_k t}$
marginally; the Gaussian copula is the limit $\nu \to \infty$.

**Exact tranche pricing.** Given the factor $z = Z_0$ and the mixing variable
$w = W$, defaults are independent with
$p_k(z, w) = \Phi\big((t_\nu^{-1}(1-e^{-\lambda_k t})\sqrt{w/\nu} - \sqrt\rho z)/\sqrt{1-\rho}\big)$,
and with $2^{10}$ default subsets $D$ the expected tranche loss is the finite sum
$\mathbb{E}[L_{[a,d]}(t)] = \sum_D \prod_k p_k^{D_k}(1-p_k)^{1-D_k}\,\big[\min(L_D, d) - \min(L_D, a)\big]$,
integrated over $z$ (Gauss-Hermite) and $w$ (generalised Gauss-Laguerre). The fair
spread of tranche $j$ is the ratio of the discounted expected default leg to the
discounted expected premium leg on the quarterly grid, both per unit of tranche
notional.

**Market quotes and the base-correlation lens.** The market prices the same
pool with the Gaussian copula (the $\nu \to \infty$ limit of the same pricer) at
the same $\rho$ and adds a risk premium that is largest for the equity and
smallest for the senior tranche, $s^{mkt}_j = (1+\pi_j)\, s^{gauss}_j$ with
$\pi = (2.0, 1.0, 0.5, 0.25)$. The base correlation of a tranche is the
flat correlation that reprices its spread under the Gaussian large-pool Vasicek
formula
$L_j(t) = \mathbb{E}\big[\min(\delta\,\Phi(\tfrac{\Phi^{-1}(\bar p(t)) - \sqrt{\rho} z}{\sqrt{1-\rho}}), d_j) - \min(\cdot, a_j)\big]$
with the average default probability $\bar p(t)$; inverting it tranche by
tranche turns any set of spreads into a skew. The market's quotes and the
model's fair spreads imply different skews (for the mezzanine tranches the
inversion is not unique because their spread is hump-shaped in $\rho$).

**Allocation.** Mean-variance across the four tranches with weights that sum
to one and are bounded by $\pm w_{max}$: a positive weight sells protection
on the tranche (earning $s^{mkt}_j$ against the model's expected loss), a
negative weight buys it as a hedge. The tranche return moments are estimated
by the model's own t-copula simulation; the horizon is five years and the
pool is an investment-grade slice of the shared universe so that the
standard tranching is meaningful. The benchmark is equal-weighted across
tranches.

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
| `ppy` | `4` | Periods per year used for annualisation. |
| `T` | `20` | Number of simulated periods (horizon = `T / ppy` years). |
| `asset_vols` | `(0.3, 0.28, 0.26, 0.24, 0.22, 0.2, 0.18, 0.16, 0.14, 0.12)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.37, 0.42, 0.48, 0.52, 0.58, 0.63, 0.68, 0.73, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `exposure` | `(0.14, 0.13, 0.12, 0.11, 0.1, 0.1, 0.09, 0.08, 0.07, 0.06)` | Share of the collateral pool held in every obligor. |
| `attach` | `(0.0, 0.03, 0.06, 0.09)` | Attachment point of every tranche, as a fraction of the pool notional. |
| `detach` | `(0.03, 0.06, 0.09, 0.15)` | Detachment point of every tranche, as a fraction of the pool notional. |
| `correlation` | `0.3` | One-factor default / asset-return correlation. |
| `nu` | `5.0` | Degrees of freedom of the one-factor t-copula; lower means heavier default clustering. |
| `lgd` | `0.45` | Loss given default. |
| `risk_premium` | `(2.0, 1.0, 0.5, 0.25)` | Risk premium the market adds to its Gaussian-copula fair spread of each tranche (equity to senior). |
| `risk_free` | `0.03` | Continuously compounded discount rate of the tranche legs. |
| `risk_aversion` | `3.0` | Mean-variance risk aversion. |
| `max_weight` | `0.6` | Position cap per tranche (long = selling protection, short = buying it). |
| `pilot_paths` | `4000` | Monte-Carlo scenarios the model uses to estimate the tranche moments. |
| `pilot_seed` | `4242` | Random seed of the model's moment-estimation simulation. |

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
CDO Tranche-Skew Relative Value  [credit]
scenarios: 10000   periods: 20   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +8.47%    +8.04%    1.053    1.088    -21.65%    -16.94%
benchmark (equal wt)       +4.35%    +4.41%    0.986    1.010    -18.24%    -10.10%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.067   yield +4.12 bps   vol +3.64 bps
vs benchmark          : alpha +2.44% p.a.   beta 1.528
model diagnostics     : gaussian_equity_spread=0.0792584, gaussian_senior_spread=0.00396414, market_equity_spread=0.237775, market_implied_base_corr_equity=0.001, market_implied_base_corr_senior=0.322207, market_senior_spread=0.00495518, model_equity_spread=0.0704548, model_implied_base_corr_equity=0.619528, model_implied_base_corr_senior=0.353526, model_senior_spread=0.00567268
hit rate (positive yr): 71.6%
BENCHMARK_JSON {"alpha": 0.024394, "ann_vol": 0.080446, "ann_yield": 0.084701, "benchmark_ann_vol": 0.044065, "benchmark_ann_yield": 0.043457, "benchmark_cvar95": -0.18241, "benchmark_sharpe": 0.9862, "beta": 1.5284, "cvar95": -0.216468, "family": "credit", "hit_rate": 0.7163, "index": 43, "max_drawdown": -0.169373, "n_paths": 10000, "n_periods": 20, "seed": 7, "sharpe": 1.0529, "sharpe_uplift": 0.0667, "slug": "credit-43-cdo-tranche-skew-relative-value", "sortino": 1.0884, "title": "CDO Tranche-Skew Relative Value", "x_gaussian_equity_spread": 0.079258, "x_gaussian_senior_spread": 0.003964, "x_market_equity_spread": 0.237775, "x_market_implied_base_corr_equity": 0.001, "x_market_implied_base_corr_senior": 0.322207, "x_market_senior_spread": 0.004955, "x_model_equity_spread": 0.070455, "x_model_implied_base_corr_equity": 0.619528, "x_model_implied_base_corr_senior": 0.353526, "x_model_senior_spread": 0.005673}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       8.09%     8.46%    0.956
    11       8.11%     8.42%    0.963
    23       8.30%     8.28%    1.002
    41       8.19%     8.43%    0.971
    97       8.57%     8.07%    1.063
mean +/- sd      : 8.25% +/- 0.20%   Sharpe 0.991 +/- 0.044

[sensitivity] correlation sweep (n_paths=4000)
   correlation   ann yield   ann vol   Sharpe
           0.1       9.41%     9.26%    1.016
           0.2       8.80%     8.91%    0.988
           0.3       8.09%     8.46%    0.956
           0.5       6.81%     7.41%    0.918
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
8.47% with a Sharpe ratio of 1.05, against
4.35% and 0.99 for the benchmark — a
risk-adjusted uplift of +0.07 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`correlation`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `9` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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

The exact pricer enumerates the 2^10 default subsets of the pool on a
40 x 24 node quadrature over the factor and the chi-square mixing variable,
and the Gaussian copula enters as the nu -> infinity limit of the same
pricer, so the only difference between the model and the market's pricing
model is the copula (plus the premium). The implied base correlations are
diagnostics computed with the large-pool Vasicek formula and are not used in
the allocation. Weights are long/short: a positive weight sells protection,
a negative one buys it, so the book can hold the senior tranche as a hedge.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
