# Gaussian-Copula CDO Tranche Portfolio

**Model 8 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices and optimises a portfolio of CDO tranches on the ten-obligor
basket. The number of defaults under a one-factor Gaussian copula is
Poisson-binomial conditional on the systematic factor, which is integrated with
Gauss-Hermite quadrature to give the *exact* discrete loss distribution. The
model computes each tranche's fair spread from that distribution and buys the
tranches whose observed market spread is widest relative to fair value.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Exact loss distribution.** Under the one-factor Gaussian copula obligor $k$
defaults over the horizon with conditional probability

$$
p_k(Z) = \Phi\!\left(\frac{\Phi^{-1}(p_k) - \sqrt{\rho}\,Z}{\sqrt{1-\rho}}\right),
$$

and, conditional on $Z$, defaults are independent. The number of defaults $M$ is
therefore Poisson-binomial; its distribution follows from $K$ convolutions of
the Bernoulli laws and integrating over $Z$ with Gauss-Hermite quadrature

$$
\Pr(M = m) \;=\; \sum_{q=1}^{Q} \frac{w_q}{\sqrt{2\pi}}\,
\big[\textstyle\prod_k \big((1-p_k(x_q)) + p_k(x_q) z\big)\big]_{m}
$$

gives the exact discrete law of the portfolio loss fraction $L = M\,\mathrm{LGD}/K$
(equal notional, equal loss given default).

**Tranche pay-off and fair spread.** A tranche with attachment $A$ and
detachment $D$ absorbs

$$
\Lambda_T(L) \;=\; \frac{\min\big(\max(L-A,0),\,D-A\big)}{D-A},
\qquad
\mathrm{EL}_T = \mathbb E[\Lambda_T(L)] = \sum_m \Pr(M=m)\,\Lambda_T\!\left(\tfrac{m\,\mathrm{LGD}}{K}\right),
$$

so its *fair* annual spread is exactly $\mathrm{EL}_T\cdot\text{ppy}$ — the
spread that makes the protection seller whole on average. Observed market
spreads are $\tilde s_T = m_T\,\mathrm{EL}_T\,\text{ppy}$ with cheapness
multiple $m_T$, and the per-period expected excess return of tranche $T$ is
$(m_T-1)\,\mathrm{EL}_T$.

**Allocation.** Long-only mean-variance across the tranches, with the
cross-tranche covariance computed from the same discrete law,
$\mathrm{Cov}(\Lambda_i,\Lambda_j) = \sum_m \Pr(m)\,\Lambda_i(m)\Lambda_j(m) - \mathrm{EL}_i\,\mathrm{EL}_j$.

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
| `T` | `5` | Number of simulated periods (horizon = `T / ppy` years). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `lgd` | `0.45` | Loss given default of every obligor in the basket. |
| `correlation` | `0.18` | One-factor copula correlation of the basket. |
| `mtm_vol` | `0.01` | Annual volatility of residual mark-to-market noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion. |
| `max_weight` | `0.6` | Long-only position cap per tranche. |
| `attach` | `(0.0, 0.045, 0.135)` | Attachment point of each tranche, as a fraction of basket notional. |
| `detach` | `(0.045, 0.135, 0.27)` | Detachment point of each tranche, as a fraction of basket notional. |
| `tranche_multiple` | `(1.45, 0.95, 1.3)` | Observed market spread over the model's fair spread, per tranche. |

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
Gaussian-Copula CDO Tranche Portfolio  [credit]
scenarios: 10000   periods: 5   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.53%   +15.52%    0.292    0.561    -14.19%    -17.44%
benchmark (equal wt)       +4.48%   +20.85%    0.215    0.386    -19.90%    -24.18%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.077   yield +0.04 bps   vol -5.34 bps
vs benchmark          : alpha +0.83% p.a.   beta 0.730
model diagnostics     : fair_spread_equity=0.436766, fair_spread_mezz=0.102397, fair_spread_senior=0.00625565, market_spread_weighted=0.193472
hit rate (positive yr): 73.4%
BENCHMARK_JSON {"alpha": 0.008273, "ann_vol": 0.155182, "ann_yield": 0.045268, "benchmark_ann_vol": 0.208541, "benchmark_ann_yield": 0.044846, "benchmark_cvar95": -0.199005, "benchmark_sharpe": 0.215, "beta": 0.7297, "cvar95": -0.141907, "family": "credit", "hit_rate": 0.7338, "index": 8, "max_drawdown": -0.174427, "n_paths": 10000, "n_periods": 5, "seed": 7, "sharpe": 0.2917, "sharpe_uplift": 0.0767, "slug": "credit-08-gaussian-copula-cdo-tranches", "sortino": 0.5615, "title": "Gaussian-Copula CDO Tranche Portfolio", "x_fair_spread_equity": 0.436766, "x_fair_spread_mezz": 0.102397, "x_fair_spread_senior": 0.006256, "x_market_spread_weighted": 0.193472}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.44%    15.57%    0.285
    11       4.26%    15.56%    0.274
    23       4.24%    15.66%    0.271
    41       4.24%    15.68%    0.270
    97       4.46%    15.43%    0.289
mean +/- sd      : 4.33% +/- 0.11%   Sharpe 0.278 +/- 0.009

[sensitivity] correlation sweep (n_paths=4000)
   correlation   ann yield   ann vol   Sharpe
          0.05       5.17%    14.76%    0.351
          0.15       4.61%    15.35%    0.300
          0.25       4.10%    16.01%    0.256
           0.4       3.28%    16.99%    0.193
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
4.53% with a Sharpe ratio of 0.29, against
4.48% and 0.21 for the benchmark — a
risk-adjusted uplift of +0.08 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`correlation`) to show how the yield/risk trade-off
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

The model is deliberately self-contained: parameters are calibrated to
plausible but illustrative values, and the benchmark is an equal-weighted
naive book simulated on exactly the same scenarios, so differences are
attributable to the model rather than to the scenario draw. Natural
extensions are: calibrating the parameters to market data, adding
transaction costs and liquidity haircuts, and re-running the sensitivity
sweep in `run_simulation.py` over the region your book actually occupies.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
