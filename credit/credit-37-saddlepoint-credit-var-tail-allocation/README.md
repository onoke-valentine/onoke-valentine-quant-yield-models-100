# Saddlepoint Credit-VaR Tail-Aware Allocation

**Model 37 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Allocates a credit book on a tail-risk budget instead of variance.
The portfolio loss is a Bernoulli mixture: defaults are driven by a one-factor
Gaussian model with obligor-specific factor loadings, so the cumulant
generating function of the loss is a one-dimensional Gauss-Hermite integral
with closed-form derivatives. The Lugannani-Rice saddlepoint approximation
turns it into tail probabilities and a 99.5% expected shortfall at a
fraction of the cost of a Monte Carlo, and that expected shortfall is the
risk term of the allocation. The market quotes each obligor at its (possibly stale) ratings-based
probability of default times a flat premium, while the model knows both the
true Merton probabilities and the tail clustering that the factor loadings
imply; the saddlepoint book buys the names whose quotes overstate their
default risk, shuns the stale-optimistic names and keeps its 99.5% expected
shortfall in check, and is compared with the equal-weighted book on identical
simulated scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**One-factor Bernoulli mixture.** Obligor $k$ defaults when
$\sqrt{\rho_k}\,Z + \sqrt{1-\rho_k}\,\varepsilon_k < \Phi^{-1}(p_k)$, so conditional on $Z=z$
its default probability is $p_k(z) = \Phi\big((\Phi^{-1}(p_k) - \sqrt{\rho_k}z)/\sqrt{1-\rho_k}\big)$
and the loss on a unit of portfolio notional is $L = \sum_k \ell_k\,R_k\,D_k$ with $\ell_k = \delta_k\,w_k$,
where $R_k$ is a mean-one lognormal recovery shock with coefficient of variation $\sigma_R$
(so losses are continuous rather than a lattice).

**Cumulant generating function.** Conditional independence gives

$$
K(t) = \ln \mathbb E_Z\Big[\exp\Big(\sum_k \ln\big(1 - p_k(Z) + p_k(Z)e^{t\ell_k}\big)\Big)\Big],
\qquad K_i(t) = \sum_k \ln\big(1 - p_{k,i} + p_{k,i}e^{t\ell_k}\big)
$$

on the Gauss-Hermite grid $z_i$; with posterior weights $\pi_i(t) \propto w_i e^{K_i(t)}$,

$$
K'(t) = \sum_i \pi_i K_i'(t), \qquad K''(t) = \sum_i \pi_i\big(K_i'' + (K_i')^2\big) - \big(\sum_i \pi_i K_i'\big)^2 .
$$

**Lugannani-Rice.** For $x$ above the mean let $\hat t$ solve $K'(\hat t) = x$ and

$$
w = \mathrm{sign}(\hat t)\sqrt{2(\hat t x - K(\hat t))}, \quad v = \hat t\sqrt{K''(\hat t)}, \quad
\mathbb P(L \le x) \approx \Phi(w) + \phi(w)\Big(\frac1w - \frac1v\Big).
$$

The 99.5% expected shortfall is $\mathrm{ES}_\alpha = \mathrm{VaR}_\alpha + \frac{1}{1-\alpha}\int_{\mathrm{VaR}_\alpha}^{L_{\max}}\mathbb P(L > x)\,dx$
with the tail from the same formula.

**Mispricing.** The market quotes $s_k = \bar\delta\,PD_k\,m_k\,(1+\pi)$ where $m_k$ is the
ratio of its ratings-based probability of default to the Merton probability the
model computes; names with $m_k(1+\pi) > 1$ carry a positive expected excess
return, names with stale, too optimistic ratings ($m_k$ small) are
underpriced. **Allocation.** Maximise
$w^\top\mu - \tfrac{\gamma}{2}\mathrm{ES}_\alpha(w)$ with $\mu_k = (s_k - \delta_k p_k)h$,
long-only with a position cap: the saddlepoint tail term stops the book from
concentrating in obligors whose defaults cluster in the bad states. The
simulation draws the factor model directly for the model and the benchmark books.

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
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Face value of debt per unit of firm value. |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of every obligor. |
| `asset_drift` | `0.04` | Physical drift of the firm value. |
| `horizon` | `1.0` | Maturity of the distance-to-default horizon, years. |
| `name_lgd` | `(0.6, 0.57, 0.54, 0.51, 0.48, 0.45, 0.42, 0.39, 0.36, 0.33)` | Loss given default of every obligor. |
| `lgd_vol` | `0.25` | Coefficient of variation of the mean-one lognormal recovery shock that scales every loss (zero gives fixed loss sizes). |
| `factor_loading` | `(0.25, 0.24, 0.22, 0.2, 0.18, 0.16, 0.14, 0.12, 0.1, 0.08)` | Systematic factor loading of every obligor (asset correlation with the common factor). |
| `loading_scale` | `1.0` | Multiplier applied to every factor loading. |
| `market_pd_multiple` | `(1.5, 0.5, 1.3, 0.6, 1.6, 0.8, 1.4, 0.7, 1.8, 0.9)` | Ratio of the market's (stale ratings) probability of default to the model's Merton probability for every obligor. |
| `tail_alpha` | `0.995` | Confidence level of the saddlepoint expected shortfall used as the risk term. |
| `risk_premium` | `0.8` | Spread premium over the market's own expected loss that the quotes carry. |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `0.1` | Weight of the expected-shortfall term in the carry-versus-tail objective. |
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
Saddlepoint Credit-VaR Tail-Aware Allocation  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +2.13%    +2.75%    0.774    0.908     -1.70%     -5.18%
benchmark (equal wt)       +2.00%    +4.55%    0.441    0.483     -3.45%     -9.33%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.333   yield +0.12 bps   vol -1.80 bps
vs benchmark          : alpha +1.20% p.a.   beta 0.453
model diagnostics     : EL_annual=0.016087, ES_995_book=0.0210936, ES_995_equal_weight=0.116654, VaR_99_book=0.00134058, spread_carry=0.0377111
hit rate (positive yr): 91.5%
BENCHMARK_JSON {"alpha": 0.012035, "ann_vol": 0.027506, "ann_yield": 0.021277, "benchmark_ann_vol": 0.045463, "benchmark_ann_yield": 0.020045, "benchmark_cvar95": -0.034465, "benchmark_sharpe": 0.4409, "beta": 0.4527, "cvar95": -0.016988, "family": "credit", "hit_rate": 0.9145, "index": 37, "max_drawdown": -0.051805, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7735, "sharpe_uplift": 0.3326, "slug": "credit-37-saddlepoint-credit-var-tail-allocation", "sortino": 0.9082, "title": "Saddlepoint Credit-VaR Tail-Aware Allocation", "x_EL_annual": 0.016087, "x_ES_995_book": 0.021094, "x_ES_995_equal_weight": 0.116654, "x_VaR_99_book": 0.001341, "x_spread_carry": 0.037711}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       2.15%     2.75%    0.781
    11       2.14%     2.74%    0.781
    23       2.15%     2.73%    0.788
    41       2.21%     2.68%    0.823
    97       2.16%     2.75%    0.786
mean +/- sd      : 2.16% +/- 0.03%   Sharpe 0.792 +/- 0.018

[sensitivity] loading_scale sweep (n_paths=4000)
 loading_scale   ann yield   ann vol   Sharpe
           0.5       2.37%     3.13%    0.756
             1       2.15%     2.75%    0.781
           1.5       1.79%     2.78%    0.644
             2       1.25%     2.10%    0.594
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
2.13% with a Sharpe ratio of 0.77, against
2.00% and 0.44 for the benchmark — a
risk-adjusted uplift of +0.33 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`loading_scale`) to show how the yield/risk trade-off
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

The saddlepoint uses 48 Gauss-Hermite nodes for the factor
integral and 16 Gauss-Legendre nodes for the expected-shortfall integral;
both are exact for practical purposes and far cheaper than a Monte Carlo of
comparable tail accuracy. Because the loss is a lattice variable the
Lugannani-Rice curve smooths over lattice jumps (the VaR is within one step
of the simulated quantile); a continuity correction would tighten it. The
ratings multiples are illustrative stale-rating errors.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
