# Jarrow-Lando-Turnbull Ratings-Migration Carry Book

**Model 41 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Models ten bonds as a continuous-time Markov chain across seven
rating classes and default, as in Jarrow, Lando and Turnbull (1997): the
generator combines class default intensities with one-notch upgrade and
downgrade rates, every name's own default intensities deviate from its class
average, and the risk-neutral chain is the actual chain run faster by the
risk premium (a deterministic time change). The risk premium is calibrated
tranche by tranche so that the risk-neutral survival curve of every name
reproduces the survival curve implied by the market's class spreads. The
market quotes every bond at its class spread - class default intensity times
loss given default times a flat premium - and reprices it at the new class
spread whenever it migrates, while the simulation lets names migrate and
default through a Gaussian-copula Markov chain. A long-only mean-variance
book overweights the names whose within-class intensity is below the class
average and underweights the downgrade-prone low classes; the benchmark is
the equal-weighted book on identical migration scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**The chain.** States $1,\dots,7$ are the rating classes and $8$ is default.
The generator of name $k$ has $\Lambda^{(k)}_{j,j-1} = u_j$ (one notch up), $\Lambda^{(k)}_{j,j+1} = d_j$ (one notch down),
$\Lambda^{(k)}_{j,8} = h_j(1+\epsilon_k)$ and
$\Lambda^{(k)}_{j,j} = -(u_j + d_j + h_j(1+\epsilon_k))$, where $h_j$ is the class
default intensity and $\epsilon_k$ the name's within-class deviation. Transition
probabilities over $t$ years are $\Pi^{(k)}(t) = e^{t\Lambda^{(k)}}$.

**Pricing.** The market pays the class spread $s_j = \delta\, h_j (1+\pi)$ and marks
the bond to market with duration $D$ when it migrates, so a one-period return
from class $j$ is $s_j h - \delta\, Q_{j,8} - D \sum_{l \le 7} Q_{jl}(s_l - s_j)$
plus idiosyncratic noise, with $Q = \Pi^{(k)}(h)$. The model's per-name moments
average these over the chain's state distribution $\pi_k(t) = e_{r_k}\Pi^{(k)}(t)$.

**Risk premium (JLT).** A risk-neutral generator $\tilde\Lambda(t) = \mu(t)\Lambda$
with a deterministic $\mu$ is the actual chain under the time change
$M(t) = \int_0^t \mu(s)\,ds$, so the risk-neutral survival from class $r$ is
$S_r(M(t))$. Matching the market's survival curve $S^{mkt}(t)$ of the name (the
class-average chain) therefore gives $\mu_k(t) = M'_k(t)$ with
$S^{(k)}_r(M_k(t)) = S^{mkt}_k(t)$; names with $\epsilon_k > 0$ need $\mu_k < 1$
(a negative premium) to match the market, i.e. the market pays too little for them.

**Allocation.** Long-only mean-variance on the model's moments with a one-factor
correlation of the migration uniforms; the benchmark is equal-weighted on the
same scenarios.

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
| `class_default_intensity` | `(0.0005, 0.002, 0.006, 0.015, 0.04, 0.09, 0.2)` | Annual default intensity of every rating class, in percent (AAA first). |
| `upgrade_rate` | `(0.0, 0.03, 0.06, 0.08, 0.1, 0.12, 0.1)` | Annual probability (decimal) of a one-notch upgrade from every class. |
| `downgrade_rate` | `(0.03, 0.05, 0.07, 0.09, 0.12, 0.15, 0.0)` | Annual probability (decimal) of a one-notch downgrade from every class. |
| `name_rating` | `(5, 5, 5, 6, 4, 4, 3, 3, 2, 2)` | Current rating class of every name (0 = AAA ... 6 = CCC). |
| `within_class` | `(0.25, 0.6, 0.05, -0.3, 0.25, 0.6, 0.6, 0.8, 0.5, 1.0)` | Relative deviation of every name's default intensity from its class average (the model's information). |
| `lgd` | `0.45` | Loss given default. |
| `risk_premium` | `1.5` | Flat premium over the class expected loss carried by the market's class spreads. |
| `duration` | `2.5` | Spread duration used to mark bonds to market when they migrate. |
| `correlation` | `0.3` | Correlation of the Gaussian copula driving the joint migrations and defaults. |
| `mtm_vol` | `0.02` | Annual volatility of the idiosyncratic spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion. |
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
Jarrow-Lando-Turnbull Ratings-Migration Carry Book  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.88%    +7.34%    0.800    0.997     -4.56%    -12.96%
benchmark (equal wt)       +2.35%    +4.43%    0.531    0.618     -2.99%     -8.37%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.269   yield +3.52 bps   vol +2.91 bps
vs benchmark          : alpha +2.93% p.a.   beta 1.247
model diagnostics     : PD_1y=0.0865836, class_spread=0.120488, market_PD_1y=0.099101
hit rate (positive yr): 84.3%
BENCHMARK_JSON {"alpha": 0.029254, "ann_vol": 0.07344, "ann_yield": 0.058755, "benchmark_ann_vol": 0.044319, "benchmark_ann_yield": 0.023526, "benchmark_cvar95": -0.029867, "benchmark_sharpe": 0.5308, "beta": 1.2465, "cvar95": -0.045557, "family": "credit", "hit_rate": 0.8429, "index": 41, "max_drawdown": -0.129588, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.8, "sharpe_uplift": 0.2692, "slug": "credit-41-jlt-ratings-migration-carry", "sortino": 0.9973, "title": "Jarrow-Lando-Turnbull Ratings-Migration Carry Book", "x_PD_1y": 0.086584, "x_class_spread": 0.120488, "x_market_PD_1y": 0.099101}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.74%     7.37%    0.778
    11       5.88%     7.33%    0.801
    23       5.72%     7.38%    0.774
    41       5.82%     7.31%    0.795
    97       5.69%     7.39%    0.770
mean +/- sd      : 5.77% +/- 0.08%   Sharpe 0.784 +/- 0.014

[sensitivity] risk_premium sweep (n_paths=4000)
  risk_premium   ann yield   ann vol   Sharpe
           0.5       1.87%     5.02%    0.373
             1       3.60%     6.04%    0.596
           1.5       5.74%     7.37%    0.778
           2.5      10.58%     9.88%    1.071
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
5.88% with a Sharpe ratio of 0.80, against
2.35% and 0.53 for the benchmark — a
risk-adjusted uplift of +0.27 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`risk_premium`) to show how the yield/risk trade-off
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

The market's class spreads are the pricing benchmark and the
risk premium is calibrated to them, so the model's edge is purely the
within-class information and the migration dynamics it implies. The
simulation draws one correlated uniform per name per period and maps it
through the one-period transition matrix of the current class, which is the
exact Markov chain (not an Euler approximation).

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
