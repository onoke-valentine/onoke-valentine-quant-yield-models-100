# Markov Regime-Switching Default Probabilities

**Model 29 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Runs a credit book through a two-state Hamilton business cycle: an
expansion and a downturn regime with their own default probabilities, linked
by a monthly transition matrix. The model knows the regime probabilities, so
it prices every name on the regime-weighted path of default probabilities and
tilts away from the downturn-sensitive names; the benchmark is priced on the
unconditional probabilities and holds everything.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Regime chain.** The state $S_t \in \{0 (\text{expansion}), 1 (\text{downturn})\}$ is a Markov chain with

$$
P = \begin{pmatrix}1 - p_{01} & p_{01}\\ p_{10} & 1 - p_{10}\end{pmatrix},
\qquad \pi P = \pi, \qquad \pi_1 = \frac{p_{01}}{p_{01} + p_{10}},
$$

$\pi$ the stationary distribution. Given today's downturn probability $q$,
the probability of a downturn at the start of period $t$ is
$q_t = \big(q\,P^{\,t-1}\big)_1$.

**Regime-dependent defaults.** Name $k$ defaults with monthly probability $1-(1-p_k^{(0)})^h$ in an
expansion and $1-(1-m_k p_k^{(0)})^h$ in a downturn ($p_k^{(0)}$, $m_k p_k^{(0)}$ the
annual regime probabilities), so conditional on the regime path

$$
\mathbb E[p_k] = \frac1T \sum_{t=1}^{T}\big[(1 - q_t)\,p_k^{(0)} + q_t\,m_k\,p_k^{(0)}\big],
$$

and the quoted spread is set on the unconditional probability
$\bar p_k = (1-\pi_1)p_k^{(0)} + \pi_1 m_k p_k^{(0)}$ with a risk premium, which
is what gives the regime view its edge when $q \ne \pi_1$.

**Allocation.** $\mu_k = (s_k - \delta\,\mathbb E[p_k])h$ with the covariance of the
per-period losses from a fixed-seed simulation of the chain; long-only
mean-variance. The simulation draws the regime path from $q$ and the defaults
from a Gaussian copula with the regime's probabilities.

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
| `pd_expansion` | `(0.003, 0.006, 0.01, 0.018, 0.03, 0.05, 0.08, 0.12)` | Annual default probability of every name in the expansion regime. |
| `downturn_multiple` | `(2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)` | Multiplier of the expansion default probability in the downturn regime. |
| `p_to_downturn` | `0.03` | Monthly probability of switching from expansion to downturn. |
| `p_to_expansion` | `0.08` | Monthly probability of switching from downturn to expansion. |
| `downturn_probability_now` | `0.1` | Probability the model assigns to being in the downturn regime today. |
| `lgd` | `0.45` | Loss given default. |
| `quoted_spreads` | `(0.604, 0.842, 1.587, 2.067, 5.05, 5.475, 12.327, 11.787)` | Quoted CDS spread of every name, in percent (set on the unconditional PD). |
| `correlation` | `0.1` | Asset correlation of the Gaussian copula linking defaults within a regime. |
| `mtm_vol` | `0.01` | Annual volatility of the mark-to-market noise. |
| `risk_aversion` | `5.0` | Mean-variance risk aversion. |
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
Markov Regime-Switching Default Probabilities  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +1.56%    +4.20%    0.372    0.411     -5.49%     -9.19%
benchmark (equal wt)       +0.27%    +4.96%    0.055    0.059     -8.17%    -13.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.317   yield +1.29 bps   vol -0.76 bps
vs benchmark          : alpha +1.44% p.a.   beta 0.583
model diagnostics     : expected_pd_weighted=0.0047262, realised_pd_weighted=0.00467379, stationary_downturn_probability=0.272727, unconditional_pd_weighted=0.00498776
hit rate (positive yr): 76.1%
BENCHMARK_JSON {"alpha": 0.014435, "ann_vol": 0.041967, "ann_yield": 0.015625, "benchmark_ann_vol": 0.049587, "benchmark_ann_yield": 0.002739, "benchmark_cvar95": -0.081694, "benchmark_sharpe": 0.0552, "beta": 0.5826, "cvar95": -0.054925, "family": "credit", "hit_rate": 0.7615, "index": 29, "max_drawdown": -0.091871, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.3723, "sharpe_uplift": 0.3171, "slug": "credit-29-markov-regime-switching-credit-spreads", "sortino": 0.4113, "title": "Markov Regime-Switching Default Probabilities", "x_expected_pd_weighted": 0.004726, "x_realised_pd_weighted": 0.004674, "x_stationary_downturn_probability": 0.272727, "x_unconditional_pd_weighted": 0.004988}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       1.61%     4.11%    0.392
    11       1.59%     4.16%    0.381
    23       1.60%     4.14%    0.386
    41       1.59%     4.18%    0.380
    97       1.46%     4.31%    0.338
mean +/- sd      : 1.57% +/- 0.06%   Sharpe 0.376 +/- 0.022

[sensitivity] downturn_probability_now sweep (n_paths=4000)
downturn_probability_now   ann yield   ann vol   Sharpe
          0.05       1.70%     4.23%    0.401
           0.1       1.61%     4.11%    0.392
           0.4       1.16%     3.43%    0.338
           0.8       0.82%     2.75%    0.297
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
1.56% with a Sharpe ratio of 0.37, against
0.27% and 0.06 for the benchmark — a
risk-adjusted uplift of +0.32 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`downturn_probability_now`) to show how the yield/risk trade-off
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

The regime is observed with the model's probability $q$ (in practice a
Hamilton filter output). Spreads are quoted on unconditional probabilities, so
the edge is the difference between $q$ and the stationary downturn probability.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
