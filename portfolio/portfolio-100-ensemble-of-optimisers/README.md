# Ensemble of Optimisers

**Model 100 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

The collection's capstone: five classical allocation rules —
mean-variance, minimum variance, risk parity, inverse volatility and maximum
diversification — are each solved, scored by their Sharpe ratio on a scenario
sample, and blended with softmax weights at a chosen temperature.  Ensembling
decorrelated allocation rules is the portfolio analogue of model averaging:
no single rule dominates every universe, and the blend inherits their
collective stability.  Benchmarked against the equal-weighted naive book on
the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Members.**  Solve the five member books on the shared moments:
$\mathbf{w}^{\mathrm{MV}}$ (mean-variance at $\gamma$),
$\mathbf{w}^{\mathrm{GMV}}$ (minimum variance),
$\mathbf{w}^{\mathrm{ERC}}$ (risk parity),
$\mathbf{w}^{\mathrm{IV}}$ (inverse volatility) and
$\mathbf{w}^{\mathrm{MD}}$ (maximum diversification).

**Scoring.**  On the scenario sample $R$ each member's estimated Sharpe
ratio is

$$
\widehat{\mathrm{Sh}}_m \;=\;
\frac{\frac{1}{S}\sum_s \mathbf{w}_m^{\top}\mathbf{R}_s}
     {\mathrm{sd}_s\big(\mathbf{w}_m^{\top}\mathbf{R}_s\big)},
$$

and the blend coefficients are the softmax at temperature $\tau$:

$$
b_m \;=\;
\frac{e^{\widehat{\mathrm{Sh}}_m/\tau}}
     {\sum_{m'} e^{\widehat{\mathrm{Sh}}_{m'}/\tau}},
\qquad
\mathbf{w}^{\mathrm{ens}} \;=\; \sum_m b_m\,\mathbf{w}_m.
$$

**Temperature.**  $\tau \to 0$ selects the single best-scoring rule (with
all its estimation risk); $\tau \to \infty$ averages the members equally.
Intermediate temperatures trade the two — the sensitivity sweep over $\tau$
shows the blend sharpening.  Because every member is long-only and sums to
one, so is the ensemble; its realised Sharpe ratio is compared with the
equal-weight benchmark on identical shocks.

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
| `mus` | `(0.115, 0.075, 0.095, 0.055, 0.07, 0.048, 0.038, 0.028)` | Annual expected return of each asset class. |
| `vols` | `(0.24, 0.26, 0.17, 0.15, 0.12, 0.09, 0.06, 0.045)` | Annual volatility of each asset class. |
| `betas` | `(1.25, 1.05, 0.95, 0.8, 0.7, 0.5, 0.3, 0.1)` | Loading of each asset class on the common market factor. |
| `factor_vol` | `0.15` | Annual volatility of the common market factor. |
| `risk_aversion` | `4.0` | Risk aversion of the mean-variance ensemble member. |
| `max_weight` | `0.4` | Long-only position cap per asset class. |
| `estimation_scenarios` | `3000` | Size of the scenario sample the members are scored on. |
| `temperature` | `0.25` | Softmax temperature of the Sharpe scoring. |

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
Ensemble of Optimisers  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.20%    +7.78%    0.669    1.124     -2.16%    -10.93%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.30%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.111   yield -1.05 bps   vol -3.42 bps
vs benchmark          : alpha +0.83% p.a.   beta 0.683
model diagnostics     : active_share=0.539479, effective_n=5.54884, expected_return=0.052985, portfolio_vol=0.0781615
hit rate (positive yr): 92.3%
BENCHMARK_JSON {"alpha": 0.008285, "ann_vol": 0.077823, "ann_yield": 0.052045, "benchmark_ann_vol": 0.112008, "benchmark_ann_yield": 0.062516, "benchmark_cvar95": -0.042972, "benchmark_sharpe": 0.5581, "beta": 0.6834, "cvar95": -0.021617, "family": "portfolio", "hit_rate": 0.9235, "index": 100, "max_drawdown": -0.109322, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6688, "sharpe_uplift": 0.1106, "slug": "portfolio-100-ensemble-of-optimisers", "sortino": 1.1235, "title": "Ensemble of Optimisers", "x_active_share": 0.539479, "x_effective_n": 5.548835, "x_expected_return": 0.052985, "x_portfolio_vol": 0.078162}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.21%     7.78%    0.670
    11       5.21%     7.96%    0.655
    23       5.19%     7.80%    0.665
    41       5.09%     7.81%    0.652
    97       5.22%     7.81%    0.668
mean +/- sd      : 5.19% +/- 0.05%   Sharpe 0.662 +/- 0.008

[sensitivity] temperature sweep (n_paths=4000)
   temperature   ann yield   ann vol   Sharpe
           0.1       5.04%     7.41%    0.681
          0.25       5.21%     7.78%    0.670
           0.5       5.27%     7.90%    0.666
             1       5.29%     7.96%    0.665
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
5.20% with a Sharpe ratio of 0.67, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.11 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`temperature`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `7` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
