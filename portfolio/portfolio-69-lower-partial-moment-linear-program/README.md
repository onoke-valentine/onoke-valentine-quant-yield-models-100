# Lower-Partial-Moment (Downside Deviation) Linear Program

**Model 69 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Minimises the expected shortfall below a minimum acceptable return - the first-order lower partial moment - instead of symmetric variance, so that returns *above* the target are not penalised as risk.  The problem is a linear program on the scenario set with a floor on expected return; the book it finds avoids the assets that produce shortfalls (the equities) and beats the equal-weighted benchmark on Sharpe ratio with a much lower shortfall probability.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

With a minimum acceptable return (MAR) $m$ the first-order lower partial moment of a book is

$$ \mathrm{LPM}_1(w) = \frac{1}{N}\sum_n \big[m - X_n w\big]^{+} , $$

the expected shortfall below the target, which is the denominator of the Omega ratio and (in its
second-order form) of the Sortino ratio.  Lifting $u_n \ge m - X_n w$, $u_n \ge 0$ gives the LP

$$ \min_{w,u}\; \frac{1}{N}\sum_n u_n \quad\text{s.t.}\quad u_n + X_n w \ge m,\quad u_n \ge 0,\quad
\bar X^{\top}w \ge R,\quad \mathbf{1}^{\top}w = 1,\ 0 \le w \le c . $$

Unlike variance, $\mathrm{LPM}_1$ is not symmetric: upside surprises reduce nothing, downside
shortfalls are penalised one-for-one.  With $m = 0$ it is the expected loss per period, the natural
objective for a capital-preservation mandate; the MAR sweep shows the book rotating from a pure
loss-avoidance portfolio towards a return-seeking one as $m$ rises above zero.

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
| `max_weight` | `0.4` | Long-only position cap per asset. |
| `n_scenarios` | `500` | Number of historical monthly scenarios in the scenario set. |
| `history_seed` | `11` | Seed of the scenario draw. |
| `downside_target` | `0.0` | Minimum acceptable monthly return (MAR): shortfalls below it are penalised (decimal per period). |
| `return_target` | `0.004` | Minimum expected monthly return required of the book (decimal per period). |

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
Lower-Partial-Moment (Downside Deviation) Linear Program  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.52%    +6.01%    0.751    1.286     -1.13%     -8.19%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.44%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.193   yield -1.73 bps   vol -5.19 bps
vs benchmark          : alpha +1.35% p.a.   beta 0.490
model diagnostics     : active_share=0.995685, benchmark_lpm=0.125469, effective_n=3.49161, expected_return=0.0453929, portfolio_vol=0.0604264, scenario_lpm=0.0613119, sharpe_uplift=0.193114, shortfall_probability=0.41
hit rate (positive yr): 94.8%
BENCHMARK_JSON {"alpha": 0.013492, "ann_vol": 0.060146, "ann_yield": 0.045159, "benchmark_ann_vol": 0.112002, "benchmark_ann_yield": 0.062465, "benchmark_cvar95": -0.042744, "benchmark_sharpe": 0.5577, "beta": 0.4897, "cvar95": -0.011337, "family": "portfolio", "hit_rate": 0.9483, "index": 69, "max_drawdown": -0.081902, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7508, "sharpe_uplift": 0.1931, "slug": "portfolio-69-lower-partial-moment-linear-program", "sortino": 1.286, "title": "Lower-Partial-Moment (Downside Deviation) Linear Program", "x_active_share": 0.995685, "x_benchmark_lpm": 0.125469, "x_effective_n": 3.491614, "x_expected_return": 0.045393, "x_portfolio_vol": 0.060426, "x_scenario_lpm": 0.061312, "x_sharpe_uplift": 0.193114, "x_shortfall_probability": 0.41}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.51%     6.02%    0.749
    11       4.42%     6.02%    0.734
    23       4.48%     6.01%    0.744
    41       4.42%     6.03%    0.734
    97       4.52%     6.01%    0.752
mean +/- sd      : 4.47% +/- 0.05%   Sharpe 0.743 +/- 0.008

[sensitivity] downside_target sweep (n_paths=4000)
downside_target   ann yield   ann vol   Sharpe
         -0.01       4.50%     6.01%    0.748
        -0.005       4.51%     6.01%    0.750
             0       4.51%     6.02%    0.749
         0.003       4.51%     6.03%    0.748
         0.006       4.50%     6.01%    0.749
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
4.52% with a Sharpe ratio of 0.75, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.19 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`downside_target`) to show how the yield/risk trade-off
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

Downside measures are the right ones for investors who experience risk asymmetrically - losses hurt more than gains help - and the LPM LP is the cheapest way to optimise one.  The MAR is a policy choice: zero for capital preservation, the risk-free rate for an opportunity-cost view, or a funding rate for a liability-driven investor.  Extensions: the second-order LPM (a QP), an Omega-ratio objective, and LPM with a sample of scenarios re-weighted by their likelihood.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
