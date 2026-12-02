# Constant-Proportion Portfolio Insurance (CPPI)

**Model 84 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Black-Jones' portfolio insurance executed dynamically: wealth
is split each month between a risky inverse-volatility sleeve and cash so
that the risky exposure equals a multiple of the cushion above a floor that
grows at the cash rate.  The rule guarantees the floor at horizon in
expectation while retaining upside participation, and its path-wise
risk-adjusted yield is benchmarked against the equal-weighted naive book on
the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Floor and cushion.**  With initial wealth normalised to 1, a floor
$F_t = f\,(1 + r_{\mathrm{cash}}h)^{t}$ with floor fraction $f < 1$ grows at
the cash rate; the cushion is $C_t = V_t - F_t$.

**Rule.**  Each period the risky exposure is a multiple $m$ of the cushion,
capped at current wealth (no leverage):

$$
E_t \;=\; \min\{m\,C_t,\; V_t\},\qquad
\mathbf{w}_t \;=\; \frac{E_t}{V_t}\,\mathbf{w}_{\mathrm{risky}}
   \;+\; \Big(1 - \frac{E_t}{V_t}\Big)\,\mathbf{e}_{\mathrm{cash}},
$$

with $\mathbf{w}_{\mathrm{risky}}$ the inverse-volatility weights of the
seven risky asset classes.  Wealth then evolves as
$V_{t+1} = V_t\,(1 + \mathbf{w}_t^{\top}\mathbf{R}_{t+1})$.

**Properties.**  The multiplier $m$ governs the convexity: larger $m$ buys
more participation in rallies and faster de-risking in sell-offs.  Because
the floor compounds at the cash rate and exposure never exceeds wealth, the
terminal wealth stays above $F_T$ whenever the cash sleeve is available —
the insurance property — while the Sharpe ratio reflects the cost of the
guarantee.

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
| `risk_aversion` | `4.0` | Unused by the rule (kept for harness compatibility). |
| `max_weight` | `0.4` | Unused by the rule (kept for harness compatibility). |
| `floor_fraction` | `0.8` | Floor as a fraction of initial wealth, growing at the cash rate. |
| `multiplier` | `3.0` | Risky exposure as a multiple of the cushion. |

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
Constant-Proportion Portfolio Insurance (CPPI)  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.89%    +7.46%    0.655    1.079     -1.52%    -10.66%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.914     -4.32%    -16.42%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.098   yield -1.36 bps   vol -3.74 bps
vs benchmark          : alpha +0.82% p.a.   beta 0.635
model diagnostics     : exposure_mean=0.660532
hit rate (positive yr): 91.8%
BENCHMARK_JSON {"alpha": 0.008215, "ann_vol": 0.074613, "ann_yield": 0.048906, "benchmark_ann_vol": 0.112005, "benchmark_ann_yield": 0.062469, "benchmark_cvar95": -0.043247, "benchmark_sharpe": 0.5577, "beta": 0.6352, "cvar95": -0.015229, "family": "portfolio", "hit_rate": 0.9184, "index": 84, "max_drawdown": -0.10658, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6555, "sharpe_uplift": 0.0977, "slug": "portfolio-84-cppi", "sortino": 1.0789, "title": "Constant-Proportion Portfolio Insurance (CPPI)", "x_exposure_mean": 0.660532}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.89%     7.45%    0.657
    11       4.76%     7.43%    0.641
    23       4.85%     7.45%    0.650
    41       4.74%     7.47%    0.635
    97       4.92%     7.47%    0.659
mean +/- sd      : 4.83% +/- 0.08%   Sharpe 0.648 +/- 0.010

[sensitivity] multiplier sweep (n_paths=4000)
    multiplier   ann yield   ann vol   Sharpe
             1       3.48%     4.70%    0.741
             2       4.22%     5.86%    0.720
             3       4.89%     7.45%    0.657
             5       5.45%     9.05%    0.602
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
4.89% with a Sharpe ratio of 0.66, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`multiplier`) to show how the yield/risk trade-off
moves.

## Repository layout

| File | Purpose |
| --- | --- |
| `model.py` | The model: parameters, `simulate()` with the model-specific mathematics, and the shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver: base case, multi-seed robustness, one-way sensitivity sweep. |
| `tests/test_model.py` | `6` pytest tests covering reproducibility, finiteness, feasibility and model-specific behaviour. |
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
