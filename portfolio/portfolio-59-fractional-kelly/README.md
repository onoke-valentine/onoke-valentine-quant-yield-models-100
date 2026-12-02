# Fractional-Kelly Portfolio

**Model 59 of 100** · `Portfolio Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/quant-yield-models-100).

Blends the full Kelly growth-optimal book with the cash-like
asset: the risky sleeve receives a fraction f of capital, the remainder earns
the cash return.  Half-Kelly and its neighbours cut the exponential growth
rate only marginally while removing most of the full-Kelly drawdown — the
classic practical answer to Kelly's aggressiveness.  Benchmarked against the
equal-weighted naive book on the same scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Fractional blending.**  Let $\mathbf{w}^{\ast}$ solve the capped Kelly
programme of the growth-optimal model and let $f \in (0, 1]$ be the Kelly
fraction.  The implemented book is

$$
\mathbf{w} \;=\; f\,\mathbf{w}^{\ast} + (1 - f)\,\mathbf{e}_{\text{cash}},
$$

where $\mathbf{e}_{\text{cash}}$ is the unit vector of the cash-like asset,
so the risky exposure is scaled by $f$ and the balance compounds at the cash
rate.

**Growth-drawdown trade-off.**  For small $f$ the growth rate is
approximately quadratic in $f$, $G(f) \approx f\,G^{\ast} -
\tfrac{1}{2}f(1-f)\,\sigma_g^2$, while drawdowns scale linearly with $f$:
half-Kelly retains roughly three-quarters of the growth with half the
variance.  The sensitivity sweep over $f$ exhibits exactly this curvature.

**Risk-adjusted yield.**  The blended weights are held over the horizon and
the annualised Sharpe ratio is compared with the equal-weight benchmark on
identical simulated shocks.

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
| `max_weight` | `0.3` | Position cap tempering the full-Kelly solution. |
| `estimation_scenarios` | `4000` | Size of the scenario sample the log-growth objective is estimated on. |
| `kelly_fraction` | `0.5` | Fraction of capital in the risky Kelly sleeve (0.5 = half-Kelly). |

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
Fractional-Kelly Portfolio  [portfolio]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +5.83%    +8.81%    0.661    1.110     -2.57%    -12.37%
benchmark (equal wt)       +6.25%   +11.20%    0.558    0.915     -4.27%    -16.39%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.103   yield -0.42 bps   vol -2.39 bps
vs benchmark          : alpha +1.01% p.a.   beta 0.756
model diagnostics     : active_share=0.9, expected_return=0.05975, kelly_fraction=0.5, log_growth=0.0494681, portfolio_vol=0.0884966
hit rate (positive yr): 92.0%
BENCHMARK_JSON {"alpha": 0.010116, "ann_vol": 0.088126, "ann_yield": 0.058283, "benchmark_ann_vol": 0.11203, "benchmark_ann_yield": 0.062512, "benchmark_cvar95": -0.042695, "benchmark_sharpe": 0.558, "beta": 0.7562, "cvar95": -0.025672, "family": "portfolio", "hit_rate": 0.9205, "index": 59, "max_drawdown": -0.123688, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6614, "sharpe_uplift": 0.1034, "slug": "portfolio-59-fractional-kelly", "sortino": 1.1101, "title": "Fractional-Kelly Portfolio", "x_active_share": 0.9, "x_expected_return": 0.05975, "x_kelly_fraction": 0.5, "x_log_growth": 0.049468, "x_portfolio_vol": 0.088497}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       5.89%     8.81%    0.668
    11       5.75%     8.81%    0.653
    23       5.79%     8.80%    0.658
    41       5.70%     9.70%    0.588
    97       5.86%     8.82%    0.664
mean +/- sd      : 5.80% +/- 0.08%   Sharpe 0.646 +/- 0.033

[sensitivity] kelly_fraction sweep (n_paths=4000)
kelly_fraction   ann yield   ann vol   Sharpe
          0.25       4.39%     5.91%    0.742
           0.5       5.89%     8.81%    0.668
          0.75       7.28%    12.17%    0.598
             1       8.58%    15.70%    0.546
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
5.83% with a Sharpe ratio of 0.66, against
6.25% and 0.56 for the benchmark — a
risk-adjusted uplift of +0.10 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`kelly_fraction`) to show how the yield/risk trade-off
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
