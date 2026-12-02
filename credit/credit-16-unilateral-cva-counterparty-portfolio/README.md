# Unilateral CVA Counterparty Portfolio

**Model 16 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Sizes a portfolio of derivative contracts across counterparties after
charging each one its unilateral credit valuation adjustment. The expected
exposure profile of every contract is integrated against the counterparty's
default probability to give a CVA per unit of notional, and notional is then
allocated where the fee income net of CVA is best per unit of counterparty
risk.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Counterparty credit valuation adjustment.** With expected exposure
$EE_k(t)$, loss given default $\delta$ and survival probability $Q_k(t)$ the
unilateral CVA of counterparty $k$ is the discounted expected loss,

$$
\mathrm{CVA}_k = \delta \int_0^T EE_k(t)\,dQ_k(t)
\;\approx\; \delta \sum_{j=1}^{T} EE_k(t_j)\big[Q_k(t_{j-1}) - Q_k(t_j)\big],
$$

where $Q_k(t) = e^{-\lambda_k t}$ and the intensity is implied by the
counterparty's CDS spread $s_k$ through the recovery-of-par relation
$\lambda_k = -\tfrac{1}{\tau}\ln\big[(e^{-s_k\tau} - \delta)/\delta\big]$ ... for
$\delta$ the loss given default, i.e. $e^{-s_k\tau} = (1-\delta) + \delta e^{-\lambda_k\tau}$.

**Exposure profile.** For a forward-like contract the expected exposure grows
with the square root of time, $EE_k(t) = \sigma_k\sqrt t$, with $\sigma_k$ the
annual volatility of the underlying.

**Defaultable yield.** A contract earning a fee $y_k$ per year pays it only until
the counterparty defaults, so its expected fee income is $y_k D_k$ with the
expected survival fraction

$$
D_k = \frac{\mathbb E[\min(\tau_k, T)]}{T} = \frac{1 - e^{-\lambda_k T}}{\lambda_k T},
$$

and its CVA-adjusted net yield is $y_k D_k - \mathrm{CVA}_k/T$. The book is
allocated by long-only mean-variance on $\mu_k = (y_k D_k - \mathrm{CVA}_k/T)h$
with the one-factor counterparty default covariance
$\Sigma = \rho\,\mathbf s\mathbf s^\top + (1-\rho)\mathrm{diag}(\mathbf s^2)$,
$s_k = \delta\,EE_k(T)\sqrt{\bar p_k}$ and $\bar p_k = (1-e^{-\lambda_k T})/T$ the
average default probability per period.

**Simulation.** Default times are drawn once per scenario from the one-factor
Gaussian copula, $u_k = \Phi(\sqrt\rho\, y + \sqrt{1-\rho}\,\epsilon_k)$,
$\tau_k = -\ln(1-u_k)/\lambda_k$; a contract earns its fee while alive and loses
$\delta\,EE_k(\tau_k)$ when it defaults, so the expected simulated loss equals
the CVA charge.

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
| `horizon` | `1.0` | Maturity of the counterparty contracts, in years; the expected exposure is integrated over this horizon. |
| `counterparty_spreads` | `(3.2, 1.45, 6.8, 2.1, 9.4, 0.95, 4.6, 1.8)` | CDS spread of each counterparty, in percent. |
| `exposure_vols` | `(0.18, 0.11, 0.25, 0.15, 0.32, 0.07, 0.21, 0.13)` | Annual volatility of the derivative exposure of each counterparty. |
| `contract_yields` | `(1.85, 1.05, 3.4, 1.4, 4.1, 0.7, 2.3, 1.2)` | Annual fee/carry earned on each counterparty's contract, in percent. |
| `cva_lgd` | `0.6` | Loss given default of the bank on counterparty exposure. |
| `correlation` | `0.2` | One-factor correlation of counterparty defaults. |
| `mtm_vol` | `0.01` | Annual volatility of residual mark-to-market noise. |
| `risk_aversion` | `10.0` | Mean-variance risk aversion. |
| `max_weight` | `0.3` | Long-only position cap per counterparty. |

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
Unilateral CVA Counterparty Portfolio  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +0.75%    +1.25%    0.598    0.862     -0.82%     -2.13%
benchmark (equal wt)       +0.64%    +1.88%    0.339    0.407     -1.41%     -4.04%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.259   yield +0.11 bps   vol -0.63 bps
vs benchmark          : alpha +0.51% p.a.   beta 0.376
model diagnostics     : CVA_weighted=0.0141526, fee_weighted=0.0110695, net_yield_weighted=0.00745823
hit rate (positive yr): 86.5%
BENCHMARK_JSON {"alpha": 0.005057, "ann_vol": 0.012482, "ann_yield": 0.007463, "benchmark_ann_vol": 0.01883, "benchmark_ann_yield": 0.006378, "benchmark_cvar95": -0.014096, "benchmark_sharpe": 0.3387, "beta": 0.3758, "cvar95": -0.008222, "family": "credit", "hit_rate": 0.865, "index": 16, "max_drawdown": -0.021295, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.5979, "sharpe_uplift": 0.2592, "slug": "credit-16-unilateral-cva-counterparty-portfolio", "sortino": 0.8621, "title": "Unilateral CVA Counterparty Portfolio", "x_CVA_weighted": 0.014153, "x_fee_weighted": 0.011069, "x_net_yield_weighted": 0.007458}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       0.75%     1.25%    0.600
    11       0.74%     1.24%    0.593
    23       0.72%     1.26%    0.576
    41       0.73%     1.25%    0.581
    97       0.75%     1.24%    0.606
mean +/- sd      : 0.74% +/- 0.01%   Sharpe 0.591 +/- 0.013

[sensitivity] cva_lgd sweep (n_paths=4000)
       cva_lgd   ann yield   ann vol   Sharpe
           0.3       0.74%     1.22%    0.611
           0.6       0.75%     1.25%    0.600
           0.9       0.75%     1.29%    0.577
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
0.75% with a Sharpe ratio of 0.60, against
0.64% and 0.34 for the benchmark — a
risk-adjusted uplift of +0.26 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cva_lgd`) to show how the yield/risk trade-off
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
