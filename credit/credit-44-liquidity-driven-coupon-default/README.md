# Liquidity-Driven Coupon Default

**Model 44 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Prices default risk on the ten-name universe with a liquidity-based
structural model in the spirit of Kim, Ramaswamy and Sundaresan: every
firm pays the coupon on its debt out of a cash buffer that its assets
replenish with a noisy cash flow, and it defaults the moment the buffer is
exhausted, even though its assets still exceed its debt; at maturity only
the asset value plus whatever buffer is left is available to repay the
face value. The model computes each name's default probability by
simulating the asset value and the buffer jointly; the market quotes every
name from the Merton distance to default, which ignores the liquidity
channel altogether. Firms with a coupon burden above their cash
generation and a thin buffer are far riskier than their distance to
default suggests, while cash-generative firms with large reserves are
safer, so the long-only mean-variance book underweights the former and
overweights the latter; the benchmark is the equal-weighted book on
identical Gaussian-copula scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**The firm.** Asset value $V_t$ follows geometric Brownian motion with drift $\mu$ and
volatility $\sigma$; the debt has face value $F$, coupon rate $c$ and matures at $T$.
Each year the assets generate cash $\delta V_t$ and the coupon costs $cF$, both as a
fraction of the initial asset value; the cash buffer $B_t$ evolves as
$dB_t = (\delta V_t - cF)\,dt + \sigma_c\,dW^c_t$ from $B_0$, with $\sigma_c$ the
volatility of the cash flow. The firm defaults the first time $B_t$ hits zero: it
cannot pay the coupon although $V_t > F$. At maturity it repays $F$ out of $V_T + B_T$
and defaults if that falls short.

**Default probability.** The probability $P_k = \mathbb{P}[\tau_k \le T]$ is computed by
simulating the pair $(V_t, B_t)$ monthly and is converted to a constant hazard
$\lambda_k = -\ln(1 - P_k)/T$. With $\delta = c = B_0 = 0$ the buffer stays at zero, the
liquidity channel is switched off and the model collapses to the Merton probability
$\Phi(-b)$, $b = (\ln(1/F) + (\mu - \sigma^2/2)T)/(\sigma\sqrt T)$. The coupon burden
$\delta - cF$ is the drift of the buffer: a negative drift makes exhaustion a matter of
time, a positive one lets the reserve grow and protects the maturity repayment too.

**Pricing.** The market pays $s_k = \delta_{lgd}\, P^{Merton}_k (1+\pi)$ per year with the
Merton probability of the same maturity; the model's expected loss uses $P_k$. Names with
$P_k/P^{Merton}_k < 1+\pi$ are cheap to the model, names above it are rich.

**Allocation.** Long-only mean-variance on the per-name expected excess return with the
one-factor Gaussian-copula covariance of the defaults and mark-to-market noise; the
benchmark is the equal-weighted book.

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
| `spreads` | `(11.0, 8.4, 7.5, 5.2, 4.4, 3.1, 2.0, 1.4, 0.9, 0.6)` | Annual credit spread of each obligor, in percent (11.0 = 11%). |
| `asset_vols` | `(0.45, 0.38, 0.32, 0.27, 0.25, 0.22, 0.18, 0.15, 0.12, 0.1)` | Asset-value volatility of each obligor. |
| `leverage` | `(0.54, 0.66, 0.66, 0.71, 0.67, 0.73, 0.72, 0.77, 0.78, 0.83)` | Debt face value over asset value of each obligor. |
| `asset_drift` | `0.04` | Drift of the asset-value process. |
| `horizon` | `1.0` | Horizon of the Merton default probability, in years. |
| `lgd` | `0.45` | Loss given default. |
| `correlation` | `0.18` | One-factor default / asset-return correlation. |
| `mtm_vol` | `0.03` | Annual volatility of mark-to-market spread noise. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion (higher = more diversified). |
| `max_weight` | `0.35` | Long-only position cap per obligor. |
| `coupon_rate` | `(5.0, 4.0, 5.0, 6.0, 4.0, 5.0, 4.0, 4.0, 4.0, 4.0)` | Annual coupon rate on each obligor's debt, in percent of face value. |
| `payout_ratio` | `(4.0, 4.0, 4.5, 3.3, 4.2, 2.6, 1.9, 2.1, 2.0, 2.3)` | Cash the firm generates each year from its assets, in percent of asset value. |
| `cash_buffer` | `(0.08, 0.08, 0.08, 0.08, 0.1, 0.07, 0.06, 0.06, 0.06, 0.06)` | Cash reserve of each obligor at the start, as a fraction of asset value. |
| `cashflow_vol` | `0.02` | Annual volatility of the firm's cash flow, as a fraction of asset value. |
| `debt_maturity` | `2.0` | Maturity of the debt, in years. |
| `liq_paths` | `40000` | Monte-Carlo paths of the liquidity model per obligor. |
| `liq_seed` | `11` | Random seed of the liquidity model. |
| `risk_premium` | `0.5` | Risk premium the market adds to the Merton expected loss of every name. |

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
Liquidity-Driven Coupon Default  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +3.89%    +6.10%    0.638    0.781     -3.63%    -11.06%
benchmark (equal wt)       +1.42%    +4.85%    0.293    0.367     -3.64%     -9.54%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.345   yield +2.47 bps   vol +1.25 bps
vs benchmark          : alpha +2.54% p.a.   beta 0.970
model diagnostics     : illiquid_share_weighted=0.000969644, liquidity_PD_weighted=0.122145, merton_PD_weighted=0.194962, pd_ratio_weighted=0.594043, spread_carry=0.069685
hit rate (positive yr): 88.0%
BENCHMARK_JSON {"alpha": 0.025407, "ann_vol": 0.060977, "ann_yield": 0.038914, "benchmark_ann_vol": 0.048471, "benchmark_ann_yield": 0.014194, "benchmark_cvar95": -0.036385, "benchmark_sharpe": 0.2928, "beta": 0.9698, "cvar95": -0.036331, "family": "credit", "hit_rate": 0.88, "index": 44, "max_drawdown": -0.110637, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.6382, "sharpe_uplift": 0.3453, "slug": "credit-44-liquidity-driven-coupon-default", "sortino": 0.7813, "title": "Liquidity-Driven Coupon Default", "x_illiquid_share_weighted": 0.00097, "x_liquidity_PD_weighted": 0.122145, "x_merton_PD_weighted": 0.194962, "x_pd_ratio_weighted": 0.594043, "x_spread_carry": 0.069685}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       3.89%     6.13%    0.635
    11       3.91%     6.06%    0.645
    23       3.90%     6.11%    0.638
    41       3.91%     6.10%    0.641
    97       3.88%     6.12%    0.634
mean +/- sd      : 3.90% +/- 0.01%   Sharpe 0.639 +/- 0.004

[sensitivity] cashflow_vol sweep (n_paths=4000)
  cashflow_vol   ann yield   ann vol   Sharpe
          0.01       3.91%     6.01%    0.650
          0.02       3.89%     6.13%    0.635
          0.03       3.59%     6.10%    0.588
          0.05       1.45%     7.71%    0.188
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
3.89% with a Sharpe ratio of 0.64, against
1.42% and 0.29 for the benchmark — a
risk-adjusted uplift of +0.35 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`cashflow_vol`) to show how the yield/risk trade-off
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

The liquidity model is simulated monthly with a fixed number of paths
per obligor and cached per parameter set, so the hazard rates are
deterministic for a given configuration. With no coupon, no payout and no
reserve the buffer stays at zero and only the maturity test remains,
which is the Merton probability.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
