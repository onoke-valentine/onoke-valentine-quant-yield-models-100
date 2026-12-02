# Convertible-Bond Arbitrage with Delta Hedging

**Model 39 of 100** · `Credit Derivative Optimization` · part of the
[quantitative yield model collection](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100).

Values ten convertible bonds as a risky straight bond plus a
conversion-ratio call on the stock (the Merton-Ingersoll decomposition), and
runs the classic convertible-arbitrage trade: buy the convertible, short the
model delta of the stock, finance at the risk-free rate. The hedged position
earns the credit spread on the bond floor net of the stock-borrow fee, plus
the gamma-scalping profit that arises because the market prices the embedded
option with a stale volatility that is too low for some issuers and too high
for others, minus default losses net of the short-stock gain and minus
credit-spread and realised-variance noise. A long-only mean-variance book
overweights the convertibles whose stale volatility is furthest below the
truth; the benchmark is the equal-weighted hedged book on identical stock and
default scenarios.

This is a complete, standalone, runnable repository. It answers one question:
**how much yield does the structure earn per unit of risk taken?**
`run_simulation.py` prints the annualised yield, annualised volatility,
Sharpe and Sortino ratios, 95% CVaR and expected maximum drawdown of the model
strategy *and* of a naive equal-weighted benchmark, so the risk-adjusted uplift
is visible in a single table.

## Mathematical formulation

**Decomposition.** Convertible $k$ has face $F$, annual coupon $c_k$, issuer
spread $s_k$, maturity $T$ and conversion ratio $\kappa_k = F/(S_0(1+\text{premium}_k))$.
With $K_k = F/\kappa_k$ the conversion price,

$$
V_k(S) = \underbrace{\sum_{i=1}^{T} c_k e^{-(r+s_k)i} + F e^{-(r+s_k)T}}_{\text{risky bond floor } B_k}
+ \kappa_k\, C(S, K_k, \sigma_k, r, T, q),
$$

the Black-Scholes call on the stock with volatility $\sigma_k$ (the equity
volatility is set equal to the firm's asset volatility of the shared universe)
and dividend yield $q$.  Its equity delta and gamma are
$\Delta_k = \kappa_k N(d_1)$ and $\Gamma_k = \kappa_k\phi(d_1)/(S\sigma_k\sqrt T)$.

**Market price.** The market runs the same formula with a stale volatility
$\sigma^{mkt}_k = m_k\sigma_k$ (times a market-wide scale), so $P^{mkt}_k = V_k(S_0; \sigma^{mkt}_k)$
and the mispricing is $V_k/P^{mkt}_k - 1$.

**Hedged carry (per unit of convertible value, per year).**
Credit carry on the bond floor net of the borrow fee on the short stock,
$c_k = s_k B_k/V_k - \beta\,\Delta_k\kappa_k S_0/V_k$; gamma scalping at the
true volatility against the market's,
$g_k = \tfrac12\Gamma_kS_0^2(\sigma_k^2 - \sigma_k^{mkt\,2})/V_k$, with
realised-variance noise $\tfrac12\Gamma_kS_0^2\sigma_k^2\sqrt{2h}\,\xi_k/V_k$;
spread noise $-D_s\max(\sigma_{floor}, \lambda_s s_k)(B_k/V_k)\sqrt h\,\eta_k$;
and default (Merton hazard $\lambda_k$ of the shared universe, one-factor
copula) costing $\ell_k = (1-R) - \delta\,\Delta_k\kappa_kS_0/V_k$, the loss
of the convertible net of the gain on the short stock.

**Allocation.** Long-only mean-variance on
$\mu_k = c_k + g_k - PD_k\ell_k$ with the one-factor residual covariance
$\rho\, vv^\top + (1-\rho)\,\mathrm{diag}(v^2)$, $v_k$ the root of the
variance and spread noise variances, plus the Bernoulli default variance.
The equal-weighted hedged book is simulated on the same scenarios.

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
| `horizon` | `1.0` | Calibration horizon of the structural model, in years. |
| `coupons` | `(5.0, 4.5, 4.0, 4.0, 3.5, 3.5, 3.0, 3.0, 2.5, 2.5)` | Annual coupon of every convertible, in percent of face. |
| `conversion_premium` | `(0.25, 0.2, 0.3, 0.15, 0.2, 0.25, 0.1, 0.15, 0.2, 0.1)` | Premium of the conversion price over the spot at issuance. |
| `face` | `100.0` | Face value redeemed at maturity (per bond). |
| `spot` | `100.0` | Stock price today (the convertibles are valued at the spot). |
| `maturity` | `4.0` | Remaining maturity of every convertible, in years. |
| `risk_free` | `0.03` | Continuously compounded risk-free rate used for financing and discounting. |
| `dividend_yield` | `0.0` | Continuous dividend yield of the underlying stock. |
| `market_vol_multiple` | `(0.7, 0.95, 0.75, 1.1, 0.8, 1.05, 0.85, 1.15, 0.9, 1.0)` | Ratio of the market's (stale) volatility estimate to the model's for every issuer. |
| `stale_scale` | `1.0` | Market-wide multiplier on the stale volatility estimates (1 = the base mispricing pattern). |
| `borrow_fee` | `0.005` | Annual stock-borrow fee paid on the short hedge. |
| `recovery` | `0.35` | Recovery of the convertible's face value in default. |
| `default_stock_drop` | `0.8` | Fraction of its value the stock loses in default (gained on the short hedge). |
| `spread_vol_mult` | `0.25` | Volatility of the credit spread as a multiple of its level. |
| `spread_floor_vol` | `0.01` | Floor on the credit-spread volatility (absolute). |
| `spread_duration` | `3.0` | Spread duration of the bond floor, in years. |
| `hedge_noise_scale` | `1.0` | Multiplier of the realised-variance noise of the gamma scalping (1 = continuous hedging). |
| `correlation` | `0.3` | One-factor default / asset-return correlation. |
| `default_correlation` | `0.18` | Asset correlation of the one-factor copula driving defaults. |
| `risk_aversion` | `4.0` | Mean-variance risk aversion. |
| `max_weight` | `0.35` | Long-only position cap per convertible. |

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
Convertible-Bond Arbitrage with Delta Hedging  [credit]
scenarios: 10000   periods: 60   seed: 7

                        ann yield   ann vol   Sharpe  Sortino     CVaR95      MaxDD
-----------------------------------------------------------------------------------
model strategy             +4.57%    +6.41%    0.712    0.983     -2.29%    -10.37%
benchmark (equal wt)       +1.86%    +3.58%    0.518    0.732     -1.69%     -6.09%
-----------------------------------------------------------------------------------
risk-adjusted uplift  : Sharpe +0.194   yield +2.71 bps   vol +2.83 bps
vs benchmark          : alpha +1.90% p.a.   beta 1.451
model diagnostics     : PD_annual=0.0960065, credit_carry=0.0609989, delta=0.462806, market_price=91.1093, mispricing=0.061386, model_value=96.6106, volgap_alpha=0.0122191
hit rate (positive yr): 92.2%
BENCHMARK_JSON {"alpha": 0.019042, "ann_vol": 0.064103, "ann_yield": 0.045662, "benchmark_ann_vol": 0.03584, "benchmark_ann_yield": 0.018572, "benchmark_cvar95": -0.016853, "benchmark_sharpe": 0.5182, "beta": 1.4509, "cvar95": -0.022941, "family": "credit", "hit_rate": 0.9215, "index": 39, "max_drawdown": -0.103651, "n_paths": 10000, "n_periods": 60, "seed": 7, "sharpe": 0.7123, "sharpe_uplift": 0.1941, "slug": "credit-39-convertible-bond-arbitrage-delta-hedge", "sortino": 0.9827, "title": "Convertible-Bond Arbitrage with Delta Hedging", "x_PD_annual": 0.096007, "x_credit_carry": 0.060999, "x_delta": 0.462806, "x_market_price": 91.109257, "x_mispricing": 0.061386, "x_model_value": 96.610595, "x_volgap_alpha": 0.012219}

[robustness] independent seeds (n_paths=4000)
  seed   ann yield   ann vol   Sharpe
     7       4.64%     6.36%    0.729
    11       4.63%     6.35%    0.729
    23       4.56%     6.40%    0.713
    41       4.69%     6.31%    0.743
    97       4.65%     6.38%    0.729
mean +/- sd      : 4.64% +/- 0.05%   Sharpe 0.729 +/- 0.011

[sensitivity] stale_scale sweep (n_paths=4000)
   stale_scale   ann yield   ann vol   Sharpe
          0.85       5.10%     6.43%    0.793
             1       4.64%     6.36%    0.729
          1.15       4.15%     6.40%    0.649
           1.3       3.57%     6.40%    0.559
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
4.57% with a Sharpe ratio of 0.71, against
1.86% and 0.52 for the benchmark — a
risk-adjusted uplift of +0.19 Sharpe points.**

The robustness block re-runs the model on five independent seeds to show the
Monte-Carlo sampling error of the estimate, and the sensitivity block sweeps
the model's key knob (`stale_scale`) to show how the yield/risk trade-off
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

The decomposition ignores the issuer's soft-call and the
holder's put, and values the bond floor at the issuer's spread while the
option is valued at the risk-free rate, so the floor-plus-call upper bound is
only exact away from deep conversion. The market's volatility estimate is
assumed to stay stale over the horizon, which is what makes the gamma-scalping
profit a persistent premium rather than a one-off convergence trade.

## License

MIT © 2026 Onoke Valentine — see [LICENSE](LICENSE).
