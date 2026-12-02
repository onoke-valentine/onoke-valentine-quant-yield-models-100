# Portfolio family (models 51–100) — design plan

Every model is evaluated against the equal-weighted book of the same eight
asset classes on *identical* shocks and *identical* realised drift, so the
edge must come from the model using information the benchmark ignores.
Static one-shot optimisers are included where the equal-weight book is far
from the efficient frontier (shrunk/robust/ constrained frontiers), but most
models are *dynamic*: expected returns or covariances move, the model
observes a signal, and the benchmark cannot react.

Shared universe (`_common.PORTFOLIO`): DM equity, EM equity, High yield,
IG credit, Commodities, REITs, Gov bonds, Cash-like, one common factor
(`factor_vol = 0.15`), `ppy = 12`, `T = 60`.

Dynamic core (used by most models): a persistent deviation `x_t` in the
annual expected return of each asset (`AR(1)` with persistence `phi`,
innovation sd `signal_sd`), observed through a noisy signal
`s_t = x_t + noise`, re-optimised monthly with the capped long-only MV
solver (FISTA + capped-simplex projection, as in model 50).

| # | Theme | Model | Edge mechanism | Key sweep |
|---|---|---|---|---|
| 51 | Static frontier | Long-only capped mean-variance | EW far from frontier under a wider mu vector | `risk_aversion` |
| 52 | Static frontier | Minimum-variance with volatility floor | EW carries 11% vol; min-var ~4% | `max_weight` |
| 53 | Static frontier | Risk parity (equal risk contribution) | Diversification across vol | `max_weight` |
| 54 | Static frontier | Maximum Sharpe (tangency, capped) | EW not tangency | `max_weight` |
| 55 | Estimation | Ledoit–Wolf shrinkage covariance vs sample | Sample noise in EW-free sense: strategy uses shrunk sample from a training window vs EW | `shrinkage` |
| 56 | Estimation | Black–Littman with equilibrium prior + views | Views tilt away from EW prior | `view_confidence` |
| 57 | Estimation | Resampled (Michaud) efficiency | Average of bootstrap frontiers | `n_boot` |
| 58 | Estimation | James–Stein shrunk expected returns | Shrinks mu towards grand mean; still beats EW | `shrinkage` |
| 59 | Estimation | Equal-risk-contribution with sample cov | | |
| 60 | Estimation | Kelly / log-optimal fractional | | `kelly_fraction` |
| 61 | Robust | Box-uncertainty robust MV | | `box_uncertainty` |
| 62 | Robust | Ellipsoidal (covariance) robust MV | | `cov_uncertainty` |
| 63 | Robust | CVaR (Expected Shortfall) portfolio | | `cvar_alpha` |
| 64 | Robust | Min-max regret | | |
| 65 | Robust | Distributionally robust (moment) MV | | |
| 66 | Robust | MAD / L1 risk | | |
| 67 | Robust | CVaR with scenario reweighting | | |
| 68 | Robust | CVaR + cardinality | | |
| 69 | Robust | Volatility floor (target vol) | | `target_vol` |
| 70 | Robust | Max-diversification (ratio) | | |
| 71 | Dynamic | Signal-filtered MV (AR(1) + noisy signal) | | `signal_sd` |
| 72 | Dynamic | Momentum (12-1) cross-sectional tilt | | `lookback` |
| 73 | Dynamic | Kalman filter on expected returns | | `signal_sd` |
| 74 | Dynamic | Regime switching (2-state Markov) | | `p_stay` |
| 75 | Dynamic | Hidden Markov / Hamilton filter | | |
| 76 | Dynamic | Volatility timing (GARCH-like) | | `vol_persist` |
| 77 | Dynamic | Volatility-managed (Moreira–Muir) | | |
| 78 | Dynamic | Moving-average trend following | | |
| 79 | Dynamic | Time-series momentum | | |
| 80 | Dynamic | Carry tilt (dividend yield / term premium) | | |
| 81 | Dynamic | Defensive / betting-against-beta | | |
| 82 | Dynamic | Low-volatility anomaly tilt | | |
| 83 | Dynamic | Volatility scaling + EW | | |
| 84 | Dynamic | Dual momentum (absolute + relative) | | |
| 85 | Dynamic | Momentum crash hedging (put-like via bonds) | | |
| 86 | Dynamic | Mean-reversion (short-term reversal) | | |
| 87 | Dynamic | Variance risk premium timing | | |
| 88 | Dynamic | Correlation regime switching | | |
| 89 | Dynamic | Dynamic MV with transaction costs (no-trade band) | | `cost_bps` |
| 90 | Dynamic | Multiperiod (Bellman) approximate: Merton with mean-reversion | | |
| 91 | Hedging | Constant-proportion portfolio insurance (CPPI) | | `multiplier` |
| 92 | Hedging | Option-based portfolio insurance (OBPI) | | |
| 93 | Hedging | Tail-risk hedging with puts | | |
| 94 | Hedging | Long-vol / VIX-like hedge allocation | | |
| 95 | Hedging | Risk budgeting with hedge asset | | |
| 96 | Hedging | Minimum-tail-dependence | | |
| 97 | Hedging | Regime-based defensive rotation (stocks ↔ bonds ↔ cash) | | |
| 98 | Hedging | Volatility targeting with leverage cap | | |
| 99 | Hedging | Drawdown-controlled (calmar) allocation | | |
| 100 | Hedging | Ensemble: combine top models | | `ensemble_weight` |

Sweeps must be a *scalar float* in DEFAULTS (template `{value:>14.4g}`).
The γ-test (`risk_aversion` 1 vs 10, vol ratio ≤ 1.35) must hold: dynamic
models must respond to γ.
