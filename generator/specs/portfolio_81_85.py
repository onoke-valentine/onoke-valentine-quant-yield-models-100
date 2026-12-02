"""Portfolio Optimization — models 81 to 85.

Moving-average trend following, volatility targeting, risk budgeting with
explicit variance budgets, constant-proportion portfolio insurance and a
stop-loss drawdown control.  The last two are genuinely dynamic: their
weights evolve path by path with the simulated wealth.
"""
from __future__ import annotations

from _common import (
    BASE,
    BASE_DOC,
    MV_LONG_ONLY,
    PORTFOLIO,
    PORTFOLIO_DOC,
    PORT_CORE,
    PORT_SIM2,
    QP_SLSQP,
)

PF = {**BASE, **PORTFOLIO}
PF_DOC = {**BASE_DOC, **PORTFOLIO_DOC}

# inverse-volatility budgets of the eight asset classes (sum to 1)
_BUDGETS = tuple(round(x, 4) for x in (
    0.0528, 0.0487, 0.0745, 0.0845, 0.1056, 0.1408, 0.2113, 0.2818,
))


def _signal_helper() -> str:
    return r'''
def _signal_sample(p, rng, S, H):
    """(S, H, K) synthetic monthly histories from the one-factor model."""
    mu, vols, betas, idio = _asset_inputs(p)
    h = 1.0 / float(p.ppy)
    common = float(p.factor_vol) * np.sqrt(h) * rng.standard_normal((S, H))
    P = mu[None, None, :] * h + betas[None, None, :] * common[:, :, None]
    for k in range(mu.size):
        P[:, :, k] += idio[k] * np.sqrt(h) * rng.standard_normal((S, H))
    return P
'''


SPECS = [
    # ------------------------------------------------------------------ 81
    dict(
        index=81,
        family="portfolio",
        slug="moving-average-trend-following",
        title="Moving-Average Trend-Following Portfolio",
        summary="""The classic dual moving-average rule applied asset by asset:
an asset is held only while its short moving average of trailing returns sits
above its long one, at inverse-volatility weights, with the balance in the
cash-like asset.  Trend filters of this family are the workhorse of
managed-futures programmes, and the rule's crash-protection — automatic exit
into cash when trends break — is exactly what the simulation exercises.
Benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Filter.**  On the synthetic history of $H$ monthly returns, define for each
asset the short and long moving averages of returns

$$
\mathrm{MA}^{\mathrm{fast}}_k = \frac{1}{n_f}\sum_{t=H-n_f+1}^{H} R_{t,k},
\qquad
\mathrm{MA}^{\mathrm{slow}}_k = \frac{1}{H}\sum_{t=1}^{H} R_{t,k},
$$

path-averaged across the simulated histories.  Asset $k$ is *in market* when
$\mathrm{MA}^{\mathrm{fast}}_k > \mathrm{MA}^{\mathrm{slow}}_k$.

**Rule.**

$$
w_k \;=\;
\frac{\mathbf{1}\{k \text{ in market}\}/\sigma_k}
     {\sum_j \mathbf{1}\{j \text{ in market}\}/\sigma_j},
\qquad
w_{\mathrm{cash}} \;=\; 1 - \sum_{k \ne \mathrm{cash}} w_k,
$$

so held assets are volatility-scaled and the uninvested balance compounds at
the cash rate.  A short average above a long average is the simplest
consistent detector of a positive drift; when it flips, the position is
funded to cash until the trend re-establishes.

**Risk-adjusted yield.**  The trend weights are held over the simulated
horizon; the realised Sharpe ratio is compared with the equal-weight
benchmark on identical shocks.
""",
        defaults={**PF, "signal_paths": 200, "fast_window": 3, "slow_window": 10},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "signal_paths": "Number of synthetic history paths averaged for the filter.",
                    "fast_window": "Length of the short moving average, in months.",
                    "slow_window": "Length of the long moving average, in months."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("fast_window", [2, 3, 5, 8]),
        code=PORT_CORE + PORT_SIM2 + _signal_helper() + r'''
def optimal_weights(p, rng):
    """Inverse-volatility weights of the assets whose fast MA exceeds the slow MA."""
    P = _signal_sample(p, rng, int(p.signal_paths), int(p.slow_window))
    fast = P[:, -int(p.fast_window):, :].mean(axis=(0, 1))
    slow = P.mean(axis=(0, 1))
    vols = _asset_inputs(p)[1]
    K = fast.size
    in_market = fast > slow
    w = np.zeros(K)
    if in_market.any():
        inv = in_market / np.maximum(vols, 1e-12)
        w = inv / inv.sum()
    w[-1] += max(0.0, 1.0 - w.sum())
    return w


def simulate(p, rng):
    """Trend-following weights held over the horizon vs equal weight."""
    w = optimal_weights(p, rng)
    return _outcome_paths(p, rng, w, {"n_long": float(np.sum(w[:-1] > 1e-9))})
''',
    ),
    # ------------------------------------------------------------------ 82
    dict(
        index=82,
        family="portfolio",
        slug="volatility-targeting",
        title="Volatility-Targeting Overlay",
        summary="""Takes the mean-variance book and rescales it to a fixed annual
volatility target: when the optimised book is riskier than the target the
excess is parked in the cash-like asset, when it is safer the full risk
budget is deployed.  Constant-volacity overlays are the standard
risk-management layer on top of any allocation model, and here they
deliberately trade a little yield for a tightly controlled risk profile.
Benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**Overlay.**  Let $\mathbf{w}_{\mathrm{MV}}$ be the long-only mean-variance
weights and $\sigma_p = \sqrt{\mathbf{w}_{\mathrm{MV}}^{\top}\Sigma\,
\mathbf{w}_{\mathrm{MV}}}$ their annualised volatility.  The overlay scales
the risky book to the target $\sigma^{\ast}$ without leverage:

$$
c \;=\; \min\!\Big(1,\; \frac{\sigma^{\ast}}{\sigma_p}\Big),
\qquad
\mathbf{w} \;=\; c\,\mathbf{w}_{\mathrm{MV}} \;+\; (1 - c)\,\mathbf{e}_{\mathrm{cash}}.
$$

**Effect.**  When $c < 1$ the book's volatility is approximately
$\sigma^{\ast}$ (cash being nearly volatility-free), so the realised Sharpe
ratio is preserved while the yield scales down with $c$ — the trade every
volatility-targeting mandate makes.  Because $c$ is capped at 1, the overlay
never leverages up in calm regimes.

**Risk-adjusted yield.**  The scaled weights are held over the simulated
horizon and compared with the equal-weight benchmark on identical shocks.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40, "target_vol": 0.10},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion of the underlying book.",
                    "max_weight": "Long-only position cap per asset class.",
                    "target_vol": "Annualised volatility the overlay scales the book to."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=True,
        sweep=("target_vol", [0.06, 0.08, 0.10, 0.14]),
        code=MV_LONG_ONLY + PORT_CORE + PORT_SIM2 + r'''
def scaled_weights(p):
    """Mean-variance book scaled to the volatility target, balance in cash."""
    w_mv = optimal_weights(p)
    sigma_p = float(np.sqrt(w_mv @ _covariance(p) @ w_mv))
    c = min(1.0, float(p.target_vol) / max(sigma_p, 1e-12))
    w = c * w_mv
    w[-1] += 1.0 - c
    return w


def simulate(p, rng):
    """Volatility-targeted book held over the horizon vs equal weight."""
    w = scaled_weights(p)
    w_mv = optimal_weights(p)
    sigma_p = float(np.sqrt(w_mv @ _covariance(p) @ w_mv))
    c = min(1.0, float(p.target_vol) / max(sigma_p, 1e-12))
    return _outcome_paths(p, rng, w, {"scale": c})
''',
    ),
    # ------------------------------------------------------------------ 83
    dict(
        index=83,
        family="portfolio",
        slug="risk-budgeting-var-budgets",
        title="Risk-Budgeting Portfolio (Variance Budgets)",
        summary="""Generalises risk parity to *heterogeneous* risk budgets: each
asset class is assigned an explicit share of portfolio variance — here
inverse-volatility budgets — and weights solve the log-barrier programme
whose first-order condition delivers exactly those risk contributions.  The
rule lets a mandate express risk appetite directly in variance terms and its
risk-adjusted yield is benchmarked against the equal-weighted naive book on
the same scenarios.""",
        math=r"""
**Budgets.**  A budget vector $\mathbf{b} > 0$ with
$\mathbf{1}^{\top}\mathbf{b} = 1$ assigns asset $k$ the share $b_k$ of
portfolio variance, i.e. requires the risk contributions
$\mathrm{RC}_k = w_k(\Sigma\mathbf{w})_k$ to satisfy
$\mathrm{RC}_k = b_k\,\sigma_p^2$.

**Programme.**  The budgeted weights are the normalised solution of

$$
\min_{\mathbf{w} > 0}\;
\frac{1}{2}\,\mathbf{w}^{\top}\Sigma\mathbf{w}
   - \sum_{k=1}^{K} b_k \ln w_k,
$$

whose first-order condition
$\Sigma\mathbf{w} = \mathbf{b}/\mathbf{w}$ implies
$w_k(\Sigma\mathbf{w})_k = b_k$ for every $k$ — the requested risk budgets,
up to the common scale fixed by $\sum_k w_k = 1$.  Equal budgets recover
equal risk contribution; the default inverse-volatility budgets tilt the
risk budget towards the low-volatility asset classes, exactly between equal
weighting and full risk parity.

**Risk-adjusted yield.**  The budgeted weights are held over the horizon and
the realised Sharpe ratio is compared with the equal-weight benchmark on
identical shocks.
""",
        defaults={**PF, "budgets": _BUDGETS},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "budgets": "Share of portfolio variance assigned to each asset class."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("factor_vol", [0.10, 0.15, 0.20, 0.25]),
        code=PORT_CORE + QP_SLSQP + PORT_SIM2 + r'''
def optimal_weights(p):
    """Weights realising the requested variance budgets via the log-barrier programme."""
    S = _covariance(p)
    K = S.shape[0]
    b = np.asarray(p.budgets, dtype=float)
    b = b / b.sum()

    def f(w):
        return 0.5 * float(w @ S @ w) - float(b @ np.log(np.maximum(w, 1e-12)))

    def g(w):
        return S @ w - b / np.maximum(w, 1e-12)

    return _slsqp_weights(f, g, K, 1e-6, 10.0)


def simulate(p, rng):
    """Risk-budgeted weights held over the horizon vs equal weight."""
    w = optimal_weights(p)
    rc = w * (_covariance(p) @ w)
    rc = rc / max(rc.sum(), 1e-18)
    b = np.asarray(p.budgets, dtype=float)
    b = b / b.sum()
    return _outcome_paths(p, rng, w, {"budget_error": float(np.abs(rc - b).sum())})
''',
    ),
    # ------------------------------------------------------------------ 84
    dict(
        index=84,
        family="portfolio",
        slug="cppi",
        title="Constant-Proportion Portfolio Insurance (CPPI)",
        summary="""Black-Jones' portfolio insurance executed dynamically: wealth
is split each month between a risky inverse-volatility sleeve and cash so
that the risky exposure equals a multiple of the cushion above a floor that
grows at the cash rate.  The rule guarantees the floor at horizon in
expectation while retaining upside participation, and its path-wise
risk-adjusted yield is benchmarked against the equal-weighted naive book on
the same scenarios.""",
        math=r"""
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
""",
        defaults={**PF, "floor_fraction": 0.80, "multiplier": 3.0},
        params_doc={**PF_DOC,
                    "risk_aversion": "Unused by the rule (kept for harness compatibility).",
                    "max_weight": "Unused by the rule (kept for harness compatibility).",
                    "floor_fraction": "Floor as a fraction of initial wealth, growing at the cash rate.",
                    "multiplier": "Risky exposure as a multiple of the cushion."},
        imports="",
        weights="long_only",
        risk_test=False,
        sweep=("multiplier", [1.0, 2.0, 3.0, 5.0]),
        code=PORT_CORE + PORT_SIM2 + r'''
def simulate(p, rng):
    """Path-wise CPPI: exposure = min(multiplier x cushion, wealth), balance in cash."""
    P = _asset_paths(p, rng, int(p.n_paths))
    S, T, K = P.shape
    h = 1.0 / float(p.ppy)
    mu = _asset_inputs(p)[0]
    vols = _asset_inputs(p)[1]
    risky = np.zeros(K)
    inv = 1.0 / np.maximum(vols[:-1], 1e-12)
    risky[:-1] = inv / inv.sum()

    floor_frac = float(p.floor_fraction)
    m = float(p.multiplier)
    cash_growth = 1.0 + float(mu[-1]) * h

    V = np.ones(S)
    W = np.zeros((S, T, K))
    r = np.zeros((T, S))
    for t in range(T):
        floor = floor_frac * cash_growth ** t
        cushion = np.maximum(V - floor, 0.0)
        exposure = np.minimum(m * cushion, V)
        frac = exposure / np.maximum(V, 1e-12)
        W[:, t, :-1] = frac[:, None] * risky[:-1][None, :]
        W[:, t, -1] = 1.0 - frac
        rt = np.einsum("sk,sk->s", P[:, t, :], W[:, t, :])
        r[t] = rt
        V = V * (1.0 + rt)

    rb = P.mean(axis=2).T.copy()
    return Outcome(
        r=r, rb=rb, w=W[0, 0].copy(),
        extra={"exposure_mean": float(W[:, :, :-1].sum(axis=2).mean())},
    )
''',
    ),
    # ------------------------------------------------------------------ 85
    dict(
        index=85,
        family="portfolio",
        slug="stop-loss-drawdown-control",
        title="Stop-Loss Drawdown-Control Overlay",
        summary="""Wraps the mean-variance book in a stop-loss rule that acts on
realised path drawdowns: whenever a scenario's wealth falls more than the
stop threshold below its running peak, the book exits to the cash-like asset
for a cooldown window and then re-enters.  The overlay truncates the deepest
loss paths at the cost of whipsaw, and its path-wise risk-adjusted yield is
benchmarked against the equal-weighted naive book on the same scenarios.""",
        math=r"""
**State variable.**  For each simulated path, track wealth $V_t$, running
peak $M_t = \max_{s \le t} V_s$ and drawdown
$\mathrm{dd}_t = V_t / M_t - 1$.

**Rule.**  The path is *in market* from period $t$ whenever
$t \ge \tau_t^{\mathrm{out}}$ (initially 0).  While in market the book earns
the mean-variance return $\mathbf{w}_{\mathrm{MV}}^{\top}\mathbf{R}_t$; if
the drawdown breaches the stop,

$$
\mathrm{dd}_t \;<\; -s
\quad\Longrightarrow\quad
\tau^{\mathrm{out}} \;=\; t + c + 1,
$$

the path parks in cash for the $c$-period cooldown and then re-enters.
Period returns are therefore

$$
r_t \;=\;
\begin{cases}
\mathbf{w}_{\mathrm{MV}}^{\top}\mathbf{R}_t, & \text{in market},\\[2pt]
R_{t,\mathrm{cash}}, & \text{in cooldown},
\end{cases}
\qquad V_t = V_{t-1}(1 + r_t).
$$

**Trade-off.**  A tight stop truncates left-tail paths but converts
recoverable dips into realised losses (whipsaw); a loose stop behaves like
the underlying book.  The sensitivity sweep over $s$ exhibits exactly that
trade-off in yield, volatility and Sharpe ratio.
""",
        defaults={**PF, "risk_aversion": 4.0, "max_weight": 0.40,
                  "stop_loss": 0.10, "cooldown": 6},
        params_doc={**PF_DOC,
                    "risk_aversion": "Mean-variance risk aversion of the underlying book.",
                    "max_weight": "Long-only position cap per asset class.",
                    "stop_loss": "Drawdown below the running peak that triggers the exit.",
                    "cooldown": "Periods spent in cash after a stop is triggered."},
        imports="from scipy.optimize import minimize",
        weights="long_only",
        risk_test=False,
        sweep=("stop_loss", [0.05, 0.08, 0.10, 0.15]),
        code=MV_LONG_ONLY + PORT_CORE + PORT_SIM2 + r'''
def simulate(p, rng):
    """Path-wise stop-loss overlay on the mean-variance book."""
    w_mv = optimal_weights(p)
    P = _asset_paths(p, rng, int(p.n_paths))
    S, T, K = P.shape
    stop = float(p.stop_loss)
    cooldown = int(p.cooldown)

    V = np.ones(S)
    peak = np.ones(S)
    out_until = np.zeros(S, dtype=int)
    r = np.zeros((T, S))
    for t in range(T):
        active = t >= out_until
        risky = P[:, t, :] @ w_mv
        rt = np.where(active, risky, P[:, t, -1])
        r[t] = rt
        V = V * (1.0 + rt)
        peak = np.maximum(peak, V)
        hit = active & (V / peak - 1.0 < -stop)
        out_until[hit] = t + cooldown + 1

    rb = P.mean(axis=2).T.copy()
    return Outcome(
        r=r, rb=rb, w=w_mv.copy(),
        extra={"time_in_market": float(np.mean(r != P[:, :, -1].T))},
    )
''',
    ),
]
