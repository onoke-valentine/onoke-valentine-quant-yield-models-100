# Catalogue of 100 quantitative yield models

This is the master catalogue of the collection: **100 standalone Python repositories, 50 on credit derivative optimisation and 50 on portfolio optimisation**, each using a mathematical model to determine a high risk-adjusted portfolio yield.

Every repository is standalone: `pip install -r requirements.txt`,
`python run_simulation.py`, `pytest -q`. Each one ships a distinct
`model.py` (NumPy/SciPy), an executable `run_simulation.py`, a verified
`tests/test_model.py`, a `README.md` with the mathematical formulation and the
captured benchmark output, plus `requirements.txt`, `pyproject.toml` and
`LICENSE`.

All benchmark figures below are **annualised**, computed with the shared
evaluation harness (identical metric definitions in all 100 repositories, so
the numbers are directly comparable). The benchmark column is an equal-weighted
naive book simulated on the same scenarios.

**Legend** — yield: annualised yield of the model strategy · vol: annualised
volatility · Sharpe: yield / vol · CVaR95: expected yield in the worst 5% of
scenarios · uplift: Sharpe(model) − Sharpe(benchmark) · tests: `pytest` result.

| Family | Models | Mean yield | Mean Sharpe | Mean benchmark Sharpe | Models beating benchmark | Tests passing |
| --- | --- | --- | --- | --- | --- | --- |
| Credit Derivative Optimization | 50 | +3.13% | 0.70 | 0.35 | 50/50 | 50/50 |
| Portfolio Optimization | 50 | +5.88% | 0.82 | 0.56 | 50/50 | 50/50 |

## Credit Derivative Optimization (50 repositories)

| # | Repository | Model | yield | vol | Sharpe | CVaR95 | uplift | tests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [`credit-01-merton-distance-to-default`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-01-merton-distance-to-default) | Merton Distance-to-Default Credit Portfolio | +3.02% | +6.81% | 0.44 | -5.58% | 0.19 | passed |
| 2 | [`credit-02-kmv-expected-loss-raroc`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-02-kmv-expected-loss-raroc) | KMV Expected-Default-Frequency RAROC Portfolio | +5.71% | +6.76% | 0.84 | -3.46% | 0.31 | passed |
| 3 | [`credit-03-black-cox-first-passage`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-03-black-cox-first-passage) | Black-Cox First-Passage Credit Portfolio | +2.53% | +5.99% | 0.42 | -4.95% | 0.15 | passed |
| 4 | [`credit-04-jarrow-turnbull-reduced-form`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-04-jarrow-turnbull-reduced-form) | Jarrow-Turnbull Reduced-Form Intensity Portfolio | +1.66% | +4.81% | 0.34 | -5.87% | 0.18 | passed |
| 5 | [`credit-05-cir-stochastic-hazard`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-05-cir-stochastic-hazard) | CIR Stochastic-Hazard Credit Portfolio | +7.07% | +5.53% | 1.28 | -0.71% | 0.41 | passed |
| 6 | [`credit-06-vasicek-single-factor-capital`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-06-vasicek-single-factor-capital) | Vasicek Single-Factor Economic-Capital Portfolio | +3.02% | +6.83% | 0.44 | -5.72% | 0.19 | passed |
| 7 | [`credit-07-creditmetrics-migration-mtm`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-07-creditmetrics-migration-mtm) | CreditMetrics Migration Fair-Spread Portfolio | +0.75% | +6.58% | 0.11 | -8.04% | 0.11 | passed |
| 8 | [`credit-08-gaussian-copula-cdo-tranches`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-08-gaussian-copula-cdo-tranches) | Gaussian-Copula CDO Tranche Portfolio | +4.53% | +15.52% | 0.29 | -14.19% | 0.08 | passed |
| 9 | [`credit-09-t-copula-tail-dependence`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-09-t-copula-tail-dependence) | t-Copula Tail-Dependent Credit Portfolio | +2.80% | +6.91% | 0.41 | -7.17% | 0.20 | passed |
| 10 | [`credit-10-clayton-copula-frailty`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-10-clayton-copula-frailty) | Clayton-Copula Gamma-Frailty Credit Portfolio | +3.28% | +6.86% | 0.48 | -7.00% | 0.19 | passed |
| 11 | [`credit-11-kou-jump-diffusion-default`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-11-kou-jump-diffusion-default) | Kou Jump-Diffusion Structural Default Portfolio | +2.54% | +7.58% | 0.34 | -6.72% | 0.28 | passed |
| 12 | [`credit-12-heston-stochastic-vol-default`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-12-heston-stochastic-vol-default) | Stochastic-Volatility (Heston) Structural Default Portfolio | +3.11% | +6.93% | 0.45 | -5.60% | 0.19 | passed |
| 13 | [`credit-13-nelson-siegel-carry-rolldown`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-13-nelson-siegel-carry-rolldown) | Nelson-Siegel Credit-Curve Carry and Roll-Down | +1.29% | +3.57% | 0.36 | -5.08% | 0.09 | passed |
| 14 | [`credit-14-credit-spread-option-premium`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-14-credit-spread-option-premium) | Credit-Spread Option Premium Harvesting | +0.57% | +0.44% | 1.30 | -0.33% | 0.57 | passed |
| 15 | [`credit-15-cds-curve-bootstrapping-flattener`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-15-cds-curve-bootstrapping-flattener) | CDS Curve Bootstrapping and Flattener Trade | +0.50% | +5.82% | 0.09 | -11.36% | 0.10 | passed |
| 16 | [`credit-16-unilateral-cva-counterparty-portfolio`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-16-unilateral-cva-counterparty-portfolio) | Unilateral CVA Counterparty Portfolio | +0.75% | +1.25% | 0.60 | -0.82% | 0.26 | passed |
| 17 | [`credit-17-bilateral-cva-dva`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-17-bilateral-cva-dva) | Bilateral CVA / DVA Counterparty Portfolio | +0.89% | +1.54% | 0.58 | -0.89% | 0.21 | passed |
| 18 | [`credit-18-wrong-way-risk-cva`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-18-wrong-way-risk-cva) | Wrong-Way-Risk CVA Portfolio | +0.86% | +1.08% | 0.80 | -0.38% | 0.17 | passed |
| 19 | [`credit-19-collateralised-cva-margin`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-19-collateralised-cva-margin) | Collateralised CVA with Margin Thresholds | +1.08% | +1.24% | 0.87 | -0.60% | 0.29 | passed |
| 20 | [`credit-20-historical-simulation-credit-var`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-20-historical-simulation-credit-var) | Age-Weighted Historical-Simulation Credit VaR | +2.97% | +0.91% | 3.25 | +2.06% | 0.91 | passed |
| 21 | [`credit-21-vasicek-pool-synthetic-cdo-tranches`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-21-vasicek-pool-synthetic-cdo-tranches) | Vasicek Pool Losses and Synthetic CDO Tranche Allocation | +0.88% | +1.60% | 0.55 | -3.14% | 0.60 | passed |
| 22 | [`credit-22-creditrisk-plus-panjer-sector-allocation`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-22-creditrisk-plus-panjer-sector-allocation) | CreditRisk+ Sector Losses with the Panjer Recursion | +1.83% | +1.18% | 1.56 | +0.55% | 0.45 | passed |
| 23 | [`credit-23-creditportfolioview-macro-linked-pd`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-23-creditportfolioview-macro-linked-pd) | CreditPortfolioView: Macro-Linked Default Probabilities | +1.70% | +2.21% | 0.77 | -3.72% | 0.50 | passed |
| 24 | [`credit-24-first-to-default-basket-premium`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-24-first-to-default-basket-premium) | First-to-Default Basket Premium Allocation | +3.18% | +10.33% | 0.31 | -14.12% | 0.18 | passed |
| 25 | [`credit-25-cds-cash-basis-ornstein-uhlenbeck`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-25-cds-cash-basis-ornstein-uhlenbeck) | CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion | +1.54% | +2.38% | 0.65 | +0.48% | 0.98 | passed |
| 26 | [`credit-26-gumbel-survival-copula-defaults`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-26-gumbel-survival-copula-defaults) | Tail-Dependent Defaults with the Gumbel Survival Copula | +2.72% | +10.00% | 0.27 | -15.41% | 0.13 | passed |
| 27 | [`credit-27-cir-intensity-cds-curve-relative-value`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-27-cir-intensity-cds-curve-relative-value) | Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value | +0.79% | +2.32% | 0.34 | -3.42% | 0.23 | passed |
| 28 | [`credit-28-hawkes-self-exciting-default-intensity`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-28-hawkes-self-exciting-default-intensity) | Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation | +2.09% | +3.72% | 0.56 | -4.92% | 0.51 | passed |
| 29 | [`credit-29-markov-regime-switching-credit-spreads`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-29-markov-regime-switching-credit-spreads) | Markov Regime-Switching Default Probabilities | +1.56% | +4.20% | 0.37 | -5.49% | 0.32 | passed |
| 30 | [`credit-30-stochastic-recovery-beta-lgd`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-30-stochastic-recovery-beta-lgd) | Stochastic Recovery: Beta-Distributed Loss Given Default | +3.38% | +9.42% | 0.36 | -9.67% | 0.05 | passed |
| 31 | [`credit-31-marshall-olkin-common-shock-defaults`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-31-marshall-olkin-common-shock-defaults) | Marshall-Olkin Common-Shock Default Dependence | +1.95% | +4.12% | 0.47 | -4.48% | 0.28 | passed |
| 32 | [`credit-32-creditgrades-uncertain-default-barrier`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-32-creditgrades-uncertain-default-barrier) | CreditGrades Uncertain-Barrier First-Passage Credit | +6.42% | +4.12% | 1.56 | -0.21% | 1.01 | passed |
| 33 | [`credit-33-leland-endogenous-default-barrier`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-33-leland-endogenous-default-barrier) | Leland Endogenous-Default-Barrier Credit Portfolio | +4.19% | +4.84% | 0.87 | -3.02% | 0.24 | passed |
| 34 | [`credit-34-stochastic-rate-merton-stv`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-34-stochastic-rate-merton-stv) | Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer) | +2.08% | +3.69% | 0.56 | -3.48% | 0.23 | passed |
| 35 | [`credit-35-cox-proportional-hazards-credit-scoring`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-35-cox-proportional-hazards-credit-scoring) | Cox Proportional-Hazards Credit Scoring Portfolio | +4.22% | +3.00% | 1.41 | -0.37% | 0.82 | passed |
| 36 | [`credit-36-eisenberg-noe-interbank-clearing`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-36-eisenberg-noe-interbank-clearing) | Eisenberg-Noe Clearing Contagion Credit Portfolio | +2.08% | +2.99% | 0.70 | -1.81% | 0.17 | passed |
| 37 | [`credit-37-saddlepoint-credit-var-tail-allocation`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-37-saddlepoint-credit-var-tail-allocation) | Saddlepoint Credit-VaR Tail-Aware Allocation | +2.13% | +2.75% | 0.77 | -1.70% | 0.33 | passed |
| 38 | [`credit-38-competing-risks-default-prepayment-loans`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-38-competing-risks-default-prepayment-loans) | Competing-Risks Default and Prepayment Loan Book | +1.89% | +3.11% | 0.61 | -3.92% | 0.53 | passed |
| 39 | [`credit-39-convertible-bond-arbitrage-delta-hedge`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-39-convertible-bond-arbitrage-delta-hedge) | Convertible-Bond Arbitrage with Delta Hedging | +4.57% | +6.41% | 0.71 | -2.29% | 0.19 | passed |
| 40 | [`credit-40-frye-jacobs-systematic-lgd`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-40-frye-jacobs-systematic-lgd) | Frye-Jacobs Systematic Loss-Given-Default Book | +5.72% | +8.32% | 0.69 | -2.61% | 0.26 | passed |
| 41 | [`credit-41-jlt-ratings-migration-carry`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-41-jlt-ratings-migration-carry) | Jarrow-Lando-Turnbull Ratings-Migration Carry Book | +5.88% | +7.34% | 0.80 | -4.56% | 0.27 | passed |
| 42 | [`credit-42-shot-noise-default-intensity`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-42-shot-noise-default-intensity) | Shot-Noise Default-Intensity Credit Book | +3.72% | +5.09% | 0.73 | -4.09% | 0.11 | passed |
| 43 | [`credit-43-cdo-tranche-skew-relative-value`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-43-cdo-tranche-skew-relative-value) | CDO Tranche-Skew Relative Value | +8.47% | +8.04% | 1.05 | -21.65% | 0.07 | passed |
| 44 | [`credit-44-liquidity-driven-coupon-default`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-44-liquidity-driven-coupon-default) | Liquidity-Driven Coupon Default | +3.89% | +6.10% | 0.64 | -3.63% | 0.35 | passed |
| 45 | [`credit-45-pca-hedged-credit-carry`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-45-pca-hedged-credit-carry) | PCA-Hedged Credit Carry | +5.90% | +12.21% | 0.48 | -12.18% | 0.35 | passed |
| 46 | [`credit-46-davis-lo-infectious-defaults`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-46-davis-lo-infectious-defaults) | Davis-Lo Infectious Defaults | +2.40% | +6.93% | 0.35 | -6.45% | 0.30 | passed |
| 47 | [`credit-47-altman-z-score-loss-model`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-47-altman-z-score-loss-model) | Altman Z'-Score Loss Model | +6.31% | +6.39% | 0.99 | -2.01% | 0.82 | passed |
| 48 | [`credit-48-variance-gamma-structural-default`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-48-variance-gamma-structural-default) | Variance-Gamma Structural Default | +5.11% | +7.22% | 0.71 | -5.20% | 0.29 | passed |
| 49 | [`credit-49-credit-quality-drift`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-49-credit-quality-drift) | Credit-Quality Drift (Rating Momentum) | +2.42% | +5.17% | 0.47 | -4.59% | 0.76 | passed |
| 50 | [`credit-50-kalman-filtered-credit-cycle`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/credit/credit-50-kalman-filtered-credit-cycle) | Kalman-Filtered Credit Cycle | +8.47% | +6.81% | 1.24 | -1.19% | 1.17 | passed |

## Portfolio Optimization (50 repositories)

| # | Repository | Model | yield | vol | Sharpe | CVaR95 | uplift | tests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 51 | [`portfolio-51-capped-long-only-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-51-capped-long-only-mean-variance) | Capped Long-Only Mean-Variance Allocation | +5.07% | +6.87% | 0.74 | -1.39% | 0.18 | passed |
| 52 | [`portfolio-52-capped-long-only-minimum-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-52-capped-long-only-minimum-variance) | Capped Long-Only Minimum-Variance Allocation | +3.59% | +4.63% | 0.78 | -0.69% | 0.22 | passed |
| 53 | [`portfolio-53-long-only-risk-parity`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-53-long-only-risk-parity) | Long-Only Risk-Parity Allocation | +5.03% | +7.71% | 0.65 | -2.19% | 0.09 | passed |
| 54 | [`portfolio-54-capped-long-only-maximum-sharpe`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-54-capped-long-only-maximum-sharpe) | Capped Long-Only Maximum-Sharpe (Tangency) Allocation | +3.92% | +4.96% | 0.79 | -0.71% | 0.23 | passed |
| 55 | [`portfolio-55-shrunk-covariance-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-55-shrunk-covariance-mean-variance) | Mean-Variance with a Shrunk Sample Covariance | +6.55% | +10.20% | 0.64 | -3.10% | 0.08 | passed |
| 56 | [`portfolio-56-black-littman-view-blend`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-56-black-littman-view-blend) | Dynamic Black-Littman View Blend | +7.50% | +8.23% | 0.91 | -2.93% | 0.35 | passed |
| 57 | [`portfolio-57-resampled-efficiency-michaud`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-57-resampled-efficiency-michaud) | Resampled Efficiency (Michaud) Allocation | +5.84% | +8.51% | 0.69 | -2.19% | 0.13 | passed |
| 58 | [`portfolio-58-james-stein-shrunk-expected-returns`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-58-james-stein-shrunk-expected-returns) | Mean-Variance with James-Stein Shrunk Expected Returns | +3.91% | +4.95% | 0.79 | -0.71% | 0.23 | passed |
| 59 | [`portfolio-59-fractional-kelly-growth-optimal`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-59-fractional-kelly-growth-optimal) | Fractional Kelly (Growth-Optimal) Allocation | +6.50% | +10.28% | 0.63 | -3.21% | 0.07 | passed |
| 60 | [`portfolio-60-estimated-covariance-risk-parity`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-60-estimated-covariance-risk-parity) | Risk Parity on an Estimated Covariance | +4.57% | +6.60% | 0.69 | -1.59% | 0.13 | passed |
| 61 | [`portfolio-61-box-robust-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-61-box-robust-mean-variance) | Box-Robust Mean-Variance Allocation | +4.43% | +5.73% | 0.77 | -0.93% | 0.22 | passed |
| 62 | [`portfolio-62-factor-volatility-robust-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-62-factor-volatility-robust-mean-variance) | Factor-Volatility-Robust Mean-Variance Allocation | +3.76% | +4.78% | 0.79 | -0.69% | 0.23 | passed |
| 63 | [`portfolio-63-cvar-scenario-linear-program`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-63-cvar-scenario-linear-program) | Minimum-CVaR Scenario Linear Program | +3.59% | +4.63% | 0.78 | -0.69% | 0.22 | passed |
| 64 | [`portfolio-64-maximin-forecast-polytope`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-64-maximin-forecast-polytope) | Maximin Allocation over a Forecast Polytope (Wald) | +5.22% | +7.59% | 0.69 | -1.89% | 0.13 | passed |
| 65 | [`portfolio-65-moment-robust-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-65-moment-robust-mean-variance) | Moment-Robust Mean-Variance Allocation (Delage-Li) | +3.66% | +4.68% | 0.78 | -0.68% | 0.22 | passed |
| 66 | [`portfolio-66-mean-absolute-deviation-linear-program`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-66-mean-absolute-deviation-linear-program) | Mean-Absolute-Deviation Linear Program (Konno-Yamazaki) | +4.51% | +6.02% | 0.75 | -1.14% | 0.19 | passed |
| 67 | [`portfolio-67-maximum-diversification`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-67-maximum-diversification) | Maximum-Diversification Allocation | +4.14% | +6.10% | 0.68 | -1.53% | 0.12 | passed |
| 68 | [`portfolio-68-garch-volatility-targeting`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-68-garch-volatility-targeting) | GARCH Volatility Targeting | +5.08% | +6.98% | 0.73 | -3.44% | 0.17 | passed |
| 69 | [`portfolio-69-lower-partial-moment-linear-program`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-69-lower-partial-moment-linear-program) | Lower-Partial-Moment (Downside Deviation) Linear Program | +4.52% | +6.01% | 0.75 | -1.13% | 0.19 | passed |
| 70 | [`portfolio-70-cvar-constrained-max-return`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-70-cvar-constrained-max-return) | CVaR-Constrained Maximum-Return Linear Program | +4.88% | +6.67% | 0.73 | -1.38% | 0.17 | passed |
| 71 | [`portfolio-71-signal-filtered-mean-variance-rebalancing`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-71-signal-filtered-mean-variance-rebalancing) | Signal-Filtered Mean-Variance Rebalancing | +8.18% | +8.94% | 0.91 | -3.14% | 0.35 | passed |
| 72 | [`portfolio-72-moving-average-signal-filter`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-72-moving-average-signal-filter) | Moving-Average Signal Filter | +7.92% | +8.53% | 0.93 | -2.72% | 0.36 | passed |
| 73 | [`portfolio-73-kalman-filter-expected-returns`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-73-kalman-filter-expected-returns) | Kalman-Filtered Expected Returns | +8.12% | +8.48% | 0.96 | -2.58% | 0.39 | passed |
| 74 | [`portfolio-74-hamilton-regime-filter`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-74-hamilton-regime-filter) | Hamilton Regime-Switching Filter | +10.00% | +8.87% | 1.13 | -1.77% | 0.56 | passed |
| 75 | [`portfolio-75-signal-and-garch-covariance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-75-signal-and-garch-covariance) | Signal-Updated Means with GARCH Covariance | +3.79% | +4.67% | 0.81 | -2.60% | 0.26 | passed |
| 76 | [`portfolio-76-volatility-managed-signal-book`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-76-volatility-managed-signal-book) | Volatility-Managed Signal Book | +7.29% | +8.04% | 0.91 | -3.23% | 0.35 | passed |
| 77 | [`portfolio-77-dynamic-maximum-sharpe`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-77-dynamic-maximum-sharpe) | Dynamic Maximum-Sharpe (Tangency) Rebalancing | +6.79% | +6.93% | 0.98 | -2.13% | 0.41 | passed |
| 78 | [`portfolio-78-kelly-growth-optimal-forecast`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-78-kelly-growth-optimal-forecast) | Kelly Growth-Optimal Allocation with a Time-Varying Forecast | +10.40% | +14.65% | 0.71 | -7.48% | 0.15 | passed |
| 79 | [`portfolio-79-turnover-penalised-rebalancing`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-79-turnover-penalised-rebalancing) | Turnover-Penalised Mean-Variance Rebalancing | +7.13% | +8.45% | 0.84 | -3.41% | 0.28 | passed |
| 80 | [`portfolio-80-no-trade-band-transaction-costs`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-80-no-trade-band-transaction-costs) | No-Trade-Band Rebalancing with Transaction Costs | +7.67% | +8.97% | 0.86 | -3.64% | 0.29 | passed |
| 81 | [`portfolio-81-garch-dynamic-minimum-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-81-garch-dynamic-minimum-variance) | Dynamic Minimum-Variance Allocation with a GARCH Covariance | +3.57% | +4.62% | 0.77 | -2.76% | 0.21 | passed |
| 82 | [`portfolio-82-drawdown-controlled-allocation`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-82-drawdown-controlled-allocation) | Drawdown-Controlled Allocation | +7.31% | +8.00% | 0.91 | -2.84% | 0.35 | passed |
| 83 | [`portfolio-83-constant-proportion-portfolio-insurance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-83-constant-proportion-portfolio-insurance) | Constant-Proportion Portfolio Insurance (CPPI) | +4.43% | +4.99% | 0.89 | -1.82% | 0.32 | passed |
| 84 | [`portfolio-84-option-based-portfolio-insurance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-84-option-based-portfolio-insurance) | Option-Based Portfolio Insurance (OBPI) | +6.97% | +7.88% | 0.88 | -3.24% | 0.32 | passed |
| 85 | [`portfolio-85-merton-inverse-variance-scaling`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-85-merton-inverse-variance-scaling) | Merton Inverse-Variance Scaling of a Signal Book | +8.52% | +9.92% | 0.86 | -4.41% | 0.30 | passed |
| 86 | [`portfolio-86-hierarchical-risk-parity`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-86-hierarchical-risk-parity) | Hierarchical Risk Parity (HRP) | +4.39% | +6.13% | 0.72 | -1.33% | 0.16 | passed |
| 87 | [`portfolio-87-garch-dynamic-maximum-sharpe`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-87-garch-dynamic-maximum-sharpe) | Dynamic Maximum-Sharpe Rebalancing under a GARCH Covariance | +6.72% | +6.93% | 0.97 | -2.43% | 0.41 | passed |
| 88 | [`portfolio-88-drawdown-constrained-maximum-return`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-88-drawdown-constrained-maximum-return) | Drawdown-Constrained Maximum-Return Linear Program | +6.67% | +10.51% | 0.63 | -3.33% | 0.08 | passed |
| 89 | [`portfolio-89-garch-risk-parity`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-89-garch-risk-parity) | Risk Parity with a GARCH-Updated Covariance | +4.70% | +6.98% | 0.67 | -4.28% | 0.12 | passed |
| 90 | [`portfolio-90-variance-risk-premium-put-overlay`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-90-variance-risk-premium-put-overlay) | Tail-Risk Put Overlay with Variance-Risk-Premium Timing | +8.22% | +8.66% | 0.95 | -2.93% | 0.39 | passed |
| 91 | [`portfolio-91-stop-loss-forecast-reentry`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-91-stop-loss-forecast-reentry) | Stop-Loss Rule with Forecast-Based Re-Entry | +5.59% | +7.25% | 0.77 | -3.50% | 0.21 | passed |
| 92 | [`portfolio-92-ewma-covariance-minimum-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-92-ewma-covariance-minimum-variance) | Dynamic Minimum-Variance with an EWMA (RiskMetrics) Covariance | +3.70% | +4.67% | 0.79 | -2.61% | 0.23 | passed |
| 93 | [`portfolio-93-bayesian-signal-shrinkage`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-93-bayesian-signal-shrinkage) | Mean-Variance on a Bayesian (Wiener) Shrunk Signal | +7.88% | +8.43% | 0.93 | -2.82% | 0.37 | passed |
| 94 | [`portfolio-94-volatility-targeted-tangency-cash-leg`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-94-volatility-targeted-tangency-cash-leg) | Volatility-Targeted Tangency Book with a Cash Leg | +2.76% | +3.49% | 0.79 | -0.49% | 0.23 | passed |
| 95 | [`portfolio-95-tracking-error-constrained-active-allocation`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-95-tracking-error-constrained-active-allocation) | Tracking-Error-Constrained Active Allocation versus Equal Weight | +5.31% | +7.34% | 0.72 | -1.61% | 0.17 | passed |
| 96 | [`portfolio-96-capped-long-short-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-96-capped-long-short-mean-variance) | Capped Long-Short Mean-Variance with a Borrow Cost | +5.46% | +7.12% | 0.77 | -1.33% | 0.21 | passed |
| 97 | [`portfolio-97-cardinality-constrained-sparse-max-sharpe`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-97-cardinality-constrained-sparse-max-sharpe) | Cardinality-Constrained (Sparse) Allocation by Greedy Selection | +3.69% | +4.86% | 0.76 | -0.82% | 0.20 | passed |
| 98 | [`portfolio-98-covered-call-variance-risk-premium-overlay`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-98-covered-call-variance-risk-premium-overlay) | Covered-Call (Buy-Write) Overlay with Variance-Risk-Premium Timing | +9.39% | +6.97% | 1.35 | -0.97% | 0.79 | passed |
| 99 | [`portfolio-99-two-factor-correlation-regime-mean-variance`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-99-two-factor-correlation-regime-mean-variance) | Two-Factor Correlation-Regime Mean-Variance Allocation | +8.11% | +8.93% | 0.91 | -3.45% | 0.36 | passed |
| 100 | [`portfolio-100-ensemble-of-complementary-dynamic-books`](https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100/tree/main/portfolio/portfolio-100-ensemble-of-complementary-dynamic-books) | Ensemble of Complementary Dynamic Books | +6.99% | +7.66% | 0.91 | -2.97% | 0.36 | passed |

## How these repositories were generated

The whole collection is reproducible from this repository:

```bash
python generator/build.py --all          # (re)generate all 100 repositories
python generator/build.py --catalog      # rebuild this file from generator/results.json
python scripts/verify_all.py             # re-run every test-suite (add --sim for the simulations)
python scripts/publish_to_github.py --dry-run   # preview the GitHub publishing plan
```

## Publishing all 100 repositories to GitHub

`scripts/publish_to_github.py` turns every directory below into a separate
public GitHub repository under `onoke-valentine` using the local `gh` CLI:

```bash
python scripts/publish_to_github.py --dry-run            # show what would happen
python scripts/publish_to_github.py --family credit      # publish the 50 credit models
python scripts/publish_to_github.py --family portfolio   # publish the 50 portfolio models
python scripts/publish_to_github.py --update             # re-push repositories that already exist
```

## License

MIT © 2026 Onoke Valentine.
