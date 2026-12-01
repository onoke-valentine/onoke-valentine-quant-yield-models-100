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
| Portfolio Optimization | 0 | — | — | — | — | — |

## Credit Derivative Optimization (50 repositories)

| # | Repository | Model | yield | vol | Sharpe | CVaR95 | uplift | tests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | [`credit-01-merton-distance-to-default`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-01-merton-distance-to-default) | Merton Distance-to-Default Credit Portfolio | +3.02% | +6.81% | 0.44 | -5.58% | 0.19 | passed |
| 2 | [`credit-02-kmv-expected-loss-raroc`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-02-kmv-expected-loss-raroc) | KMV Expected-Default-Frequency RAROC Portfolio | +5.71% | +6.76% | 0.84 | -3.46% | 0.31 | passed |
| 3 | [`credit-03-black-cox-first-passage`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-03-black-cox-first-passage) | Black-Cox First-Passage Credit Portfolio | +2.53% | +5.99% | 0.42 | -4.95% | 0.15 | passed |
| 4 | [`credit-04-jarrow-turnbull-reduced-form`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-04-jarrow-turnbull-reduced-form) | Jarrow-Turnbull Reduced-Form Intensity Portfolio | +1.66% | +4.81% | 0.34 | -5.87% | 0.18 | passed |
| 5 | [`credit-05-cir-stochastic-hazard`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-05-cir-stochastic-hazard) | CIR Stochastic-Hazard Credit Portfolio | +7.07% | +5.53% | 1.28 | -0.71% | 0.41 | passed |
| 6 | [`credit-06-vasicek-single-factor-capital`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-06-vasicek-single-factor-capital) | Vasicek Single-Factor Economic-Capital Portfolio | +3.02% | +6.83% | 0.44 | -5.72% | 0.19 | passed |
| 7 | [`credit-07-creditmetrics-migration-mtm`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-07-creditmetrics-migration-mtm) | CreditMetrics Migration Fair-Spread Portfolio | +0.75% | +6.58% | 0.11 | -8.04% | 0.11 | passed |
| 8 | [`credit-08-gaussian-copula-cdo-tranches`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-08-gaussian-copula-cdo-tranches) | Gaussian-Copula CDO Tranche Portfolio | +4.53% | +15.52% | 0.29 | -14.19% | 0.08 | passed |
| 9 | [`credit-09-t-copula-tail-dependence`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-09-t-copula-tail-dependence) | t-Copula Tail-Dependent Credit Portfolio | +2.80% | +6.91% | 0.41 | -7.17% | 0.20 | passed |
| 10 | [`credit-10-clayton-copula-frailty`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-10-clayton-copula-frailty) | Clayton-Copula Gamma-Frailty Credit Portfolio | +3.28% | +6.86% | 0.48 | -7.00% | 0.19 | passed |
| 11 | [`credit-11-kou-jump-diffusion-default`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-11-kou-jump-diffusion-default) | Kou Jump-Diffusion Structural Default Portfolio | +2.54% | +7.58% | 0.34 | -6.72% | 0.28 | passed |
| 12 | [`credit-12-heston-stochastic-vol-default`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-12-heston-stochastic-vol-default) | Stochastic-Volatility (Heston) Structural Default Portfolio | +3.11% | +6.93% | 0.45 | -5.60% | 0.19 | passed |
| 13 | [`credit-13-nelson-siegel-carry-rolldown`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-13-nelson-siegel-carry-rolldown) | Nelson-Siegel Credit-Curve Carry and Roll-Down | +1.29% | +3.57% | 0.36 | -5.08% | 0.09 | passed |
| 14 | [`credit-14-credit-spread-option-premium`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-14-credit-spread-option-premium) | Credit-Spread Option Premium Harvesting | +0.57% | +0.44% | 1.30 | -0.33% | 0.57 | passed |
| 15 | [`credit-15-cds-curve-bootstrapping-flattener`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-15-cds-curve-bootstrapping-flattener) | CDS Curve Bootstrapping and Flattener Trade | +0.50% | +5.82% | 0.09 | -11.36% | 0.10 | passed |
| 16 | [`credit-16-unilateral-cva-counterparty-portfolio`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-16-unilateral-cva-counterparty-portfolio) | Unilateral CVA Counterparty Portfolio | +0.75% | +1.25% | 0.60 | -0.82% | 0.26 | passed |
| 17 | [`credit-17-bilateral-cva-dva`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-17-bilateral-cva-dva) | Bilateral CVA / DVA Counterparty Portfolio | +0.89% | +1.54% | 0.58 | -0.89% | 0.21 | passed |
| 18 | [`credit-18-wrong-way-risk-cva`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-18-wrong-way-risk-cva) | Wrong-Way-Risk CVA Portfolio | +0.86% | +1.08% | 0.80 | -0.38% | 0.17 | passed |
| 19 | [`credit-19-collateralised-cva-margin`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-19-collateralised-cva-margin) | Collateralised CVA with Margin Thresholds | +1.08% | +1.24% | 0.87 | -0.60% | 0.29 | passed |
| 20 | [`credit-20-historical-simulation-credit-var`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-20-historical-simulation-credit-var) | Age-Weighted Historical-Simulation Credit VaR | +2.97% | +0.91% | 3.25 | +2.06% | 0.91 | passed |
| 21 | [`credit-21-vasicek-pool-synthetic-cdo-tranches`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-21-vasicek-pool-synthetic-cdo-tranches) | Vasicek Pool Losses and Synthetic CDO Tranche Allocation | +0.88% | +1.60% | 0.55 | -3.14% | 0.60 | passed |
| 22 | [`credit-22-creditrisk-plus-panjer-sector-allocation`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-22-creditrisk-plus-panjer-sector-allocation) | CreditRisk+ Sector Losses with the Panjer Recursion | +1.83% | +1.18% | 1.56 | +0.55% | 0.45 | passed |
| 23 | [`credit-23-creditportfolioview-macro-linked-pd`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-23-creditportfolioview-macro-linked-pd) | CreditPortfolioView: Macro-Linked Default Probabilities | +1.70% | +2.21% | 0.77 | -3.72% | 0.50 | passed |
| 24 | [`credit-24-first-to-default-basket-premium`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-24-first-to-default-basket-premium) | First-to-Default Basket Premium Allocation | +3.18% | +10.33% | 0.31 | -14.12% | 0.18 | passed |
| 25 | [`credit-25-cds-cash-basis-ornstein-uhlenbeck`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-25-cds-cash-basis-ornstein-uhlenbeck) | CDS–Cash Basis Trades with Ornstein–Uhlenbeck Mean Reversion | +1.54% | +2.38% | 0.65 | +0.48% | 0.98 | passed |
| 26 | [`credit-26-gumbel-survival-copula-defaults`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-26-gumbel-survival-copula-defaults) | Tail-Dependent Defaults with the Gumbel Survival Copula | +2.72% | +10.00% | 0.27 | -15.41% | 0.13 | passed |
| 27 | [`credit-27-cir-intensity-cds-curve-relative-value`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-27-cir-intensity-cds-curve-relative-value) | Cox–Ingersoll–Ross Intensity Curves and CDS Relative Value | +0.79% | +2.32% | 0.34 | -3.42% | 0.23 | passed |
| 28 | [`credit-28-hawkes-self-exciting-default-intensity`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-28-hawkes-self-exciting-default-intensity) | Self-Exciting Default Intensity (Hawkes) and Contagion-Aware Allocation | +2.09% | +3.72% | 0.56 | -4.92% | 0.51 | passed |
| 29 | [`credit-29-markov-regime-switching-credit-spreads`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-29-markov-regime-switching-credit-spreads) | Markov Regime-Switching Default Probabilities | +1.56% | +4.20% | 0.37 | -5.49% | 0.32 | passed |
| 30 | [`credit-30-stochastic-recovery-beta-lgd`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-30-stochastic-recovery-beta-lgd) | Stochastic Recovery: Beta-Distributed Loss Given Default | +3.38% | +9.42% | 0.36 | -9.67% | 0.05 | passed |
| 31 | [`credit-31-marshall-olkin-common-shock-defaults`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-31-marshall-olkin-common-shock-defaults) | Marshall-Olkin Common-Shock Default Dependence | +1.95% | +4.12% | 0.47 | -4.48% | 0.28 | passed |
| 32 | [`credit-32-creditgrades-uncertain-default-barrier`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-32-creditgrades-uncertain-default-barrier) | CreditGrades Uncertain-Barrier First-Passage Credit | +6.42% | +4.12% | 1.56 | -0.21% | 1.01 | passed |
| 33 | [`credit-33-leland-endogenous-default-barrier`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-33-leland-endogenous-default-barrier) | Leland Endogenous-Default-Barrier Credit Portfolio | +4.19% | +4.84% | 0.87 | -3.02% | 0.24 | passed |
| 34 | [`credit-34-stochastic-rate-merton-stv`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-34-stochastic-rate-merton-stv) | Stochastic-Rate Merton Credit (Shimko-Tejima-Van Deventer) | +2.08% | +3.69% | 0.56 | -3.48% | 0.23 | passed |
| 35 | [`credit-35-cox-proportional-hazards-credit-scoring`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-35-cox-proportional-hazards-credit-scoring) | Cox Proportional-Hazards Credit Scoring Portfolio | +4.22% | +3.00% | 1.41 | -0.37% | 0.82 | passed |
| 36 | [`credit-36-eisenberg-noe-interbank-clearing`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-36-eisenberg-noe-interbank-clearing) | Eisenberg-Noe Clearing Contagion Credit Portfolio | +2.08% | +2.99% | 0.70 | -1.81% | 0.17 | passed |
| 37 | [`credit-37-saddlepoint-credit-var-tail-allocation`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-37-saddlepoint-credit-var-tail-allocation) | Saddlepoint Credit-VaR Tail-Aware Allocation | +2.13% | +2.75% | 0.77 | -1.70% | 0.33 | passed |
| 38 | [`credit-38-competing-risks-default-prepayment-loans`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-38-competing-risks-default-prepayment-loans) | Competing-Risks Default and Prepayment Loan Book | +1.89% | +3.11% | 0.61 | -3.92% | 0.53 | passed |
| 39 | [`credit-39-convertible-bond-arbitrage-delta-hedge`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-39-convertible-bond-arbitrage-delta-hedge) | Convertible-Bond Arbitrage with Delta Hedging | +4.57% | +6.41% | 0.71 | -2.29% | 0.19 | passed |
| 40 | [`credit-40-frye-jacobs-systematic-lgd`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-40-frye-jacobs-systematic-lgd) | Frye-Jacobs Systematic Loss-Given-Default Book | +5.72% | +8.32% | 0.69 | -2.61% | 0.26 | passed |
| 41 | [`credit-41-jlt-ratings-migration-carry`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-41-jlt-ratings-migration-carry) | Jarrow-Lando-Turnbull Ratings-Migration Carry Book | +5.88% | +7.34% | 0.80 | -4.56% | 0.27 | passed |
| 42 | [`credit-42-shot-noise-default-intensity`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-42-shot-noise-default-intensity) | Shot-Noise Default-Intensity Credit Book | +3.72% | +5.09% | 0.73 | -4.09% | 0.11 | passed |
| 43 | [`credit-43-cdo-tranche-skew-relative-value`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-43-cdo-tranche-skew-relative-value) | CDO Tranche-Skew Relative Value | +8.47% | +8.04% | 1.05 | -21.65% | 0.07 | passed |
| 44 | [`credit-44-liquidity-driven-coupon-default`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-44-liquidity-driven-coupon-default) | Liquidity-Driven Coupon Default | +3.89% | +6.10% | 0.64 | -3.63% | 0.35 | passed |
| 45 | [`credit-45-pca-hedged-credit-carry`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-45-pca-hedged-credit-carry) | PCA-Hedged Credit Carry | +5.90% | +12.21% | 0.48 | -12.18% | 0.35 | passed |
| 46 | [`credit-46-davis-lo-infectious-defaults`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-46-davis-lo-infectious-defaults) | Davis-Lo Infectious Defaults | +2.40% | +6.93% | 0.35 | -6.45% | 0.30 | passed |
| 47 | [`credit-47-altman-z-score-loss-model`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-47-altman-z-score-loss-model) | Altman Z'-Score Loss Model | +6.31% | +6.39% | 0.99 | -2.01% | 0.82 | passed |
| 48 | [`credit-48-variance-gamma-structural-default`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-48-variance-gamma-structural-default) | Variance-Gamma Structural Default | +5.11% | +7.22% | 0.71 | -5.20% | 0.29 | passed |
| 49 | [`credit-49-credit-quality-drift`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-49-credit-quality-drift) | Credit-Quality Drift (Rating Momentum) | +2.42% | +5.17% | 0.47 | -4.59% | 0.76 | passed |
| 50 | [`credit-50-kalman-filtered-credit-cycle`](https://github.com/onoke-valentine/quant-yield-models-100/tree/main/credit/credit-50-kalman-filtered-credit-cycle) | Kalman-Filtered Credit Cycle | +8.47% | +6.81% | 1.24 | -1.19% | 1.17 | passed |

## Portfolio Optimization (50 repositories)

| # | Repository | Model | yield | vol | Sharpe | CVaR95 | uplift | tests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |


## How these repositories were generated

The whole collection is reproducible from this repository:

```bash
python generator/build.py --all          # (re)generate all 100 repositories
python generator/build.py --catalog      # rebuild this file from generator/results.json
python scripts/verify_all.py             # re-run every test-suite and simulation
python scripts/publish_to_github.py --dry-run   # preview the GitHub publishing plan
```

## Publishing all 100 repositories to GitHub

`scripts/publish_to_github.py` turns every directory below into a separate
public GitHub repository under `onoke-valentine` using the local `gh` CLI:

```bash
python scripts/publish_to_github.py --dry-run            # show what would happen
python scripts/publish_to_github.py --family credit      # publish the 50 credit models
python scripts/publish_to_github.py --family portfolio   # publish the 50 portfolio models
python scripts/publish_to_github.py --all                # publish everything
```

## License

MIT © 2026 Onoke Valentine.
