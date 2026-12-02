# onoke-valentine-quant-yield-models-100

**100 standalone, runnable Python repositories that use mathematical models to
maximise risk-adjusted portfolio yield** — 50 on *Credit Derivative
Optimization* and 50 on *Portfolio Optimization*.

Each repository contains exactly the same seven artefacts:

| File | Contents |
| --- | --- |
| `model.py` | A **distinct** NumPy/SciPy implementation of one mathematical model: parameters, `simulate()` and a shared risk-adjusted yield harness. |
| `run_simulation.py` | Executable driver printing the base-case benchmark, a multi-seed robustness check and a sensitivity sweep. |
| `tests/test_model.py` | Pytest suite — reproducibility, finiteness, feasibility and model-specific behaviour. **All 100 verified passing.** |
| `README.md` | The mathematical formulation (LaTeX), parameter table, quick start and the captured benchmark yield output. |
| `requirements.txt` | `numpy`, `scipy`, `pytest`. |
| `pyproject.toml` | Packaging metadata, entry point and pytest configuration. |
| `LICENSE` | MIT. |

**Live catalogue:** <https://onoke-valentine.github.io/onoke-valentine-quant-yield-models-100/>
— an interactive GitHub Pages site: sortable benchmark tables, risk/reward
charts, per-model captured output, and a **published documentation page for
every model** (its README rendered with the mathematical formulation as native
MathML). Served from `docs/`.

Start with **[CATALOG.md](CATALOG.md)** — it lists all 100 models with their
benchmark yield, volatility, Sharpe ratio, 95% CVaR and test status.

## Layout

```
credit/        50 repositories: credit-01-merton-distance-to-default ... credit-50-...
portfolio/     50 repositories: portfolio-51-markowitz-mean-variance ... portfolio-100-...
generator/     spec registry + templates + builder that produces the 100 repositories
scripts/       verify_all.py (re-runs every test-suite), publish_to_github.py, build_site_data.py, build_model_pages.py
docs/          GitHub Pages site (plain HTML/CSS/JS + per-model pages rendered from each README)
CATALOG.md     master catalogue with benchmark yields for all 100 models
```

## Run one repository

```bash
cd credit/credit-01-merton-distance-to-default
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_simulation.py     # prints the risk-adjusted yield benchmark
pytest -q                    # runs the test-suite
```

## Regenerate / verify / publish the whole collection

```bash
python generator/build.py --all                 # rebuild all 100 repositories from their specs
python generator/build.py --catalog             # rewrite CATALOG.md from the stored benchmark results
python scripts/build_site_data.py               # refresh docs/data.js for the GitHub Pages site
python scripts/build_model_pages.py               # re-render docs/models/<slug>/ pages from each README (pip install markdown latex2mathml)
python scripts/verify_all.py                   # re-run every test-suite (add --sim to re-run simulations)
python scripts/publish_to_github.py --dry-run  # preview the GitHub publishing plan
python scripts/publish_to_github.py            # publish each repository as its own public repo
python scripts/publish_to_github.py --update   # re-push repositories that already exist
```

`scripts/verify_all.py` runs `pytest -q` in every repository (two at a time by
default) and exits with a non-zero status if any suite fails.  Each repository
directory is self-contained, so `scripts/publish_to_github.py` can publish every
one of them as a standalone public repository under `onoke-valentine`; it
accepts `--family credit|portfolio` and `--only N ...` to publish a subset and
uses the local, already-authenticated `gh` CLI (`gh auth status`) — it never
asks for, reads or stores credentials.

## The shared benchmark harness

All 100 models report the same statistics so their yields are comparable:

* **ann yield** — annualised yield averaged over scenarios
* **ann vol** — annualised volatility of period returns
* **Sharpe / Sortino** — yield per unit of total / downside volatility
* **VaR95 / CVaR95** — 5th percentile and tail mean of the annualised yield distribution
* **MaxDD** — expected maximum drawdown of a simulated path
* **alpha / beta** — regression of the strategy's period returns on the benchmark's

## License

MIT © 2026 Onoke Valentine.
