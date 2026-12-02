"""Build the 100 standalone quantitative-yield repositories.

Each repository is generated from a *spec* (see ``generator/specs/*``) plus the
shared templates in ``generator/templates.py``.  After writing the files the
builder

1. runs ``pytest -q`` inside the repository and records the verdict,
2. runs ``run_simulation.py`` and captures the benchmark output,
3. renders ``README.md`` with that captured output embedded, and
4. stores the benchmark metrics in ``generator/results.json`` which
   ``--catalog`` turns into ``CATALOG.md``.

Usage::

    python generator/build.py --specs generator/specs/credit_01_10.py
    python generator/build.py --all
    python generator/build.py --catalog
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_PATH = HERE / "results.json"
CATALOG_REPO = "onoke-valentine-quant-yield-models-100"
ORG = "onoke-valentine"

sys.path.insert(0, str(HERE))
import templates  # noqa: E402  (local import on purpose)


# ---------------------------------------------------------------------------
# spec loading
# ---------------------------------------------------------------------------


def load_spec_file(path: Path) -> list[dict]:
    """Import a spec module and return its ``SPECS`` list."""
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    specs = list(getattr(module, "SPECS"))
    for entry in specs:
        entry["_spec_file"] = str(path)
    return specs


def load_all_specs() -> list[dict]:
    files = sorted(p for p in (HERE / "specs").glob("*.py") if not p.name.startswith("_"))
    specs: list[dict] = []
    for path in files:
        specs.extend(load_spec_file(path))
    specs.sort(key=lambda s: s["index"])
    _validate(specs)
    return specs


def _validate(specs: list[dict]) -> None:
    indexes = [s["index"] for s in specs]
    if len(set(indexes)) != len(indexes):
        dupes = sorted({i for i in indexes if indexes.count(i) > 1})
        raise SystemExit(f"duplicate model indexes: {dupes}")
    slugs = [s["slug"] for s in specs]
    if len(set(slugs)) != len(slugs):
        raise SystemExit("duplicate slugs in spec registry")
    for spec in specs:
        for key in ("slug", "title", "summary", "math", "code", "defaults", "family"):
            if key not in spec:
                raise SystemExit(f"{spec.get('slug', '?')}: spec is missing {key!r}")
        for key in ("n_paths", "seed", "ppy", "T"):
            if key not in spec["defaults"]:
                raise SystemExit(f"{spec['slug']}: DEFAULTS must contain {key!r}")
        if spec["family"] not in ("credit", "portfolio"):
            raise SystemExit(f"{spec['slug']}: family must be 'credit' or 'portfolio'")
        sweep = spec.get("sweep")
        if sweep:
            if sweep[0] not in spec["defaults"]:
                raise SystemExit(f"{spec['slug']}: sweep parameter {sweep[0]!r} is not in DEFAULTS")
            if not sweep[1]:
                raise SystemExit(f"{spec['slug']}: sweep needs at least one value")
        if spec.get("risk_test") and "risk_aversion" not in spec["defaults"]:
            raise SystemExit(f"{spec['slug']}: risk_test=True requires a risk_aversion default")


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------


def _carry_doc() -> str:
    """The shared 'how the yield is computed' paragraph appended to every README."""
    sys.path.insert(0, str(HERE / "specs"))
    from _common import CARRY_DOC  # local import to keep the module importable

    return CARRY_DOC.strip()


def format_defaults(defaults: dict) -> str:
    lines = ["{"]
    for key, value in defaults.items():
        lines.append(f"    {key!r}: {value!r},")
    lines.append("}")
    return "\n".join(lines)


def params_table(defaults: dict, docs: dict) -> str:
    rows = []
    for key, value in defaults.items():
        description = docs.get(key, "")
        if not description:
            description = {
                "n_paths": "Number of Monte-Carlo scenarios.",
                "seed": "Random seed of the base case (results are reproducible).",
                "ppy": "Periods per year used for annualisation.",
                "T": "Number of simulated periods (horizon = `T / ppy` years).",
            }.get(key, "Model parameter.")
        shown = f"`{value}`"
        rows.append(f"| `{key}` | {shown} | {description} |")
    return "\n".join(rows)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def repo_name(spec: dict) -> str:
    return f"{spec['family']}-{spec['index']:02d}-{spec['slug']}"


def repo_dir(spec: dict) -> Path:
    return ROOT / spec["family"] / repo_name(spec)


def render_files(spec: dict, benchmark_output: str = "", test_count: int = 0) -> dict[str, str]:
    name = repo_name(spec)
    mapping = {
        "TITLE": spec["title"],
        "SLUG": name,
        "FAMILY": spec["family"],
        "FAMILY_PRETTY": "Credit Derivative Optimization"
        if spec["family"] == "credit"
        else "Portfolio Optimization",
        "FAMILY_KEYWORD": "credit-derivatives" if spec["family"] == "credit" else "portfolio-optimization",
        "INDEX": spec["index"],
        "SUMMARY": spec["summary"].strip(),
        "SUMMARY_ONE_LINE": " ".join(spec["summary"].split()),
        "IMPORTS": spec.get("imports", "").rstrip(),
        "DEFAULTS_LIT": format_defaults(spec["defaults"]),
        "SPEC_CODE": spec["code"].strip("\n"),
        "SWEEP_NAME": spec.get("sweep", ("risk_aversion", []))[0],
        "BENCH_N_PATHS": min(4000, int(spec["defaults"]["n_paths"])) if int(spec["defaults"]["n_paths"]) >= 2000 else 2000,
        "TEST_N_PATHS": 1500 if int(spec["defaults"]["n_paths"]) >= 4000 else max(500, int(spec["defaults"]["n_paths"]) // 3),
        "SWEEP_VALUES_LIT": repr(list(spec.get("sweep", (None, []))[1])),
        "MATH": spec["math"].strip() + "\n\n" + _carry_doc(),
        "PARAMS_ROWS": params_table(spec["defaults"], spec.get("params_doc", {})),
        "BENCHMARK_OUTPUT": benchmark_output.rstrip(),
        "CATALOG_REPO": CATALOG_REPO,
        "TEST_COUNT": test_count,
        "NOTES": (spec.get("notes") or _default_notes(spec)).strip(),
        "ENTRY_POINT": f"qym-{name}".replace("-", "_"),
        "WEIGHT_TEST": templates.WEIGHT_TEST_LONG_ONLY
        if spec.get("weights") == "long_only"
        else templates.WEIGHT_TEST_LONG_SHORT
        if spec.get("weights") == "long_short"
        else templates.WEIGHT_TEST_HEDGED
        if spec.get("weights") == "hedged"
        else templates.WEIGHT_TEST_CASH_LEG
        if spec.get("weights") == "cash_leg"
        else "",
        "RISK_TEST": templates.RISK_TEST if spec.get("risk_test") else "",
        "EXTRA_TESTS": spec.get("extra_tests", "").strip("\n"),
    }
    metrics = spec.get("_metrics") or {}
    mapping.update(_headline(metrics))
    return {
        "model.py": templates.render(templates.MODEL_TEMPLATE, mapping),
        "run_simulation.py": templates.render(templates.RUN_TEMPLATE, mapping),
        "tests/test_model.py": templates.render(templates.TEST_TEMPLATE, mapping),
        "README.md": templates.render(templates.README_TEMPLATE, mapping),
        "requirements.txt": templates.REQUIREMENTS_TEMPLATE,
        "pyproject.toml": templates.render(templates.PYPROJECT_TEMPLATE, mapping),
        "LICENSE": templates.LICENSE_TEMPLATE,
        ".gitignore": templates.GITIGNORE_TEMPLATE,
    }


def _default_notes(spec: dict) -> str:
    return (
        "The model is deliberately self-contained: parameters are calibrated to\n"
        "plausible but illustrative values, and the benchmark is an equal-weighted\n"
        "naive book simulated on exactly the same scenarios, so differences are\n"
        "attributable to the model rather than to the scenario draw. Natural\n"
        "extensions are: calibrating the parameters to market data, adding\n"
        "transaction costs and liquidity haircuts, and re-running the sensitivity\n"
        "sweep in `run_simulation.py` over the region your book actually occupies."
    )


def _pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _headline(metrics: dict) -> dict:
    if not metrics:
        return {
            "HEADLINE_YIELD": "—",
            "HEADLINE_SHARPE": "—",
            "HEADLINE_BENCH_YIELD": "—",
            "HEADLINE_BENCH_SHARPE": "—",
            "HEADLINE_UPLIFT": "—",
            "SEED": 7,
        }
    uplift = metrics.get("sharpe_uplift")
    return {
        "HEADLINE_YIELD": _pct(metrics["ann_yield"]),
        "HEADLINE_SHARPE": f"{metrics['sharpe']:.2f}",
        "HEADLINE_BENCH_YIELD": _pct(metrics.get("benchmark_ann_yield", 0.0)),
        "HEADLINE_BENCH_SHARPE": f"{metrics.get('benchmark_sharpe', 0.0):.2f}",
        "HEADLINE_UPLIFT": f"{uplift:+.2f}" if uplift is not None else "—",
        "SEED": metrics.get("seed", 7),
    }


# ---------------------------------------------------------------------------
# build / verify
# ---------------------------------------------------------------------------


def _run(cmd: list[str], cwd: Path, timeout: int = 900) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, env=env
    )


def build_repo(spec: dict, run_tests: bool = True, run_sim: bool = True) -> dict:
    target = repo_dir(spec)
    if target.exists():
        shutil.rmtree(target)
    (target / "tests").mkdir(parents=True)

    files = render_files(spec)
    for rel, content in files.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    record = {
        "index": spec["index"],
        "slug": repo_name(spec),
        "topic": spec["slug"],
        "title": spec["title"],
        "family": spec["family"],
        "dir": str(target.relative_to(ROOT)),
        "summary": " ".join(spec["summary"].split())[:400],
        "tests": "skipped",
        "test_output": "",
        "simulation": "skipped",
        "output": "",
    }

    if run_tests:
        proc = _run([sys.executable, "-m", "pytest", "-q", "tests"], target)
        record["tests"] = "passed" if proc.returncode == 0 else "FAILED"
        tail = (proc.stdout or "").strip().splitlines()[-3:]
        record["test_output"] = " | ".join(tail)
        if proc.returncode != 0:
            record["test_detail"] = (proc.stdout + "\n" + proc.stderr)[-6000:]

    if run_sim:
        proc = _run([sys.executable, "run_simulation.py"], target)
        record["simulation"] = "ok" if proc.returncode == 0 else "FAILED"
        if proc.returncode == 0:
            record["output"] = proc.stdout.strip()
            payload_line = [
                line for line in proc.stdout.splitlines() if line.startswith("BENCHMARK_JSON")
            ]
            if payload_line:
                record["metrics"] = json.loads(payload_line[-1].split(" ", 1)[1])
        else:
            record["sim_detail"] = (proc.stdout + "\n" + proc.stderr)[-6000:]

    if not run_tests and not run_sim:
        # re-render only: keep the previously captured test/simulation evidence
        stored = load_results().get(record["slug"]) or {}
        for key in ("tests", "test_output", "test_detail", "simulation", "output", "metrics", "sim_detail"):
            if key in stored:
                record[key] = stored[key]
    metrics = record.get("metrics") or {}
    spec["_metrics"] = metrics
    test_count = len(re.findall(r"^def test_", files["tests/test_model.py"], flags=re.M))
    # README needs the captured benchmark output, so it is rendered last.
    (target / "README.md").write_text(
        render_files(spec, record["output"], test_count)["README.md"], encoding="utf-8"
    )
    record["test_count"] = test_count
    return record


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {}


def save_results(results: dict) -> None:
    RESULTS_PATH.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# catalogue
# ---------------------------------------------------------------------------


def _cell(value, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "pct":
        return f"{100 * value:+.2f}%"
    if kind == "f2":
        return f"{value:.2f}"
    return str(value)


PUBLISHED_PATH = HERE / "published.json"


def _repo_url(rec: dict) -> str:
    """Link to the model's code: its standalone repository once published, else its folder in the catalogue repository."""
    published = json.loads(PUBLISHED_PATH.read_text()) if PUBLISHED_PATH.exists() else {}
    if rec["slug"] in published:
        return f"https://github.com/{ORG}/{rec['slug']}"
    return f"https://github.com/{ORG}/{CATALOG_REPO}/tree/main/{rec.get('dir') or rec['family'] + '/' + rec['slug']}"


def _table(rows: list[dict]) -> str:
    head = (
        "| # | Repository | Model | yield | vol | Sharpe | CVaR95 | uplift | tests |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    body = []
    for rec in rows:
        m = rec.get("metrics") or {}
        name = rec["slug"]
        body.append(
            "| {idx} | [`{name}`]({url}) | {title} | {y} | {v} | {s} | {c} | {u} | {t} |".format(
                idx=rec["index"],
                name=name,
                url=_repo_url(rec),
                title=rec["title"],
                y=_cell(m.get("ann_yield"), "pct"),
                v=_cell(m.get("ann_vol"), "pct"),
                s=_cell(m.get("sharpe"), "f2"),
                c=_cell(m.get("cvar95"), "pct"),
                u=_cell(m.get("sharpe_uplift"), "f2"),
                t=rec.get("tests", "—"),
            )
        )
    return head + "\n".join(body)


def _summary_block(results: dict) -> str:
    def agg(family: str) -> dict:
        recs = [r for r in results.values() if r["family"] == family and r.get("metrics")]
        if not recs:
            return {}
        yields = [r["metrics"]["ann_yield"] for r in recs]
        sharpes = [r["metrics"]["sharpe"] for r in recs]
        bench = [r["metrics"].get("benchmark_sharpe") for r in recs if r["metrics"].get("benchmark_sharpe") is not None]
        beating = sum(
            1
            for r in recs
            if r["metrics"].get("sharpe_uplift") is not None and r["metrics"]["sharpe_uplift"] > 0
        )
        return {
            "n": len(recs),
            "mean_yield": sum(yields) / len(yields),
            "mean_sharpe": sum(sharpes) / len(sharpes),
            "mean_bench_sharpe": (sum(bench) / len(bench)) if bench else float("nan"),
            "beating": beating,
            "passing": sum(1 for r in recs if r.get("tests") == "passed"),
        }

    lines = ["| Family | Models | Mean yield | Mean Sharpe | Mean benchmark Sharpe | Models beating benchmark | Tests passing |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for family, label in (("credit", "Credit Derivative Optimization"), ("portfolio", "Portfolio Optimization")):
        a = agg(family)
        if not a:
            lines.append(f"| {label} | 0 | — | — | — | — | — |")
            continue
        lines.append(
            f"| {label} | {a['n']} | {100 * a['mean_yield']:+.2f}% | {a['mean_sharpe']:.2f} | "
            f"{a['mean_bench_sharpe']:.2f} | {a['beating']}/{a['n']} | {a['passing']}/{a['n']} |"
        )
    return "\n".join(lines)


def write_catalog(results: dict) -> Path:
    ordered = sorted(results.values(), key=lambda r: r["index"])
    credit = [r for r in ordered if r["family"] == "credit"]
    portfolio = [r for r in ordered if r["family"] == "portfolio"]
    intro = (
        "This is the master catalogue of the collection: **100 standalone Python "
        "repositories, 50 on credit derivative optimisation and 50 on portfolio "
        "optimisation**, each using a mathematical model to determine a high "
        "risk-adjusted portfolio yield."
    )
    mapping = {
        "INTRO": intro,
        "SUMMARY_TABLE": _summary_block(results),
        "CREDIT_TABLE": _table(credit),
        "PORTFOLIO_TABLE": _table(portfolio),
    }
    path = ROOT / "CATALOG.md"
    path.write_text(templates.render(templates.CATALOG_TEMPLATE, mapping), encoding="utf-8")
    return path


def write_root_readme() -> Path:
    path = ROOT / "README.md"
    path.write_text(templates.ROOT_README_TEMPLATE, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", nargs="*", default=None, help="spec files to build")
    parser.add_argument("--all", action="store_true", help="build every spec")
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these indexes")
    parser.add_argument("--catalog", action="store_true", help="(re)write CATALOG.md and README.md")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args(argv)

    if args.catalog:
        results = load_results()
        stale = [k for k, v in results.items() if not (ROOT / v.get("dir", "")).is_dir()]
        for k in stale:                                                          # superseded slugs / abandoned models
            del results[k]
        if stale:
            save_results(results)
            print("dropped stale records:", ", ".join(stale))
        write_catalog(results)
        write_root_readme()
        print(f"wrote CATALOG.md and README.md from {len(results)} results")
        return 0

    if args.specs:
        specs: list[dict] = []
        for item in args.specs:
            specs.extend(load_spec_file(Path(item)))
        specs.sort(key=lambda s: s["index"])
    elif args.all:
        specs = load_all_specs()
    else:
        parser.error("pass --specs <files> or --all (or --catalog)")
        return 2

    if args.only:
        wanted = {int(v) for v in args.only}
        specs = [s for s in specs if s["index"] in wanted]

    results = load_results()
    failures = 0
    for spec in specs:
        record = build_repo(spec, run_tests=not args.skip_tests, run_sim=not args.skip_sim)
        results[record["slug"]] = record
        m = record.get("metrics") or {}
        status = f"tests={record['tests']} sim={record['simulation']}"
        if record.get("metrics"):
            status += (
                f" yield={100 * m['ann_yield']:+.2f}% vol={100 * m['ann_vol']:.2f}% "
                f"sharpe={m['sharpe']:.2f} (bench {m.get('benchmark_sharpe', float('nan')):.2f})"
            )
        flag = "" if (record["tests"] == "passed" and record["simulation"] == "ok") else "  <<< PROBLEM"
        if flag:
            failures += 1
        print(f"[{record['index']:3d}] {record['slug']:<52} {status}{flag}", flush=True)
        save_results(results)

    print(f"\nbuilt {len(specs)} repositories, {failures} with problems")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
