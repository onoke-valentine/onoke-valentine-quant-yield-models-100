#!/usr/bin/env python3
"""Build ``docs/data.js`` for the GitHub Pages site from the benchmark results.

The site itself is plain HTML/CSS/JS (no build step, no dependencies); this
script only serialises the verified benchmark results in
``generator/results.json`` (plus a one-line description scraped from each
model's README) into a single JavaScript file the page can consume.

Usage::

    python scripts/build_site_data.py
"""

from __future__ import annotations

import datetime as _dt
import json
import pathlib
import re
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "generator" / "results.json"
CATALOG = ROOT / "CATALOG.md"
OUT = ROOT / "docs" / "data.js"

FAMILY_LABELS = {
    "credit": "Credit Derivative Optimization",
    "portfolio": "Portfolio Optimization",
}
PLANNED_PER_FAMILY = {"credit": 50, "portfolio": 50}


def repo_urls() -> dict:
    """Derive the canonical GitHub / Pages URLs from the git remote."""
    url = "https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100"
    try:
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", remote)
        if m:
            owner, name = m.group(1), m.group(2)
            url = f"https://github.com/{owner}/{name}"
    except Exception:
        pass
    owner, name = url.rsplit("/", 2)[-2:]
    return {
        "url": url,
        "owner": owner,
        "name": name,
        "pagesUrl": f"https://{owner}.github.io/{name}/",
    }


def clean_inline(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # markdown links
    text = text.replace("`", "").replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def blurb_for(rel_dir: str) -> str:
    """First descriptive paragraph of a model README, condensed to one line."""
    readme = ROOT / rel_dir / "README.md"
    if not readme.exists():
        return ""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", readme.read_text(encoding="utf-8")) if p.strip()]
    for i, p in enumerate(paragraphs):
        if p.startswith("**Model") and i + 1 < len(paragraphs):
            text = clean_inline(paragraphs[i + 1])
            if len(text) > 220:
                cut = text[:220].rsplit(" ", 1)[0]
                text = cut.rstrip(",;:") + " …"
            return text
    return ""


def tests_passed_per_family() -> dict:
    """Count 'passed' rows per family by parsing CATALOG.md."""
    counts = {"credit": 0, "portfolio": 0}
    if not CATALOG.exists():
        return counts
    family = None
    for line in CATALOG.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Credit Derivative Optimization"):
            family = "credit"
        elif line.startswith("## Portfolio Optimization"):
            family = "portfolio"
        elif family and re.match(r"^\|\s*\d+\s*\|", line) and line.rstrip().endswith("| passed |"):
            counts[family] += 1
    return counts


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 6) if values else None


def main() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    tests = tests_passed_per_family()
    urls = repo_urls()

    models = []
    for slug, entry in sorted(results.items(), key=lambda kv: kv[1]["index"]):
        m = entry["metrics"]
        models.append({
            "slug": slug,
            "index": entry["index"],
            "family": entry["family"],
            "dir": entry["dir"],
            "title": m["title"],
            "blurb": blurb_for(entry["dir"]),
            "yield": m["ann_yield"],
            "vol": m["ann_vol"],
            "sharpe": m["sharpe"],
            "sortino": m.get("sortino"),
            "cvar95": m["cvar95"],
            "maxdd": m.get("max_drawdown"),
            "uplift": m["sharpe_uplift"],
            "benchYield": m["benchmark_ann_yield"],
            "benchVol": m["benchmark_ann_vol"],
            "benchSharpe": m["benchmark_sharpe"],
            "benchCvar95": m.get("benchmark_cvar95"),
            "hitRate": m.get("hit_rate"),
            "alpha": m.get("alpha"),
            "beta": m.get("beta"),
            "nPaths": m.get("n_paths"),
            "nPeriods": m.get("n_periods"),
            "output": entry["output"],
        })

    def family_summary(fid):
        fam = [x for x in models if x["family"] == fid]
        return {
            "id": fid,
            "label": FAMILY_LABELS.get(fid, fid),
            "planned": PLANNED_PER_FAMILY.get(fid, len(fam)),
            "count": len(fam),
            "meanYield": mean(x["yield"] for x in fam),
            "meanVol": mean(x["vol"] for x in fam),
            "meanSharpe": mean(x["sharpe"] for x in fam),
            "meanBenchSharpe": mean(x["benchSharpe"] for x in fam),
            "meanCvar95": mean(x["cvar95"] for x in fam),
            "beating": sum(1 for x in fam if x["uplift"] > 0),
            "testsPassing": tests.get(fid, 0),
        }

    families = [family_summary("credit"), family_summary("portfolio")]
    n_paths = {x["nPaths"] for x in models if x.get("nPaths")}
    n_periods = {x["nPeriods"] for x in models if x.get("nPeriods")}

    payload = {
        "generated": _dt.date.today().isoformat(),
        "repo": urls,
        "planned": sum(PLANNED_PER_FAMILY.values()),
        "summary": {
            "published": len(models),
            "meanYield": mean(x["yield"] for x in models),
            "meanVol": mean(x["vol"] for x in models),
            "meanSharpe": mean(x["sharpe"] for x in models),
            "meanBenchSharpe": mean(x["benchSharpe"] for x in models),
            "meanCvar95": mean(x["cvar95"] for x in models),
            "beating": sum(1 for x in models if x["uplift"] > 0),
            "testsPassing": sum(tests.values()),
        },
        "scenarios": {
            "nPaths": sorted(n_paths)[0] if len(n_paths) == 1 else None,
            "nPeriods": sorted(n_periods)[0] if len(n_periods) == 1 else None,
        },
        "families": families,
        "models": models,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "// Generated by scripts/build_site_data.py — do not edit by hand.\n"
        "// Source of truth: generator/results.json (benchmark output of every model).\n"
        "window.QY = " + json.dumps(payload, ensure_ascii=True, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB, "
          f"{len(models)} models, tests passing {sum(tests.values())})")


if __name__ == "__main__":
    main()
