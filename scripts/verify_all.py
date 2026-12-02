#!/usr/bin/env python3
"""Re-run the test-suite of every generated repository and report the outcome.

Usage::

    python scripts/verify_all.py                       # all 100 repositories
    python scripts/verify_all.py --family portfolio    # one family only
    python scripts/verify_all.py --only 87 96 100      # selected model indexes
    python scripts/verify_all.py --sim                 # also re-run run_simulation.py
    python scripts/verify_all.py --jobs 2              # repositories verified in parallel

For every repository directory under ``credit/`` and ``portfolio/`` the script runs
``pytest -q`` in a fresh subprocess (and, with ``--sim``, ``python run_simulation.py``
as well), prints one line per repository and a summary, and exits with a non-zero
status as soon as one test-suite fails, so it can gate a publish.  Nothing is
written apart from pytest's own cache directories.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = ("credit", "portfolio")
PER_REPO_TIMEOUT = 60 * 60  # seconds; the largest Monte-Carlo test-suites take a few minutes


def repositories(family: str | None, only: set[int] | None) -> list[tuple[int, str, Path]]:
    """Repository directories as ``(index, family, path)``, ordered by model index."""
    found = []
    for fam in FAMILIES:
        if family and fam != family:
            continue
        base = ROOT / fam
        if not base.is_dir():
            continue
        for path in sorted(base.iterdir()):
            m = re.match(rf"^{fam}-(\d{{2,3}})-", path.name)
            if not (path / "tests" / "test_model.py").is_file() or not m:
                continue
            index = int(m.group(1))
            if only and index not in only:
                continue
            found.append((index, fam, path))
    return sorted(found)


def verify(index: int, family: str, path: Path, sim: bool) -> dict:
    record = {"index": index, "family": family, "path": path, "tests": "passed", "sim": "skipped",
              "n_tests": 0, "seconds": 0.0, "detail": ""}
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"],   # -q comes from pyproject
                              cwd=path, capture_output=True, text=True, timeout=PER_REPO_TIMEOUT)
        out = proc.stdout + proc.stderr
        m = re.search(r"(\d+) passed", out)
        record["n_tests"] = int(m.group(1)) if m else 0
        if proc.returncode != 0:
            record["tests"] = "FAILED"
            record["detail"] = "\n".join(out.strip().splitlines()[-12:])
        elif sim:
            proc = subprocess.run([sys.executable, "run_simulation.py"], cwd=path,
                                  capture_output=True, text=True, timeout=PER_REPO_TIMEOUT)
            record["sim"] = "ok" if proc.returncode == 0 else "FAILED"
            if proc.returncode != 0:
                record["detail"] = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-12:])
    except subprocess.TimeoutExpired:
        record["tests"] = "TIMEOUT"
    record["seconds"] = time.time() - t0
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=list(FAMILIES), default=None)
    parser.add_argument("--only", nargs="*", type=int, default=None, help="model indexes to verify")
    parser.add_argument("--sim", action="store_true", help="also re-run run_simulation.py in each repository")
    parser.add_argument("--jobs", type=int, default=2, help="repositories verified concurrently")
    args = parser.parse_args(argv)

    repos = repositories(args.family, set(args.only) if args.only else None)
    if not repos:
        print("no repositories found", file=sys.stderr)
        return 2
    print(f"verifying {len(repos)} repositories with {args.jobs} worker(s){' (+ simulations)' if args.sim else ''}\n")
    t0 = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(verify, idx, fam, path, args.sim) for idx, fam, path in repos]
        for fut in futures:
            r = fut.result()
            results.append(r)
            rel = str(r["path"].relative_to(ROOT))
            line = f"[{r['index']:3d}] {rel:75s} tests={r['tests']:<7s} ({r['n_tests']:2d} tests, {r['seconds']:6.1f}s) sim={r['sim']}"
            print(line + (f"\n      {r['detail']}" if r["detail"] else ""), flush=True)
    results.sort(key=lambda r: r["index"])
    failing = [r for r in results if r["tests"] != "passed" or (args.sim and r["sim"] != "ok")]
    print(f"\n{len(results) - len(failing)}/{len(results)} repositories verified in {time.time() - t0:.0f}s"
          + (f"; FAILED: {', '.join(str(r['index']) for r in failing)}" if failing else ""))
    return 1 if failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
