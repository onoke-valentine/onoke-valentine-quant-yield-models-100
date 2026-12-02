#!/usr/bin/env python3
"""Publish the generated model repositories as standalone public GitHub repositories.

Every generated repository (``credit/credit-NN-slug``, ``portfolio/portfolio-NN-slug``)
is copied to a temporary directory, given a fresh git history and pushed to a new public
repository ``onoke-valentine/<name>`` created with ``gh``.  Repositories that already exist
on GitHub are skipped unless ``--update`` is given, in which case the freshly built content
is pushed with ``--force-with-lease`` so that the GitHub copy matches the build exactly.

Usage::

    python3 scripts/publish_to_github.py --dry-run              # list what would be published
    python3 scripts/publish_to_github.py                        # publish everything not yet on GitHub
    python3 scripts/publish_to_github.py --only 44 45 46        # publish specific indexes
    python3 scripts/publish_to_github.py --family credit --update   # re-push all credit repos

The script needs ``gh`` authenticated as ``onoke-valentine``; ``gh auth setup-git`` is run
once so that ``git push`` over https uses the same credentials.  A record of every published
repository is kept in ``generator/published.json``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "generator" / "results.json"
PUBLISHED = ROOT / "generator" / "published.json"
ORG = "onoke-valentine"
GIT_NAME = "onoke-valentine"
GIT_EMAIL = "245456116+onoke-valentine@users.noreply.github.com"
TOPICS = {
    "credit": ["quantitative-finance", "credit-risk", "credit-derivatives", "python", "numpy", "scipy", "monte-carlo"],
    "portfolio": ["quantitative-finance", "portfolio-optimization", "python", "numpy", "scipy", "monte-carlo"],
}
IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", "*.pyo", ".git", ".venv")


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    return proc


def gh_repo_exists(name: str) -> bool:
    proc = run(["gh", "repo", "view", f"{ORG}/{name}", "--json", "name"], check=False)
    return proc.returncode == 0


def load_results() -> dict:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def load_published() -> dict:
    return json.loads(PUBLISHED.read_text()) if PUBLISHED.exists() else {}


def save_published(record: dict) -> None:
    PUBLISHED.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


def candidate_dirs(family: str | None, only: set[int] | None) -> list[Path]:
    dirs: list[Path] = []
    for fam in ("credit", "portfolio"):
        if family and family != fam:
            continue
        base = ROOT / fam
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not (d / "model.py").is_file():
                continue
            try:
                idx = int(d.name.split("-")[1])
            except (IndexError, ValueError):
                continue
            if only and idx not in only:
                continue
            dirs.append(d)
    return dirs


def publish_one(d: Path, results: dict, update: bool, dry_run: bool) -> str:
    name = d.name
    rec = results.get(name) or {}
    title = rec.get("title") or name
    family = rec.get("family") or name.split("-")[0]
    index = rec.get("index") or int(name.split("-")[1])
    pretty = "Credit Derivative Optimization" if family == "credit" else "Portfolio Optimization"
    description = f"{title} — quant yield model {int(index):02d}/100 ({pretty}). Standalone Python: model.py, run_simulation.py, tests."
    url = f"https://github.com/{ORG}/{name}"

    exists = gh_repo_exists(name)
    if exists and not update:
        return f"skip      {name} (already on GitHub)"

    tmp = Path(tempfile.mkdtemp(prefix="qym-publish-"))
    try:
        work = tmp / name
        shutil.copytree(d, work, ignore=IGNORE)
        run(["git", "init", "-q", "-b", "main"], cwd=work)
        run(["git", "add", "-A"], cwd=work)
        run(["git", "-c", f"user.name={GIT_NAME}", "-c", f"user.email={GIT_EMAIL}", "commit", "-q",
             "-m", f"{title}: model {int(index):02d}/100 ({pretty})", "--allow-empty"], cwd=work)
        if dry_run:
            return f"{'update' if exists else 'create':9s} {name} -> {url} (dry run)"
        if exists:
            remote = run(["git", "remote", "get-url", "origin"], cwd=work, check=False)
            if remote.returncode != 0:
                run(["git", "remote", "add", "origin", f"https://github.com/{ORG}/{name}.git"], cwd=work)
            run(["git", "push", "-q", "--force-with-lease", "origin", "main"], cwd=work)
            run(["gh", "repo", "edit", f"{ORG}/{name}", "--description", description], cwd=work, check=False)
            action = "update"
        else:
            run(["gh", "repo", "create", f"{ORG}/{name}", "--public", "--description", description,
                 "--source", str(work), "--remote", "origin", "--push"], cwd=work)
            action = "create"
        topics = TOPICS.get(family, TOPICS["credit"])
        cmd = ["gh", "repo", "edit", f"{ORG}/{name}"]
        for t in topics:
            cmd += ["--add-topic", t]
        run(cmd, cwd=work, check=False)
        return f"{action:9s} {name} -> {url}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", type=int, default=None, help="publish only these model indexes")
    parser.add_argument("--family", choices=["credit", "portfolio"], default=None)
    parser.add_argument("--update", action="store_true", help="re-push repositories that already exist")
    parser.add_argument("--dry-run", action="store_true", help="show what would happen without touching GitHub")
    args = parser.parse_args(argv)

    run(["gh", "auth", "setup-git"], check=False)
    results = load_results()
    published = load_published()
    dirs = candidate_dirs(args.family, set(args.only) if args.only else None)
    if not dirs:
        print("nothing to publish", file=sys.stderr)
        return 1

    failures = 0
    for d in dirs:
        try:
            line = publish_one(d, results, args.update, args.dry_run)
        except Exception as exc:  # noqa: BLE001 - report and carry on with the next repository
            line = f"FAILED    {d.name}: {exc}"
            failures += 1
        print(line, flush=True)
        if not args.dry_run and not line.startswith("FAILED") and not line.startswith("skip"):
            published[d.name] = {
                "url": f"https://github.com/{ORG}/{d.name}",
                "pushed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "title": (results.get(d.name) or {}).get("title"),
                "index": (results.get(d.name) or {}).get("index"),
                "family": (results.get(d.name) or {}).get("family"),
            }
            save_published(published)
    summary = f"published {len(dirs) - failures} of {len(dirs)} repositories ({failures} failures)"
    print(summary + (" (dry run, nothing written)" if args.dry_run else f"; record in {PUBLISHED.relative_to(ROOT)}"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
