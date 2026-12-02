#!/usr/bin/env python3
"""Render every model's README.md to a standalone page on the GitHub Pages site.

For each entry in ``generator/results.json`` this script converts the model's
``README.md`` (Markdown + LaTeX) into ``docs/models/<slug>/index.html``:

* Markdown → HTML via the ``markdown`` package (tables, fenced code)
* LaTeX (``$...$`` / ``$$...$$``) → native MathML via ``latex2mathml``,
  so the published pages need **no JavaScript and no CDN** to display maths
* Collection links are rewritten to the site home, ``LICENSE`` links to GitHub
* A sidebar shows the model's benchmark metrics (from results.json) plus
  previous/next navigation

Build-time dependencies only (not needed to view the site)::

    python -m venv .venv
    .venv/bin/pip install markdown latex2mathml
    .venv/bin/python scripts/build_model_pages.py
"""

from __future__ import annotations

import html
import json
import pathlib
import re
import subprocess
import sys

try:
    import markdown as md_lib
    from latex2mathml import converter as l2m
except ImportError:  # pragma: no cover
    sys.exit(
        "build_model_pages.py needs build-time dependencies:\n"
        "  python -m venv .venv && .venv/bin/pip install markdown latex2mathml\n"
        "then re-run with: .venv/bin/python scripts/build_model_pages.py"
    )

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "generator" / "results.json"
DOCS = ROOT / "docs"

FAMILY_LABELS = {"credit": "Credit Derivative Optimization", "portfolio": "Portfolio Optimization"}
PLANNED = 100
#: the collection link in every README (either the historical short name or the repository's real name) → site home
COLLECTION_URL_RE = re.compile(
    r"\]\(https://github\.com/onoke-valentine/(?:onoke-valentine-)?quant-yield-models-100/?\)"
)


def repo_url() -> str:
    try:
        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", remote)
        if m:
            return f"https://github.com/{m.group(1)}/{m.group(2)}"
    except Exception:
        pass
    return "https://github.com/onoke-valentine/onoke-valentine-quant-yield-models-100"


# ── markdown + maths ──────────────────────────────────────────────────

def split_fences(text: str):
    """Split into ('fence'|'prose', chunk) so maths never touches code."""
    chunks, cur, buf = [], "prose", []
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            if cur == "prose":
                if buf:
                    chunks.append(("prose", "".join(buf)))
                buf = [line]
                cur = "fence"
            else:
                buf.append(line)
                chunks.append(("fence", "".join(buf)))
                buf, cur = [], "prose"
        else:
            buf.append(line)
    if buf:
        chunks.append((cur, "".join(buf)))
    return chunks


def protect_maths(prose: str, store: list) -> str:
    def disp(m):
        store.append(("display", m.group(1).strip()))
        return f"\n\nQYMATHD{len(store) - 1}X\n\n"

    text = re.sub(r"\$\$(.+?)\$\$", disp, prose, flags=re.S)

    def inl(m):
        store.append(("inline", m.group(1).strip()))
        return f"QYMATHI{len(store) - 1}X"

    parts = re.split(r"(`[^`\n]*`)", text)  # leave inline-code spans alone
    out = []
    for p in parts:
        if len(p) >= 2 and p.startswith("`") and p.endswith("`"):
            out.append(p)
        else:
            out.append(re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", inl, p))
    return "".join(out)


def mathml(tex: str, display: bool) -> str:
    try:
        return l2m.convert(tex)
    except Exception:
        return f"<code class='math-tex'>{html.escape(tex)}</code>"


def render_markdown(readme: str, rel_dir: str, repo: str) -> tuple[str, int]:
    """README.md → (html body, number of maths fallbacks)."""
    # drop the leading H1 — the page template renders the title
    readme = re.sub(r"^#\s+.*\n+", "", readme, count=1)
    # rewrite links: collection → site home, LICENSE → GitHub
    readme = COLLECTION_URL_RE.sub("](../../)", readme)
    readme = readme.replace("](LICENSE)", f"]({repo}/blob/main/{rel_dir}/LICENSE)")

    store: list = []
    processed = []
    for kind, chunk in split_fences(readme):
        processed.append(chunk if kind == "fence" else protect_maths(chunk, store))
    body = md_lib.markdown("".join(processed), extensions=["tables", "fenced_code", "sane_lists"])

    fallbacks = 0

    def restore(m):
        nonlocal fallbacks
        kind, tex = store[int(m.group(1))]
        out = mathml(tex, kind == "display")
        if "math-tex" in out:
            fallbacks += 1
        if kind == "display":
            return f"<div class='math-display'>{out}</div>"
        return f"<span class='math-inline'>{out}</span>"

    body = re.sub(r"<p>\s*QYMATHD(\d+)X\s*</p>", restore, body)
    body = re.sub(r"QYMATHD(\d+)X", restore, body)
    body = re.sub(r"QYMATHI(\d+)X", restore, body)
    return body, fallbacks


# ── page template ─────────────────────────────────────────────────────

FAVICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect x='0.5' y='0.5' width='31' height='31' rx='7' fill='%23ffffff' stroke='%23cbd5e1'/%3E"
    "%3Cpath d='M7 22 L13 14 L18 18 L25 8' fill='none' stroke='%23059669' stroke-width='2.6' "
    "stroke-linecap='round' stroke-linejoin='round'/%3E%3Ccircle cx='25' cy='8' r='2.4' fill='%230891b2'/%3E%3C/svg%3E"
)
# Asset version query: bump when style.css / model.css / app.js change so browsers
# never reuse a cached copy of an older theme.
ASSET_VERSION = "4"
BRAND_SVG = (
    "<svg class=\"brand-mark\" viewBox=\"0 0 32 32\" aria-hidden=\"true\">"
    "<path d=\"M6 24 L13 15 L18 19 L26 7\" fill=\"none\" stroke=\"currentColor\" "
    "stroke-width=\"3\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>"
    "<circle cx=\"26\" cy=\"7\" r=\"2.6\" fill=\"currentColor\"/></svg>"
)


def pct(v, d=2):
    return "—" if v is None else f"{v * 100:.{d}f}%"


def spct(v, d=2):
    return "—" if v is None else ("+" if v >= 0 else "") + f"{v * 100:.{d}f}%"


def num(v, d=2):
    return "—" if v is None else f"{v:.{d}f}"


def nav_entry(label, model, repo):
    if model is None:
        return f"<span class='side-navlink disabled'>{label}</span>"
    return (
        f"<a class='side-navlink' href='../{model['slug']}/index.html'>"
        f"<span class='side-navlabel'>{label}</span>"
        f"<span class='side-navtitle'>{html.escape(model['title'])}</span></a>"
    )


def render_page(m: dict, prev_m, next_m, body_html: str, repo: str) -> str:
    fam = FAMILY_LABELS.get(m["family"], m["family"])
    src = f"{repo}/tree/main/{m['dir']}"
    metrics = [
        ("ann yield", spct(m["yield"])), ("ann vol", pct(m["vol"])),
        ("Sharpe", num(m["sharpe"])), ("Sortino", num(m.get("sortino"))),
        ("CVaR95", pct(m["cvar95"])), ("MaxDD", pct(m.get("maxdd"))),
        ("uplift", ("+" if (m.get("uplift") or 0) >= 0 else "") + num(m.get("uplift"))),
        ("hit rate", pct(m.get("hitRate"), 1)),
        ("alpha", spct(m.get("alpha"))), ("beta", num(m.get("beta"))),
    ]
    metric_html = "".join(
        f"<div class='sm'><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>" for k, v in metrics
    )
    blurb = re.sub(r"\s+", " ", m.get("blurb") or "").strip()
    desc = (blurb[:180] + "…") if len(blurb) > 180 else blurb

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="only light">
  <meta name="theme-color" content="#ffffff">
  <title>{html.escape(m['title'])} · Model {m['index']} · Quant Yield Models</title>
  <meta name="description" content="{html.escape(desc or m['title'])}">
  <link rel="icon" href="{FAVICON}">
  <link rel="stylesheet" href="../../assets/style.css?v={ASSET_VERSION}">
  <link rel="stylesheet" href="../../assets/model.css?v={ASSET_VERSION}">
</head>
<body>
<a class="skip-link" href="#article">Skip to the model</a>

<header class="topbar">
  <div class="wrap topbar-inner">
    <a class="brand" href="../../">{BRAND_SVG}<span>quant-yield-models<em>·100</em></span></a>
    <nav class="topnav" aria-label="Sections">
      <a href="../../#overview">Overview</a>
      <a href="../../#charts">Benchmarks</a>
      <a href="../../#catalogue">Catalogue</a>
      <a href="../../#harness">Harness</a>
    </nav>
    <a class="btn btn-ghost btn-sm" href="{repo}" target="_blank" rel="noopener">GitHub ↗</a>
  </div>
</header>

<main class="model-main">
  <div class="wrap">
    <nav class="crumbs" aria-label="Breadcrumb">
      <a href="../../">Home</a><span class="crumb-sep">/</span>
      <a href="../../#catalogue">Catalogue</a><span class="crumb-sep">/</span>
      <span class="crumb-here">Model {m['index']:02d}</span>
    </nav>

    <div class="model-layout">
      <article class="article" id="article">
        <header class="article-head">
          <p class="eyebrow">Model {m['index']} of {PLANNED} · {html.escape(fam)}</p>
          <h1>{html.escape(m['title'])}</h1>
          <p class="article-slug">{html.escape(m['slug'])}</p>
        </header>
        <div class="article-body">
{body_html}
        </div>
      </article>

      <aside class="model-side">
        <div class="card side-card">
          <h2 class="side-title">Benchmark</h2>
          <p class="side-sub">annualised · equal-weight benchmark on the same scenarios</p>
          <dl class="side-metrics">{metric_html}</dl>
          <div class="side-actions">
            <a class="btn btn-primary btn-sm" href="{src}" target="_blank" rel="noopener">Source on GitHub ↗</a>
            <a class="btn btn-ghost btn-sm" href="../../#catalogue">← All models</a>
          </div>
        </div>
        <nav class="card side-nav" aria-label="Neighbouring models">
          {nav_entry("← previous", prev_m, repo)}
          {nav_entry("next →", next_m, repo)}
        </nav>
      </aside>
    </div>
  </div>
</main>

<footer class="footer">
  <div class="wrap footer-inner">
    <div>
      <p class="footer-brand">quant-yield-models<em>·100</em></p>
      <p class="footer-note">Simulated research benchmarks — not investment advice.</p>
    </div>
    <nav class="footer-nav" aria-label="Footer">
      <a href="{repo}" target="_blank" rel="noopener">GitHub</a>
      <a href="{repo}/blob/main/CATALOG.md" target="_blank" rel="noopener">CATALOG.md</a>
      <a href="../../#catalogue">Catalogue</a>
      <a href="#article">Back to top ↑</a>
    </nav>
    <p class="footer-license">MIT © 2026 Onoke Valentine</p>
  </div>
</footer>
</body>
</html>
"""


def main() -> None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from build_site_data import blurb_for  # reuse the README one-liner extractor

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    repo = repo_url()
    models = []
    for slug, entry in sorted(results.items(), key=lambda kv: kv[1]["index"]):
        mm = entry["metrics"]
        models.append({
            "slug": slug, "dir": entry["dir"], "family": entry["family"], "index": entry["index"],
            "title": mm["title"], "blurb": blurb_for(entry["dir"]),
            "yield": mm["ann_yield"], "vol": mm["ann_vol"], "sharpe": mm["sharpe"],
            "sortino": mm.get("sortino"), "cvar95": mm["cvar95"], "maxdd": mm.get("max_drawdown"),
            "uplift": mm["sharpe_uplift"], "hitRate": mm.get("hit_rate"),
            "alpha": mm.get("alpha"), "beta": mm.get("beta"),
        })

    total_fallbacks = 0
    written = 0
    for i, m in enumerate(models):
        readme_path = ROOT / m["dir"] / "README.md"
        if not readme_path.exists():
            print(f"skip {m['slug']}: no README.md")
            continue
        body, fallbacks = render_markdown(readme_path.read_text(encoding="utf-8"), m["dir"], repo)
        total_fallbacks += fallbacks
        page = render_page(m, models[i - 1] if i > 0 else None,
                           models[i + 1] if i + 1 < len(models) else None, body, repo)
        out = DOCS / "models" / m["slug"] / "index.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        written += 1

    print(f"wrote {written} model pages under docs/models/  "
          f"(maths fallbacks: {total_fallbacks}, repo: {repo})")


if __name__ == "__main__":
    main()
