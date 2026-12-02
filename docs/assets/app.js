/* Quant Yield Models · catalogue site logic (no dependencies) */
(function () {
  "use strict";

  var QY = window.QY;
  if (!QY) {
    document.body.innerHTML = "<p style='padding:40px;font-family:monospace'>data.js failed to load.</p>";
    return;
  }

  var models = QY.models.slice();
  var repo = QY.repo;
  var PLANNED = QY.planned || 100;

  var FAMILY_LABEL = {};
  (QY.families || []).forEach(function (f) { FAMILY_LABEL[f.id] = f.label; });

  /* ── helpers ────────────────────────────────────────────────────── */
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function pct(v, d) {
    if (v == null || isNaN(v)) return "—";
    return (v * 100).toFixed(d == null ? 2 : d) + "%";
  }
  function spct(v, d) {
    if (v == null || isNaN(v)) return "—";
    return (v >= 0 ? "+" : "") + pct(v, d);
  }
  function num(v, d) { return (v == null || isNaN(v)) ? "—" : Number(v).toFixed(d == null ? 2 : d); }
  function srcUrl(m) { return repo.url + "/tree/main/" + m.dir; }
  function pageUrl(m) { return "models/" + m.slug + "/index.html"; }
  function sharpeClass(s) { return s >= 1 ? "good" : s >= 0.5 ? "mid" : "low"; }
  function modeOf(key) {
    var counts = {}, best = null, bestN = 0;
    models.forEach(function (m) {
      var v = m[key];
      if (v == null) return;
      counts[v] = (counts[v] || 0) + 1;
      if (counts[v] > bestN) { bestN = counts[v]; best = v; }
    });
    return best;
  }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function hexToRgb(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
  /* Sharpe colour scale for white backgrounds: red 0.10 → amber 0.55 → emerald 1.20 */
  var S_STOPS = [[0.10, "#dc2626"], [0.55, "#d97706"], [1.20, "#059669"]];
  function sharpeColor(s) {
    var t = Math.max(0, Math.min(1.2, s));
    var i = 0;
    while (i < S_STOPS.length - 2 && t > S_STOPS[i + 1][0]) i++;
    var a = S_STOPS[i], b = S_STOPS[i + 1];
    var f = Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0])));
    var ca = hexToRgb(a[1]), cb = hexToRgb(b[1]);
    return "rgb(" + Math.round(lerp(ca[0], cb[0], f)) + "," + Math.round(lerp(ca[1], cb[1], f)) + "," + Math.round(lerp(ca[2], cb[2], f)) + ")";
  }
  function niceTicks(min, max, count) {
    var span = max - min || 1;
    var raw = span / count;
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / mag;
    var step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    var ticks = [], v = Math.ceil(min / step) * step;
    for (; v <= max + 1e-12; v += step) ticks.push(Math.abs(v) < step / 1e6 ? 0 : v);
    return ticks;
  }
  function setupCanvas(canvas) {
    var dpr = window.devicePixelRatio || 1;
    var rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: rect.width, h: rect.height };
  }
  var COLORS = { grid: "#e2e8f0", tick: "#64748b", axis: "#475569", text: "#0f172a", label: "rgba(15, 23, 42, 0.85)" };

  /* ── static links & copy ────────────────────────────────────────── */
  function initLinks() {
    [document.getElementById("repoLink"), document.getElementById("heroRepoLink"), document.getElementById("footRepo")]
      .forEach(function (a) { if (a) a.href = repo.url; });
    var cat = document.getElementById("footCatalog");
    if (cat) cat.href = repo.url + "/blob/main/CATALOG.md";

    var run = [
      "git clone " + repo.url + ".git",
      "cd " + repo.name + "/credit/credit-01-merton-distance-to-default",
      "python -m venv .venv && source .venv/bin/activate",
      "pip install -r requirements.txt",
      "python run_simulation.py   # prints the risk-adjusted yield benchmark",
      "pytest -q                  # runs the test-suite"
    ].join("\n");
    var verify = [
      "python generator/build.py --all     # rebuild all repositories from specs",
      "python scripts/verify_all.py        # re-run every test-suite + simulation",
      "python scripts/build_site_data.py   # refresh docs/data.js for this site",
      "python scripts/build_model_pages.py # re-render the per-model pages (needs markdown + latex2mathml)"
    ].join("\n");
    document.getElementById("qsRun").textContent = run;
    document.getElementById("qsVerify").textContent = verify;

    var chip = document.getElementById("chipScenarios");
    var nPaths = QY.scenarios && QY.scenarios.nPaths || modeOf("nPaths");
    if (chip && nPaths) chip.textContent = nPaths.toLocaleString("en-US") + "-scenario Monte-Carlo benchmarks";
    else if (chip) chip.textContent = "Monte-Carlo benchmarks";

    Array.prototype.forEach.call(document.querySelectorAll("[data-copy]"), function (btn) {
      btn.addEventListener("click", function () {
        var code = btn.parentElement.querySelector("code");
        if (!code || !navigator.clipboard) return;
        navigator.clipboard.writeText(code.textContent).then(function () {
          btn.textContent = "Copied ✓";
          btn.classList.add("done");
          setTimeout(function () { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1400);
        });
      });
    });
  }

  /* ── hero stats ─────────────────────────────────────────────────── */
  function initStats() {
    var s = QY.summary;
    var credit = (QY.families || []).filter(function (f) { return f.id === "credit"; })[0];
    var creditNote = credit && credit.count ? credit.count + " credit models published · portfolio family in progress" : "standalone repositories";
    var cards = [
      { label: "Models published", value: s.published, small: " / " + PLANNED, sub: creditNote, wide: true },
      { label: "Mean ann. yield", value: spct(s.meanYield), sub: "annualised, all models" },
      { label: "Mean Sharpe", value: num(s.meanSharpe), sub: "benchmark " + num(s.meanBenchSharpe) },
      { label: "Beat benchmark", value: s.beating + "/" + s.published, sub: "risk-adjusted uplift > 0" },
      { label: "Tests passing", value: s.testsPassing + "/" + s.published, sub: "pytest, verified" },
      { label: "Mean CVaR95", value: pct(s.meanCvar95), sub: "worst-5% expected yield" }
    ];
    document.getElementById("statGrid").innerHTML = cards.map(function (c) {
      return '<div class="stat' + (c.wide ? " wide" : "") + '">' +
        '<p class="stat-label">' + esc(c.label) + "</p>" +
        '<p class="stat-value">' + esc(c.value) + (c.small ? "<small>" + esc(c.small) + "</small>" : "") + "</p>" +
        '<p class="stat-sub">' + esc(c.sub) + "</p></div>";
    }).join("");
  }

  /* ── scatter: yield vs volatility ───────────────────────────────── */
  var scatterPts = [];
  function drawScatter() {
    var canvas = document.getElementById("scatter");
    if (!canvas) return;
    var c = setupCanvas(canvas), ctx = c.ctx, w = c.w, h = c.h;
    var M = { t: 22, r: 22, b: 48, l: 60 };
    var iw = w - M.l - M.r, ih = h - M.t - M.b;
    if (iw <= 10 || ih <= 10) return;

    var xMax = Math.max.apply(null, models.map(function (m) { return m.vol; })) * 1.1;
    var yMin = Math.min(0, Math.min.apply(null, models.map(function (m) { return m.yield; }))) * 1.3;
    var yMax = Math.max.apply(null, models.map(function (m) { return m.yield; })) * 1.14;
    var X = function (v) { return M.l + (v / xMax) * iw; };
    var Y = function (v) { return M.t + ih - ((v - yMin) / (yMax - yMin)) * ih; };

    ctx.clearRect(0, 0, w, h);

    /* grid + ticks */
    ctx.font = "11px ui-monospace, Menlo, monospace";
    var xt = niceTicks(0, xMax, 6), yt = niceTicks(yMin, yMax, 6);
    xt.forEach(function (v) {
      var x = X(v);
      ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, M.t); ctx.lineTo(x, M.t + ih); ctx.stroke();
      ctx.fillStyle = COLORS.tick; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(pct(v, v < 0.1 ? 1 : 0), x, M.t + ih + 8);
    });
    yt.forEach(function (v) {
      var y = Y(v);
      ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(M.l, y); ctx.lineTo(M.l + iw, y); ctx.stroke();
      ctx.fillStyle = COLORS.tick; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(pct(v, 0), M.l - 10, y);
    });
    ctx.fillStyle = COLORS.axis; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText("annualised volatility →", M.l + iw / 2, h - 18);
    ctx.save();
    ctx.translate(14, M.t + ih / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText("annualised yield →", 0, 0);
    ctx.restore();

    /* benchmark reference line: yield = meanBenchSharpe × vol */
    var slope = QY.summary.meanBenchSharpe || 0;
    ctx.save();
    ctx.setLineDash([6, 5]); ctx.strokeStyle = "rgba(180, 83, 9, 0.7)"; ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(X(0), Y(0));
    ctx.lineTo(X(xMax), Y(Math.min(yMax, slope * xMax)));
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "rgba(180, 83, 9, 0.95)"; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText("mean benchmark Sharpe " + num(slope), M.l + iw - 4, Y(slope * xMax) - 6);

    /* points */
    scatterPts = [];
    models.forEach(function (m) {
      var px = X(m.vol), py = Y(m.yield);
      scatterPts.push({ m: m, x: px, y: py });
      ctx.beginPath();
      ctx.arc(px, py, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = sharpeColor(m.sharpe);
      ctx.globalAlpha = 0.92;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "rgba(8,12,19,0.9)"; ctx.lineWidth = 1.2;
      ctx.stroke();
    });

    /* label the three best risk-adjusted models */
    models.slice().sort(function (a, b) { return b.sharpe - a.sharpe; }).slice(0, 3)
      .forEach(function (m) {
        var p = scatterPts.filter(function (q) { return q.m === m; })[0];
        if (!p) return;
        var label = m.title.length > 30 ? m.title.slice(0, 29).trim() + "…" : m.title;
        ctx.font = "600 11px Inter, system-ui, sans-serif";
        var tw = ctx.measureText(label).width;
        var lx = p.x + 10;
        if (lx + tw > M.l + iw) lx = p.x - tw - 10;
        ctx.fillStyle = "rgba(15, 23, 42, 0.8)";
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(label, lx, p.y - 10);
      });
  }

  /* ── bars: top 10 by Sharpe ─────────────────────────────────────── */
  var barRows = [];
  function drawBars() {
    var canvas = document.getElementById("bars");
    if (!canvas) return;
    var c = setupCanvas(canvas), ctx = c.ctx, w = c.w, h = c.h;
    var M = { t: 16, r: 132, b: 44, l: 14 };
    var iw = w - M.l - M.r, ih = h - M.t - M.b;
    if (iw <= 10 || ih <= 10) return;

    var top = models.slice().sort(function (a, b) { return b.sharpe - a.sharpe; }).slice(0, 10);
    var labelW = Math.min(215, Math.max(120, w * 0.38));
    var barW = iw - labelW;
    var sMax = Math.max.apply(null, top.map(function (m) { return m.sharpe; })) * 1.06;
    var rowH = ih / top.length;
    var barH = Math.min(24, rowH * 0.6);

    ctx.clearRect(0, 0, w, h);
    barRows = [];

    /* grid */
    ctx.font = "11px ui-monospace, Menlo, monospace";
    niceTicks(0, sMax, 5).forEach(function (v) {
      var x = M.l + labelW + (v / sMax) * barW;
      ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, M.t); ctx.lineTo(x, M.t + ih); ctx.stroke();
      ctx.fillStyle = COLORS.tick; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(num(v, v < 1 ? 1 : 0), x, M.t + ih + 8);
    });
    ctx.fillStyle = COLORS.axis; ctx.textAlign = "center";
    ctx.fillText("Sharpe ratio →", M.l + labelW + barW / 2, h - 16);

    top.forEach(function (m, i) {
      var cy = M.t + rowH * i + rowH / 2;
      var bw = Math.max(2, (m.sharpe / sMax) * barW);
      var x0 = M.l + labelW;

      /* truncated label */
      var label = m.title;
      ctx.font = "500 11.5px Inter, system-ui, sans-serif";
      ctx.fillStyle = COLORS.axis; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      while (label.length > 4 && ctx.measureText(label).width > labelW - 14) {
        label = label.slice(0, label.length - 2).trim() + "…";
      }
      ctx.fillText(label, x0 - 10, cy);

      /* bar */
      ctx.fillStyle = sharpeColor(m.sharpe);
      ctx.globalAlpha = 0.9;
      roundRect(ctx, x0, cy - barH / 2, bw, barH, 4);
      ctx.fill();
      ctx.globalAlpha = 1;

      /* value */
      var sText = num(m.sharpe);
      ctx.font = "700 11px ui-monospace, Menlo, monospace";
      ctx.fillStyle = COLORS.text; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(sText, x0 + bw + 8, cy);
      var sw = ctx.measureText(sText).width;
      ctx.fillStyle = COLORS.tick; ctx.font = "10px ui-monospace, Menlo, monospace";
      ctx.fillText(spct(m.yield, 1), x0 + bw + 8 + sw + 8, cy);

      barRows.push({ m: m, y0: cy - rowH / 2, y1: cy + rowH / 2 });
    });
  }
  function roundRect(ctx, x, y, w2, h2, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w2, y, x + w2, y + h2, r);
    ctx.arcTo(x + w2, y + h2, x, y + h2, r);
    ctx.arcTo(x, y + h2, x, y, r);
    ctx.arcTo(x, y, x + w2, y, r);
    ctx.closePath();
  }

  /* ── chart tooltips & click-through ─────────────────────────────── */
  function showTip(tip, frame, canvas, px, py, html) {
    tip.innerHTML = html;
    tip.hidden = false;
    var fr = frame.getBoundingClientRect(), cr = canvas.getBoundingClientRect();
    var left = cr.left - fr.left + px + 14;
    var top = cr.top - fr.top + py - 12;
    if (left + tip.offsetWidth > fr.width - 8) left = Math.max(8, left - tip.offsetWidth - 28);
    tip.style.left = left + "px";
    tip.style.top = Math.max(4, top) + "px";
  }
  function modelTipHtml(m) {
    return "<strong>" + esc(m.title) + "</strong>" +
      "<span>yield <b class='tt-val'>" + spct(m.yield) + "</b> · vol <b class='tt-val'>" + pct(m.vol) + "</b><br>" +
      "Sharpe <b class='tt-val'>" + num(m.sharpe) + "</b> · uplift <b class='tt-val'>" + (m.uplift >= 0 ? "+" : "") + num(m.uplift) + "</b></span>";
  }
  function initChartEvents() {
    var sc = document.getElementById("scatter");
    var scTip = document.getElementById("scatterTip");
    if (sc && scTip) {
      var scFrame = sc.closest(".chart-frame");
      sc.addEventListener("mousemove", function (e) {
        var r = sc.getBoundingClientRect();
        var mx = e.clientX - r.left, my = e.clientY - r.top;
        var hit = null, best = 14;
        scatterPts.forEach(function (p) {
          var d = Math.hypot(p.x - mx, p.y - my);
          if (d < best) { best = d; hit = p; }
        });
        if (hit) {
          sc.style.cursor = "pointer";
          showTip(scTip, scFrame, sc, hit.x, hit.y, modelTipHtml(hit.m));
        } else {
          sc.style.cursor = "crosshair";
          scTip.hidden = true;
        }
      });
      sc.addEventListener("mouseleave", function () { scTip.hidden = true; });
      sc.addEventListener("click", function (e) {
        var r = sc.getBoundingClientRect();
        var mx = e.clientX - r.left, my = e.clientY - r.top;
        var hit = null, best = 14;
        scatterPts.forEach(function (p) {
          var d = Math.hypot(p.x - mx, p.y - my);
          if (d < best) { best = d; hit = p; }
        });
        if (hit) openModal(hit.m);
      });
    }

    var bc = document.getElementById("bars");
    var bcTip = document.getElementById("barsTip");
    if (bc && bcTip) {
      var bcFrame = bc.closest(".chart-frame");
      var hoverRow = function (e) {
        var r = bc.getBoundingClientRect();
        var my = e.clientY - r.top;
        for (var i = 0; i < barRows.length; i++) {
          if (my >= barRows[i].y0 && my <= barRows[i].y1) return barRows[i];
        }
        return null;
      };
      bc.addEventListener("mousemove", function (e) {
        var row = hoverRow(e);
        if (row) {
          var r = bc.getBoundingClientRect();
          bc.style.cursor = "pointer";
          showTip(bcTip, bcFrame, bc, e.clientX - r.left, row.y0 + 4, modelTipHtml(row.m));
        } else {
          bc.style.cursor = "default";
          bcTip.hidden = true;
        }
      });
      bc.addEventListener("mouseleave", function () { bcTip.hidden = true; });
      bc.addEventListener("click", function (e) {
        var row = hoverRow(e);
        if (row) openModal(row.m);
      });
    }

    var raf = null;
    window.addEventListener("resize", function () {
      if (raf) cancelAnimationFrame(raf);
      raf = requestAnimationFrame(function () { drawScatter(); drawBars(); });
    });
  }

  /* ── catalogue table ────────────────────────────────────────────── */
  var state = { family: "all", query: "", sortKey: "index", sortDir: 1 };

  function initFamilyChips() {
    var wrap = document.getElementById("familyChips");
    var SHORT = { credit: "Credit", portfolio: "Portfolio" };
    var chips = [{ id: "all", label: "All", count: models.length }].concat(
      (QY.families || []).map(function (f) {
        return { id: f.id, label: SHORT[f.id] || f.label, count: f.count, planned: f.planned };
      })
    );
    wrap.innerHTML = chips.map(function (ch) {
      var sel = state.family === ch.id ? "true" : "false";
      var dis = ch.count === 0 ? " disabled title='in progress'" : "";
      var suffix = ch.count === 0 && ch.planned ? " · " + ch.planned + " planned" : "";
      return '<button type="button" class="chip-btn" role="tab" aria-selected="' + sel + '" data-family="' + esc(ch.id) + '"' + dis + ">" +
        esc(ch.label) + " (" + ch.count + ")" + esc(suffix) + "</button>";
    }).join("");
    wrap.addEventListener("click", function (e) {
      var btn = e.target.closest("[data-family]");
      if (!btn || btn.disabled) return;
      state.family = btn.getAttribute("data-family");
      Array.prototype.forEach.call(wrap.querySelectorAll("[data-family]"), function (b) {
        b.setAttribute("aria-selected", String(b === btn));
      });
      renderTable();
    });
  }

  function currentRows() {
    var q = state.query.trim().toLowerCase();
    var rows = models.filter(function (m) {
      if (state.family !== "all" && m.family !== state.family) return false;
      if (!q) return true;
      return (m.title + " " + m.slug + " " + m.family).toLowerCase().indexOf(q) !== -1;
    });
    var k = state.sortKey, dir = state.sortDir;
    rows.sort(function (a, b) {
      var va, vb;
      if (k === "title") { va = a.title; vb = b.title; return va.localeCompare(vb) * dir; }
      va = a[k]; vb = b[k];
      if (va == null) return 1;
      if (vb == null) return -1;
      return (va - vb) * dir;
    });
    return rows;
  }

  function renderTable() {
    var rows = currentRows();
    var tbody = document.getElementById("modelRows");
    tbody.innerHTML = rows.map(function (m) {
      var tag = m.family === "credit" ? "credit" : m.family;
      return "<tr tabindex='0' data-slug='" + esc(m.slug) + "'>" +
        "<td class='col-idx'><span class='idx'>" + String(m.index).padStart(2, "0") + "</span></td>" +
        "<td class='col-model'><div class='cell-model'><span class='cell-title'>" +
          "<a class='cell-link' href='" + esc(pageUrl(m)) + "'>" + esc(m.title) + "</a>" +
          "<span class='cell-tag'>" + esc(tag) + "</span></span>" +
          "<span class='cell-slug'>" + esc(m.slug) + "</span></div></td>" +
        "<td class='num'>" + spct(m.yield) + "</td>" +
        "<td class='num'>" + pct(m.vol) + "</td>" +
        "<td class='num'><span class='pill " + sharpeClass(m.sharpe) + "'>" + num(m.sharpe) + "</span></td>" +
        "<td class='num'>" + pct(m.cvar95) + "</td>" +
        "<td class='num " + (m.uplift >= 0 ? "pos" : "neg") + "'>" + (m.uplift >= 0 ? "+" : "") + num(m.uplift) + "</td>" +
        "<td class='col-src'><a class='src-link' href='" + esc(srcUrl(m)) + "' target='_blank' rel='noopener'>source ↗</a></td>" +
        "</tr>";
    }).join("");

    document.getElementById("rowCount").textContent = rows.length + " of " + models.length + " models";
    var nPaths = (QY.scenarios && QY.scenarios.nPaths) || modeOf("nPaths");
    var nPer = (QY.scenarios && QY.scenarios.nPeriods) || modeOf("nPeriods");
    document.getElementById("tableFoot").textContent =
      "Benchmarks captured from run_simulation.py" +
      (nPaths ? " — " + Number(nPaths).toLocaleString("en-US") + " scenarios" + (nPer ? " × " + nPer + " periods" : "") : "") +
      " per model · uplift = Sharpe(model) − Sharpe(equal-weight benchmark) on the same scenarios · click a row for the captured output.";

    /* keep sort arrows in sync */
    Array.prototype.forEach.call(document.querySelectorAll("#modelTable thead th"), function (th) {
      var btn = th.querySelector("button");
      if (!btn) return;
      var old = btn.querySelector(".arrow");
      if (old) old.remove();
      th.removeAttribute("aria-sort");
      if (btn.getAttribute("data-sort") === state.sortKey) {
        th.setAttribute("aria-sort", state.sortDir === 1 ? "ascending" : "descending");
        var s = document.createElement("span");
        s.className = "arrow";
        s.textContent = state.sortDir === 1 ? "▲" : "▼";
        btn.appendChild(s);
      }
    });
  }

  function initTable() {
    document.getElementById("modelTable").addEventListener("click", function (e) {
      var sortBtn = e.target.closest("th button[data-sort]");
      if (sortBtn) {
        var k = sortBtn.getAttribute("data-sort");
        if (state.sortKey === k) state.sortDir *= -1;
        else { state.sortKey = k; state.sortDir = k === "title" || k === "index" ? 1 : -1; }
        renderTable();
        return;
      }
      if (e.target.closest("a")) return; /* let source links through */
      var tr = e.target.closest("tr[data-slug]");
      if (tr) openModal(tr.getAttribute("data-slug"));
    });
    document.getElementById("modelTable").addEventListener("keydown", function (e) {
      if (e.key !== "Enter" && e.key !== " ") return;
      var tr = e.target.closest("tr[data-slug]");
      if (tr) { e.preventDefault(); openModal(tr.getAttribute("data-slug")); }
    });
    var search = document.getElementById("searchInput");
    search.addEventListener("input", function () {
      state.query = search.value;
      renderTable();
    });
  }

  /* ── model modal ────────────────────────────────────────────────── */
  function findModel(slugOrModel) {
    if (typeof slugOrModel === "object") return slugOrModel;
    for (var i = 0; i < models.length; i++) if (models[i].slug === slugOrModel) return models[i];
    return null;
  }
  function openModal(slugOrModel) {
    var m = findModel(slugOrModel);
    var dlg = document.getElementById("modelModal");
    if (!m || !dlg) return;
    document.getElementById("modalMeta").textContent =
      "Model " + m.index + " of " + PLANNED + " · " + (FAMILY_LABEL[m.family] || m.family);
    document.getElementById("modalTitle").textContent = m.title;
    document.getElementById("modalBlurb").textContent = m.blurb || "";
    var metrics = [
      ["ann yield", spct(m.yield)], ["ann vol", pct(m.vol)], ["Sharpe", num(m.sharpe)],
      ["Sortino", num(m.sortino)], ["CVaR95", pct(m.cvar95)], ["MaxDD", pct(m.maxdd)],
      ["uplift", (m.uplift >= 0 ? "+" : "") + num(m.uplift)], ["hit rate", pct(m.hitRate, 1)],
      ["alpha", spct(m.alpha)], ["beta", num(m.beta)]
    ];
    document.getElementById("modalMetrics").innerHTML = metrics.map(function (kv) {
      return "<div class='mm'><p class='mm-label'>" + esc(kv[0]) + "</p><p class='mm-value'>" + esc(kv[1]) + "</p></div>";
    }).join("");
    var output = (m.output || "").split("\n").filter(function (l) { return l.indexOf("BENCHMARK_JSON") === -1; }).join("\n");
    document.getElementById("modalOutput").textContent = output.trim();
    document.getElementById("modalSource").href = srcUrl(m);
    document.getElementById("modalPage").href = pageUrl(m);
    document.getElementById("modalNote").textContent =
      (m.nPaths ? Number(m.nPaths).toLocaleString("en-US") + " scenarios" : "") +
      (m.nPeriods ? " · " + m.nPeriods + " periods" : "") + " · benchmark: equal-weight naive book";
    if (typeof dlg.showModal === "function") {
      try { dlg.showModal(); } catch (err) { dlg.setAttribute("open", ""); }
    } else {
      dlg.setAttribute("open", "");
    }
  }
  function closeModal(dlg) {
    if (typeof dlg.close === "function") {
      try { dlg.close(); return; } catch (err) { /* fall through */ }
    }
    dlg.removeAttribute("open");
  }
  function initModal() {
    var dlg = document.getElementById("modelModal");
    document.getElementById("modalClose").addEventListener("click", function () { closeModal(dlg); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) closeModal(dlg); });
  }

  /* ── boot ───────────────────────────────────────────────────────── */
  initLinks();
  initStats();
  initFamilyChips();
  initTable();
  renderTable();
  initModal();
  initChartEvents();
  drawScatter();
  drawBars();
})();
