(() => {
  "use strict";

  const MONTHS = {
    Jan: 0, Feb: 1, Mar: 2, Apr: 3, May: 4, Jun: 5,
    Jul: 6, Aug: 7, Sep: 8, Oct: 9, Nov: 10, Dec: 11,
  };
  const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  const C = {
    navy: "#0b1e3d",
    blue: "#1648a8",
    teal: "#0d9488",
    crimson: "#dc2626",
    amber: "#d97706",
    slate: "#475569",
    muted: "#64748b",
    border: "#cbd5e1",
    grid: "#e2e8f0",
    sky: "#38bdf8",
  };

  // ---------- Data Parsing & Causal Feature Engineering ----------
  function parseMonthYear(str) {
    const [mStr, yStr] = str.trim().split("-");
    const year = 2000 + parseInt(yStr, 10);
    const month = MONTHS[mStr];
    return { year, month, ts: new Date(year, month, 1).getTime() };
  }

  const rawRows = window.YESBANK_DATA.map((d) => {
    const p = parseMonthYear(d.date);
    return { ...d, year: p.year, month: p.month, ts: p.ts };
  }).sort((a, b) => a.ts - b.ts);

  const sep2018Ts = new Date(2018, 8, 1).getTime();
  const jan2014Ts = new Date(2014, 0, 1).getTime();

  const data = rawRows.map((r, i) => {
    const range = r.high - r.low;
    const prevClose = i > 0 ? rawRows[i - 1].close : null;
    const nextOpen = i < rawRows.length - 1 ? rawRows[i + 1].open : null;
    const retPct = prevClose !== null ? ((r.close - prevClose) / prevClose) * 100 : null;
    // Strictly causal shifted rolling means (Close(t) excluded)
    let ma3 = null;
    if (i >= 3) {
      ma3 = (rawRows[i - 1].close + rawRows[i - 2].close + rawRows[i - 3].close) / 3;
    }
    let ma12 = null;
    if (i >= 12) {
      let s = 0;
      for (let k = 1; k <= 12; k++) s += rawRows[i - k].close;
      ma12 = s / 12;
    }
    const regime = r.ts < jan2014Ts ? "Growth" : r.ts < sep2018Ts ? "Rally" : "Crisis";
    return {
      ...r,
      idx: i,
      range,
      prevClose,
      nextOpen,
      retPct,
      ma3,
      ma12,
      logClose: Math.log1p(r.close),
      regime,
    };
  });

  // ---------- Statistical Helpers ----------
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const stdSample = (xs) => {
    const m = mean(xs);
    return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1));
  };
  const quantile = (xs, q) => {
    const s = [...xs].sort((a, b) => a - b);
    const pos = q * (s.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  const skewness = (xs) => {
    const n = xs.length;
    const m = mean(xs);
    const s = stdSample(xs);
    return (n / ((n - 1) * (n - 2))) * xs.reduce((a, x) => a + ((x - m) / s) ** 3, 0);
  };
  const pearson = (xs, ys) => {
    const mx = mean(xs);
    const my = mean(ys);
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < xs.length; i++) {
      const a = xs[i] - mx;
      const b = ys[i] - my;
      num += a * b;
      dx += a * a;
      dy += b * b;
    }
    return num / Math.sqrt(dx * dy);
  };
  const fmtINR = (v) => `₹${v.toFixed(2)}`;

  // ---------- Tooltip Helpers ----------
  const tooltip = document.getElementById("tooltip");
  function showTip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.style.opacity = "1";
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tooltip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }
  function hideTip() {
    tooltip.style.opacity = "0";
  }

  // ---------- SVG Helper ----------
  function svgEl(tag, attrs = {}, parent = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  // ---------- Hero Sparkline ----------
  function renderHeroSpark() {
    const wrap = document.getElementById("hero-spark");
    const W = 440, H = 225, pad = { l: 42, r: 14, t: 18, b: 28 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const ymax = 400;
    const xOf = (i) => pad.l + (i / (data.length - 1)) * pw;
    const yOf = (v) => pad.t + ph - (v / ymax) * ph;

    const defs = svgEl("defs", {}, svg);
    const grad = svgEl("linearGradient", { id: "heroGrad", x1: "0", y1: "0", x2: "0", y2: "1" }, defs);
    svgEl("stop", { offset: "0%", "stop-color": "#38bdf8", "stop-opacity": "0.35" }, grad);
    svgEl("stop", { offset: "100%", "stop-color": "#38bdf8", "stop-opacity": "0.02" }, grad);

    [0, 100, 200, 300, 400].forEach((v) => {
      const y = yOf(v);
      svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: y, y2: y, stroke: "rgba(255,255,255,0.12)", "stroke-width": 1 }, svg);
      const t = svgEl("text", { x: pad.l - 7, y: y + 4, fill: "#94a3b8", "font-size": 10, "text-anchor": "end" }, svg);
      t.textContent = `₹${v}`;
    });

    const crisisIdx = data.findIndex((d) => d.date === "Sep-18");
    const cx = xOf(crisisIdx);
    svgEl("line", { x1: cx, x2: cx, y1: pad.t, y2: pad.t + ph, stroke: "#f87171", "stroke-width": 1.4, "stroke-dasharray": "4 3" }, svg);

    const pts = data.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.close).toFixed(1)}`);
    svgEl("path", {
      d: `M ${xOf(0).toFixed(1)},${(pad.t + ph).toFixed(1)} L ${pts.join(" L ")} L ${xOf(data.length - 1).toFixed(1)},${(pad.t + ph).toFixed(1)} Z`,
      fill: "url(#heroGrad)",
    }, svg);
    svgEl("polyline", { points: pts.join(" "), fill: "none", stroke: "#38bdf8", "stroke-width": 2.2, "stroke-linejoin": "round" }, svg);

    [2005, 2010, 2015, 2020].forEach((yr) => {
      const idx = data.findIndex((d) => d.year === yr);
      const t = svgEl("text", { x: xOf(idx), y: H - 8, fill: "#94a3b8", "font-size": 10, "text-anchor": "middle" }, svg);
      t.textContent = yr;
    });

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- KPI Strip ----------
  function renderKPIs() {
    const closes = data.map((d) => d.close);
    const peakH = data.reduce((a, b) => (b.high > a.high ? b : a));
    const minL = data.reduce((a, b) => (b.low < a.low ? b : a));
    const rNext = pearson(data.slice(0, -1).map((d) => d.close), data.slice(1).map((d) => d.open));
    const skRaw = skewness(closes);
    const skLog = skewness(data.map((d) => d.logClose));

    const items = [
      { cls: "", val: `${data.length}`, lbl: "Monthly Records", sub: "Jul-05 to Nov-20" },
      { cls: "amber", val: `₹${peakH.high.toFixed(0)}`, lbl: "Peak Monthly High", sub: peakH.date },
      { cls: "crimson", val: `₹${minL.low.toFixed(2)}`, lbl: "Lowest Monthly Low", sub: minL.date },
      { cls: "teal", val: rNext.toFixed(5), lbl: "Rollover Corr", sub: "Close(n) vs Open(n+1)" },
      { cls: "indigo", val: `${skLog.toFixed(3)}`, lbl: "log1p Skewness", sub: `Raw skew: ${skRaw.toFixed(3)}` },
    ];
    document.getElementById("kpi-grid").innerHTML = items
      .map(
        (it) => `<div class="kpi-card ${it.cls}">
          <div class="kpi-val">${it.val}</div>
          <div class="kpi-lbl">${it.lbl}</div>
          <div class="kpi-sub">${it.sub}</div>
        </div>`
      )
      .join("");
  }

  // ---------- Main Interactive Explorer ----------
  const explorerState = { regime: "All", mode: "line", ma3: true, ma12: true };

  function renderMainChart() {
    const wrap = document.getElementById("main-chart");
    const subset = explorerState.regime === "All" ? data : data.filter((d) => d.regime === explorerState.regime);
    const W = 1080, H = 370, pad = { l: 58, r: 22, t: 22, b: 36 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    const maxPrice = Math.max(...subset.map((d) => d.high), ...subset.map((d) => d.ma12 || 0)) * 1.06;
    const minPrice = Math.max(0, Math.min(...subset.map((d) => d.low)) * 0.85);
    const ySpan = Math.max(maxPrice - minPrice, 10);
    const xOf = (i) => pad.l + (subset.length === 1 ? pw / 2 : (i / (subset.length - 1)) * pw);
    const yOf = (v) => pad.t + ph - ((v - minPrice) / ySpan) * ph;

    // Regime shading when viewing All
    if (explorerState.regime === "All") {
      const i14 = subset.findIndex((d) => d.ts >= jan2014Ts);
      const i18 = subset.findIndex((d) => d.ts >= sep2018Ts);
      svgEl("rect", { x: pad.l, y: pad.t, width: xOf(i14) - pad.l, height: ph, fill: "#f0fdfa" }, svg);
      svgEl("rect", { x: xOf(i14), y: pad.t, width: xOf(i18) - xOf(i14), height: ph, fill: "#eff6ff" }, svg);
      svgEl("rect", { x: xOf(i18), y: pad.t, width: pad.l + pw - xOf(i18), height: ph, fill: "#fef2f2" }, svg);
      const crisisX = xOf(i18);
      svgEl("line", { x1: crisisX, x2: crisisX, y1: pad.t, y2: pad.t + ph, stroke: C.crimson, "stroke-width": 1.6, "stroke-dasharray": "5 4" }, svg);
      const cl = svgEl("text", { x: crisisX + 6, y: pad.t + 14, fill: C.crimson, "font-size": 11, "font-weight": 700 }, svg);
      cl.textContent = "Sep 2018 Crisis";
    }

    // Horizontal grid
    const steps = 5;
    for (let s = 0; s <= steps; s++) {
      const v = minPrice + (ySpan * s) / steps;
      const y = yOf(v);
      svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: y, y2: y, stroke: s === 0 ? C.border : C.grid, "stroke-width": 1 }, svg);
      const t = svgEl("text", { x: pad.l - 8, y: y + 4, fill: C.muted, "font-size": 11, "text-anchor": "end" }, svg);
      t.textContent = `₹${v.toFixed(0)}`;
    }

    if (explorerState.mode === "line") {
      const pts = subset.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.close).toFixed(1)}`);
      svgEl("polyline", { points: pts.join(" "), fill: "none", stroke: C.blue, "stroke-width": 2.4, "stroke-linejoin": "round" }, svg);
    } else {
      const cw = Math.max(Math.min((pw / subset.length) * 0.65, 11), 2.5);
      subset.forEach((d, i) => {
        const cx = xOf(i);
        const bull = d.close >= d.open;
        const col = bull ? C.teal : C.crimson;
        svgEl("line", { x1: cx, x2: cx, y1: yOf(d.high), y2: yOf(d.low), stroke: col, "stroke-width": 1.3 }, svg);
        const yTop = yOf(Math.max(d.open, d.close));
        const yBot = yOf(Math.min(d.open, d.close));
        svgEl("rect", { x: cx - cw / 2, y: yTop, width: cw, height: Math.max(yBot - yTop, 1.5), fill: col, rx: 1 }, svg);
      });
    }

    if (explorerState.ma3) {
      const pts = subset.map((d, i) => (d.ma3 !== null ? [xOf(i), yOf(d.ma3)] : null)).filter(Boolean);
      if (pts.length > 1) {
        svgEl("polyline", {
          points: pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "),
          fill: "none", stroke: C.teal, "stroke-width": 1.7, "stroke-dasharray": "5 3",
        }, svg);
      }
    }
    if (explorerState.ma12) {
      const pts = subset.map((d, i) => (d.ma12 !== null ? [xOf(i), yOf(d.ma12)] : null)).filter(Boolean);
      if (pts.length > 1) {
        svgEl("polyline", {
          points: pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "),
          fill: "none", stroke: C.amber, "stroke-width": 1.9,
        }, svg);
      }
    }

    // X ticks
    const tickCount = Math.min(8, subset.length);
    for (let k = 0; k < tickCount; k++) {
      const idx = Math.round((k / Math.max(tickCount - 1, 1)) * (subset.length - 1));
      const t = svgEl("text", { x: xOf(idx), y: H - 10, fill: C.muted, "font-size": 11, "text-anchor": "middle" }, svg);
      t.textContent = subset[idx].date;
    }

    // Crosshair hover overlay
    const crossLine = svgEl("line", { x1: 0, x2: 0, y1: pad.t, y2: pad.t + ph, stroke: C.navy, "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const crossDot = svgEl("circle", { cx: 0, cy: 0, r: 4.5, fill: C.blue, stroke: "#fff", "stroke-width": 1.8, opacity: 0 }, svg);
    const hit = svgEl("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" }, svg);

    hit.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const mx = ((evt.clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (mx - pad.l) / pw));
      const i = Math.round(frac * (subset.length - 1));
      const d = subset[i];
      const cx = xOf(i), cy = yOf(d.close);
      crossLine.setAttribute("x1", cx);
      crossLine.setAttribute("x2", cx);
      crossLine.setAttribute("opacity", "0.55");
      crossDot.setAttribute("cx", cx);
      crossDot.setAttribute("cy", cy);
      crossDot.setAttribute("opacity", "1");
      const retTxt = d.retPct !== null ? `${d.retPct >= 0 ? "+" : ""}${d.retPct.toFixed(2)}%` : "—";
      showTip(evt,
        `<strong>${d.date}</strong> (${d.regime})<br>` +
        `Open: ${fmtINR(d.open)} &nbsp; High: ${fmtINR(d.high)}<br>` +
        `Low: ${fmtINR(d.low)} &nbsp; <b>Close: ${fmtINR(d.close)}</b><br>` +
        `Spread: ${fmtINR(d.range)} &nbsp; Return: ${retTxt}`
      );
    });
    hit.addEventListener("mouseleave", () => {
      crossLine.setAttribute("opacity", "0");
      crossDot.setAttribute("opacity", "0");
      hideTip();
    });

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- Yearly Average Close vs Peak High ----------
  function renderYearlyChart() {
    const wrap = document.getElementById("yearly-chart");
    const years = [...new Set(data.map((d) => d.year))];
    const stats = years.map((yr) => {
      const rows = data.filter((d) => d.year === yr);
      return {
        yr,
        avgClose: mean(rows.map((d) => d.close)),
        maxHigh: Math.max(...rows.map((d) => d.high)),
      };
    });
    const W = 540, H = 260, pad = { l: 48, r: 12, t: 22, b: 34 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const ymax = 420;
    const yOf = (v) => pad.t + ph - (v / ymax) * ph;

    [0, 100, 200, 300, 400].forEach((v) => {
      const y = yOf(v);
      svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: y, y2: y, stroke: v === 0 ? C.border : C.grid }, svg);
      const t = svgEl("text", { x: pad.l - 6, y: y + 4, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svg);
      t.textContent = `₹${v}`;
    });

    const gw = pw / stats.length;
    const bw = gw * 0.36;
    stats.forEach((s, i) => {
      const gx = pad.l + i * gw + gw * 0.12;
      const b1 = svgEl("rect", { x: gx, y: yOf(s.avgClose), width: bw, height: pad.t + ph - yOf(s.avgClose), fill: C.blue, rx: 1.5 }, svg);
      const b2 = svgEl("rect", { x: gx + bw + 1.5, y: yOf(s.maxHigh), width: bw, height: pad.t + ph - yOf(s.maxHigh), fill: s.yr >= 2018 ? C.crimson : "#94a3b8", rx: 1.5 }, svg);
      [b1, b2].forEach((el) => {
        el.addEventListener("mousemove", (evt) =>
          showTip(evt, `<strong>${s.yr}</strong><br>Avg Close: ${fmtINR(s.avgClose)}<br>Peak High: ${fmtINR(s.maxHigh)}`)
        );
        el.addEventListener("mouseleave", hideTip);
      });
      const t = svgEl("text", { x: pad.l + i * gw + gw / 2, y: H - 12, fill: C.muted, "font-size": 9.5, "text-anchor": "middle" }, svg);
      t.textContent = `'${String(s.yr).slice(2)}`;
    });

    // Mini legend
    svgEl("rect", { x: W - 190, y: 6, width: 10, height: 10, fill: C.blue, rx: 2 }, svg);
    svgEl("text", { x: W - 175, y: 15, fill: C.slate, "font-size": 10 }, svg).textContent = "Avg Close";
    svgEl("rect", { x: W - 115, y: 6, width: 10, height: 10, fill: "#94a3b8", rx: 2 }, svg);
    svgEl("text", { x: W - 100, y: 15, fill: C.slate, "font-size": 10 }, svg).textContent = "Peak High";

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- Histogram Toggle (Raw vs Log1p) ----------
  let histMode = "raw";
  function renderHistogram() {
    const wrap = document.getElementById("hist-chart");
    const xs = histMode === "raw" ? data.map((d) => d.close) : data.map((d) => d.logClose);
    const sk = skewness(xs);
    document.getElementById("hist-title").textContent =
      histMode === "raw" ? `Raw Close Distribution (Skew: ${sk.toFixed(3)})` : `log1p(Close) Distribution (Skew: ${sk.toFixed(3)})`;
    document.getElementById("hist-note").textContent =
      histMode === "raw"
        ? "Heavy positive skew caused by the 2016–2018 bull rally. Toggle log1p to see variance stabilization."
        : "Near-zero skewness (0.002) makes multiplicative errors balanced across ₹10 and ₹370 regimes.";

    const bins = 18;
    const lo = Math.min(...xs), hi = Math.max(...xs);
    const step = (hi - lo) / bins;
    const counts = new Array(bins).fill(0);
    xs.forEach((v) => { counts[Math.min(Math.floor((v - lo) / step), bins - 1)] += 1; });
    const maxC = Math.max(...counts);

    const W = 540, H = 240, pad = { l: 42, r: 14, t: 18, b: 34 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const bw = pw / bins;
    const col = histMode === "raw" ? C.blue : C.teal;

    svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: pad.t + ph, y2: pad.t + ph, stroke: C.border }, svg);
    counts.forEach((c, i) => {
      const h = (c / maxC) * ph;
      const r = svgEl("rect", { x: pad.l + i * bw + 1.5, y: pad.t + ph - h, width: bw - 3, height: Math.max(h, 0.5), fill: col, rx: 2 }, svg);
      const a = lo + i * step, b = a + step;
      r.addEventListener("mousemove", (evt) =>
        showTip(evt, `<strong>Bin: ${a.toFixed(2)} – ${b.toFixed(2)}</strong><br>Months: ${c}`)
      );
      r.addEventListener("mouseleave", hideTip);
    });
    for (let k = 0; k <= 4; k++) {
      const v = lo + (k / 4) * (hi - lo);
      const t = svgEl("text", { x: pad.l + (k / 4) * pw, y: H - 11, fill: C.muted, "font-size": 10, "text-anchor": "middle" }, svg);
      t.textContent = histMode === "raw" ? `₹${v.toFixed(0)}` : v.toFixed(2);
    }
    svgEl("text", { x: pad.l - 6, y: pad.t + 8, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svg).textContent = maxC;
    svgEl("text", { x: pad.l - 6, y: pad.t + ph + 3, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svg).textContent = "0";

    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- Intra-Month Volatility Bar Chart ----------
  function renderVolatility() {
    const wrap = document.getElementById("vol-chart");
    const W = 540, H = 235, pad = { l: 46, r: 10, t: 16, b: 30 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const ymax = 200;
    const yOf = (v) => pad.t + ph - (v / ymax) * ph;
    [0, 50, 100, 150, 200].forEach((v) => {
      svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: yOf(v), y2: yOf(v), stroke: v === 0 ? C.border : C.grid }, svg);
      svgEl("text", { x: pad.l - 6, y: yOf(v) + 4, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svg).textContent = `₹${v}`;
    });
    const bw = pw / data.length;
    data.forEach((d, i) => {
      const h = (d.range / ymax) * ph;
      const r = svgEl("rect", {
        x: pad.l + i * bw, y: pad.t + ph - h, width: Math.max(bw - 0.3, 1), height: Math.max(h, 0.5),
        fill: d.regime === "Crisis" ? C.crimson : C.blue,
      }, svg);
      r.addEventListener("mousemove", (evt) =>
        showTip(evt, `<strong>${d.date}</strong> (${d.regime})<br>High − Low: ${fmtINR(d.range)}<br>Low: ${fmtINR(d.low)} | High: ${fmtINR(d.high)}`)
      );
      r.addEventListener("mouseleave", hideTip);
    });
    [2005, 2010, 2015, 2020].forEach((yr) => {
      const idx = data.findIndex((d) => d.year === yr);
      svgEl("text", { x: pad.l + idx * bw, y: H - 10, fill: C.muted, "font-size": 10, "text-anchor": "middle" }, svg).textContent = yr;
    });
    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- Calendar Seasonality ----------
  function renderSeasonality() {
    const wrap = document.getElementById("season-chart");
    const avgs = MONTH_NAMES.map((_, m) => {
      const vals = data.filter((d) => d.month === m && d.retPct !== null).map((d) => d.retPct);
      return mean(vals);
    });
    const maxAbs = Math.max(...avgs.map(Math.abs)) + 2;
    const W = 540, H = 235, pad = { l: 42, r: 10, t: 22, b: 30 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const zeroY = pad.t + ph / 2;
    svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: zeroY, y2: zeroY, stroke: C.slate, "stroke-width": 1.1 }, svg);
    const bw = pw / 12;
    avgs.forEach((v, i) => {
      const h = (Math.abs(v) / maxAbs) * (ph / 2);
      const y = v >= 0 ? zeroY - h : zeroY;
      const col = v >= 0 ? C.teal : C.crimson;
      const r = svgEl("rect", { x: pad.l + i * bw + 4, y, width: bw - 8, height: Math.max(h, 1), fill: col, rx: 2 }, svg);
      r.addEventListener("mousemove", (evt) =>
        showTip(evt, `<strong>${MONTH_NAMES[i]}</strong><br>Avg MoM Return: ${v >= 0 ? "+" : ""}${v.toFixed(2)}%`)
      );
      r.addEventListener("mouseleave", hideTip);
      const lbl = svgEl("text", { x: pad.l + i * bw + bw / 2, y: v >= 0 ? y - 4 : y + h + 11, fill: col, "font-size": 8.8, "font-weight": 700, "text-anchor": "middle" }, svg);
      lbl.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
      svgEl("text", { x: pad.l + i * bw + bw / 2, y: H - 10, fill: C.muted, "font-size": 9.5, "text-anchor": "middle" }, svg).textContent = MONTH_NAMES[i];
    });
    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- Hypothesis Scatter: Close(n) vs Open(n+1) ----------
  function renderHypothesisScatter() {
    const wrap = document.getElementById("scatter-chart");
    const pairs = data.slice(0, -1).map((d, i) => ({ d, next: data[i + 1] }));
    const rVal = pearson(pairs.map((p) => p.d.close), pairs.map((p) => p.next.open));
    document.getElementById("hypo-badge").textContent = `r = ${rVal.toFixed(5)}`;

    const W = 540, H = 285, pad = { l: 48, r: 16, t: 18, b: 38 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const vmax = 390;
    const xOf = (v) => pad.l + (v / vmax) * pw;
    const yOf = (v) => pad.t + ph - (v / vmax) * ph;

    [0, 100, 200, 300, 400].forEach((v) => {
      if (v > vmax) return;
      svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: yOf(v), y2: yOf(v), stroke: v === 0 ? C.border : C.grid }, svg);
      svgEl("text", { x: pad.l - 6, y: yOf(v) + 4, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svg).textContent = `₹${v}`;
      svgEl("text", { x: xOf(v), y: pad.t + ph + 16, fill: C.muted, "font-size": 10, "text-anchor": "middle" }, svg).textContent = `₹${v}`;
    });
    svgEl("line", { x1: xOf(0), y1: yOf(0), x2: xOf(vmax), y2: yOf(vmax), stroke: C.crimson, "stroke-width": 1.2, "stroke-dasharray": "4 3" }, svg);
    pairs.forEach(({ d, next }) => {
      const c = svgEl("circle", { cx: xOf(d.close), cy: yOf(next.open), r: 3.4, fill: C.teal, opacity: 0.78 }, svg);
      c.addEventListener("mousemove", (evt) =>
        showTip(evt, `<strong>${d.date} → ${next.date}</strong><br>Close(n): ${fmtINR(d.close)}<br>Open(n+1): ${fmtINR(next.open)}<br>Gap: ${fmtINR(next.open - d.close)}`)
      );
      c.addEventListener("mouseleave", hideTip);
    });
    svgEl("text", { x: pad.l + pw / 2, y: H - 4, fill: C.slate, "font-size": 10.5, "text-anchor": "middle" }, svg).textContent = "Close Price — Month n (INR)";
    wrap.innerHTML = "";
    wrap.appendChild(svg);
  }

  // ---------- Correlation Heatmap ----------
  function renderHeatmap() {
    const grid = document.getElementById("heatmap-grid");
    const feats = [
      { key: "open", label: "Open" },
      { key: "high", label: "High" },
      { key: "low", label: "Low" },
      { key: "close", label: "Close" },
      { key: "range", label: "Range" },
      { key: "prevClose", label: "Prev_Close" },
      { key: "ma3", label: "MA_3_Lag" },
    ];
    const clean = data.filter((d) => d.ma3 !== null && d.prevClose !== null);
    let html = `<div></div>` + feats.map((f) => `<div class="hm-hdr">${f.label.replace("_", " ")}</div>`).join("");
    feats.forEach((rf) => {
      html += `<div class="hm-row-lbl">${rf.label}</div>`;
      feats.forEach((cf) => {
        const rv = pearson(clean.map((d) => d[rf.key]), clean.map((d) => d[cf.key]));
        const bg = rv >= 0
          ? `rgba(22, 72, 168, ${Math.max(0.08, Math.pow(rv, 1.35) * 0.92).toFixed(2)})`
          : `rgba(220, 38, 38, ${Math.max(0.08, Math.abs(rv) * 0.85).toFixed(2)})`;
        const fg = Math.abs(rv) > 0.62 ? "#ffffff" : "#0f172a";
        html += `<div class="hm-cell" style="background:${bg};color:${fg}" title="${rf.label} vs ${cf.label}: ${rv.toFixed(4)}">${rv.toFixed(2)}</div>`;
      });
    });
    grid.innerHTML = html;
  }

  // ---------- Descriptive Statistics Table ----------
  function renderStatsTable() {
    const specs = [
      { lbl: "Open", key: "open" },
      { lbl: "High", key: "high" },
      { lbl: "Low", key: "low" },
      { lbl: "Close", key: "close" },
      { lbl: "Range (H − L)", key: "range" },
    ];
    let html = `<table><thead><tr>
      <th>Feature</th><th class="num">Min (₹)</th><th class="num">25% (₹)</th>
      <th class="num">Median (₹)</th><th class="num">75% (₹)</th><th class="num">Max (₹)</th>
      <th class="num">Mean (₹)</th><th class="num">Std (₹)</th><th class="num">IQR Outliers</th>
    </tr></thead><tbody>`;
    specs.forEach((s) => {
      const xs = data.map((d) => d[s.key]);
      const q1 = quantile(xs, 0.25), med = quantile(xs, 0.5), q3 = quantile(xs, 0.75);
      const iqr = q3 - q1;
      const out = xs.filter((v) => v < q1 - 1.5 * iqr || v > q3 + 1.5 * iqr).length;
      html += `<tr>
        <td><strong>${s.lbl}</strong></td>
        <td class="num">${Math.min(...xs).toFixed(2)}</td>
        <td class="num">${q1.toFixed(2)}</td>
        <td class="num">${med.toFixed(2)}</td>
        <td class="num">${q3.toFixed(2)}</td>
        <td class="num">${Math.max(...xs).toFixed(2)}</td>
        <td class="num">${mean(xs).toFixed(2)}</td>
        <td class="num">${stdSample(xs).toFixed(2)}</td>
        <td class="num">${out}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById("stats-table").innerHTML = html;
  }

  // ---------- Live In-Browser OLS / Ridge Regression Engine ----------
  function solveLinearSystem(A, b) {
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
      }
      [M[col], M[pivot]] = [M[pivot], M[col]];
      const div = M[col][col] || 1e-12;
      for (let j = col; j <= n; j++) M[col][j] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = M[r][col];
        for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
      }
    }
    return M.map((row) => row[n]);
  }

  function fitStandardizedRidge(Xraw, y, alpha) {
    const n = Xraw.length;
    const p = Xraw[0].length;
    const means = Array.from({ length: p }, (_, j) => mean(Xraw.map((r) => r[j])));
    const stds = Array.from({ length: p }, (_, j) => {
      const m = means[j];
      return Math.sqrt(Xraw.reduce((a, r) => a + (r[j] - m) ** 2, 0) / n) || 1;
    });
    const X = Xraw.map((r) => r.map((v, j) => (v - means[j]) / stds[j]));
    const yMean = mean(y);
    const yc = y.map((v) => v - yMean);

    // Normal equations: (X^T X + alpha * I) w = X^T yc
    const XtX = Array.from({ length: p }, () => new Array(p).fill(0));
    const Xty = new Array(p).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < p; j++) {
        Xty[j] += X[i][j] * yc[i];
        for (let k = 0; k < p; k++) XtX[j][k] += X[i][j] * X[i][k];
      }
    }
    for (let j = 0; j < p; j++) XtX[j][j] += alpha;
    const coef = solveLinearSystem(XtX, Xty);

    return {
      intercept: yMean,
      coef,
      means,
      stds,
      predict(xRow) {
        let s = this.intercept;
        for (let j = 0; j < p; j++) s += this.coef[j] * ((xRow[j] - this.means[j]) / this.stds[j]);
        return s;
      },
    };
  }

  function evalMetrics(yTrue, yPred, p) {
    const n = yTrue.length;
    const mse = mean(yTrue.map((y, i) => (y - yPred[i]) ** 2));
    const rmse = Math.sqrt(mse);
    const mae = mean(yTrue.map((y, i) => Math.abs(y - yPred[i])));
    const mape = mean(yTrue.map((y, i) => Math.abs((y - yPred[i]) / Math.max(Math.abs(y), 1e-6)))) * 100;
    const ym = mean(yTrue);
    const ssTot = yTrue.reduce((a, y) => a + (y - ym) ** 2, 0);
    const ssRes = yTrue.reduce((a, y, i) => a + (y - yPred[i]) ** 2, 0);
    const r2 = 1 - ssRes / ssTot;
    const adjR2 = 1 - ((1 - r2) * (n - 1)) / Math.max(n - p - 1, 1);
    return { rmse, mae, mape, r2, adjR2 };
  }

  const mlState = { exp: "ohlc", model: "ridge", alpha: 1.0 };
  let activeModelInfo = null;

  function renderMLLab() {
    const isCausal = mlState.exp === "causal";
    const featKeys = isCausal ? ["open", "prevClose", "ma3"] : ["open", "high", "low"];
    const featLabels = isCausal ? ["Open", "Prev_Close", "MA_3_Lag"] : ["Open", "High", "Low"];
    const alpha = mlState.model === "ols" ? 0 : mlState.alpha;

    const slider = document.getElementById("alpha-slider");
    slider.disabled = mlState.model === "ols";
    document.getElementById("alpha-val").textContent = mlState.model === "ols" ? "0.0 (OLS)" : alpha.toFixed(1);

    const clean = data.filter((d) => featKeys.every((k) => d[k] !== null));
    const splitIdx = Math.floor(clean.length * 0.8);
    const train = clean.slice(0, splitIdx);
    const test = clean.slice(splitIdx);

    const Xtr = train.map((d) => featKeys.map((k) => (isCausal ? Math.log1p(d[k]) : d[k])));
    const Xte = test.map((d) => featKeys.map((k) => (isCausal ? Math.log1p(d[k]) : d[k])));
    const ytrRaw = train.map((d) => d.close);
    const yteRaw = test.map((d) => d.close);
    const ytr = isCausal ? ytrRaw.map((v) => Math.log1p(v)) : ytrRaw;

    const fitted = fitStandardizedRidge(Xtr, ytr, alpha);
    const predTr = Xtr.map((x) => (isCausal ? Math.expm1(fitted.predict(x)) : fitted.predict(x)));
    const predTe = Xte.map((x) => (isCausal ? Math.expm1(fitted.predict(x)) : fitted.predict(x)));

    const mTr = evalMetrics(ytrRaw, predTr, featKeys.length);
    const mTe = evalMetrics(yteRaw, predTe, featKeys.length);
    activeModelInfo = { fitted, featKeys, featLabels, isCausal, model: mlState.model, alpha };

    const metricItems = [
      { v: `₹${mTr.rmse.toFixed(2)}`, l: "Train RMSE" },
      { v: `₹${mTe.rmse.toFixed(2)}`, l: "Test RMSE" },
      { v: `₹${mTe.mae.toFixed(2)}`, l: "Test MAE" },
      { v: `${mTe.mape.toFixed(1)}%`, l: "Test MAPE" },
      { v: mTe.r2.toFixed(4), l: "Test R²" },
      { v: mTe.adjR2.toFixed(4), l: "Adj R²" },
    ];
    document.getElementById("ml-metrics").innerHTML = metricItems
      .map((m) => `<div class="metric-box"><div class="mv">${m.v}</div><div class="ml">${m.l}</div></div>`)
      .join("");

    // Actual vs Predicted plot
    const pWrap = document.getElementById("pred-chart");
    const W = 540, H = 250, pad = { l: 48, r: 14, t: 18, b: 32 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const svgP = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const ymaxP = Math.max(...yteRaw, ...predTe) * 1.08;
    const yminP = Math.min(0, ...yteRaw, ...predTe);
    const xOf = (i) => pad.l + (i / (test.length - 1)) * pw;
    const yOf = (v) => pad.t + ph - ((v - yminP) / (ymaxP - yminP)) * ph;

    for (let s = 0; s <= 4; s++) {
      const v = yminP + ((ymaxP - yminP) * s) / 4;
      svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: yOf(v), y2: yOf(v), stroke: s === 0 ? C.border : C.grid }, svgP);
      svgEl("text", { x: pad.l - 6, y: yOf(v) + 4, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svgP).textContent = `₹${v.toFixed(0)}`;
    }
    svgEl("polyline", { points: yteRaw.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" "), fill: "none", stroke: C.blue, "stroke-width": 2.2 }, svgP);
    svgEl("polyline", { points: predTe.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" "), fill: "none", stroke: C.crimson, "stroke-width": 2.1, "stroke-dasharray": "5 3" }, svgP);

    test.forEach((d, i) => {
      const hit = svgEl("circle", { cx: xOf(i), cy: yOf(yteRaw[i]), r: 6, fill: "transparent", style: "cursor:crosshair" }, svgP);
      hit.addEventListener("mousemove", (evt) =>
        showTip(evt, `<strong>${d.date}</strong><br>Actual: ${fmtINR(yteRaw[i])}<br>Predicted: ${fmtINR(predTe[i])}<br>Error: ${fmtINR(yteRaw[i] - predTe[i])}`)
      );
      hit.addEventListener("mouseleave", hideTip);
    });
    [0, Math.floor(test.length / 2), test.length - 1].forEach((i) => {
      svgEl("text", { x: xOf(i), y: H - 10, fill: C.muted, "font-size": 10, "text-anchor": "middle" }, svgP).textContent = test[i].date;
    });
    pWrap.innerHTML = "";
    pWrap.appendChild(svgP);

    // Residuals scatter
    const rWrap = document.getElementById("resid-chart");
    const svgR = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const resids = yteRaw.map((y, i) => y - predTe[i]);
    const maxAbsR = Math.max(...resids.map(Math.abs), 10) * 1.15;
    const xMinR = Math.min(...predTe) * 0.9;
    const xMaxR = Math.max(...predTe) * 1.05;
    const xrOf = (v) => pad.l + ((v - xMinR) / Math.max(xMaxR - xMinR, 1)) * pw;
    const yrOf = (v) => pad.t + ph / 2 - (v / maxAbsR) * (ph / 2);

    svgEl("line", { x1: pad.l, x2: pad.l + pw, y1: yrOf(0), y2: yrOf(0), stroke: C.crimson, "stroke-width": 1.3, "stroke-dasharray": "4 3" }, svgR);
    svgEl("text", { x: pad.l - 6, y: pad.t + 8, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svgR).textContent = `+₹${maxAbsR.toFixed(0)}`;
    svgEl("text", { x: pad.l - 6, y: yrOf(0) + 4, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svgR).textContent = "₹0";
    svgEl("text", { x: pad.l - 6, y: pad.t + ph, fill: C.muted, "font-size": 10, "text-anchor": "end" }, svgR).textContent = `-₹${maxAbsR.toFixed(0)}`;

    resids.forEach((e, i) => {
      const c = svgEl("circle", { cx: xrOf(predTe[i]), cy: yrOf(e), r: 4, fill: C.navy, opacity: 0.78 }, svgR);
      c.addEventListener("mousemove", (evt) =>
        showTip(evt, `<strong>${test[i].date}</strong><br>Predicted: ${fmtINR(predTe[i])}<br>Residual: ${fmtINR(e)}`)
      );
      c.addEventListener("mouseleave", hideTip);
    });
    svgEl("text", { x: pad.l + pw / 2, y: H - 10, fill: C.muted, "font-size": 10, "text-anchor": "middle" }, svgR).textContent = "Predicted Close (INR)";
    rWrap.innerHTML = "";
    rWrap.appendChild(svgR);

    const coefTxt = featLabels
      .map((l, i) => `<code>${l}: ${fitted.coef[i].toFixed(4)}</code>`)
      .join(" &nbsp;•&nbsp; ");
    document.getElementById("coef-summary").innerHTML =
      `<strong>Standardized Coefficients</strong> (train n=${train.length}, test n=${test.length}): &nbsp; ${coefTxt}` +
      (isCausal
        ? " &nbsp; <em>(log-log space: log1p(X) → log1p(y), preventing exponential blow-up during high-price peaks)</em>"
        : " &nbsp; <em>(in INR space)</em>");

    renderPredictorInputs();
  }

  // ---------- Interactive What-If Predictor ----------
  function renderPredictorInputs() {
    if (!activeModelInfo) return;
    const { featLabels, isCausal } = activeModelInfo;
    const defaults = isCausal ? [15.0, 14.67, 13.41] : [145.0, 160.0, 138.0];
    const group = document.getElementById("predictor-inputs");
    group.innerHTML = featLabels
      .map(
        (lbl, i) => `<div class="num-field">
          <label for="pred-in-${i}">${lbl} (₹)</label>
          <input type="number" id="pred-in-${i}" step="0.5" min="1" value="${defaults[i]}" />
        </div>`
      )
      .join("");
    document.getElementById("predictor-mode-note").textContent = isCausal
      ? "Active model: Experiment B (Strictly Causal Pre-Trade, log1p target). Defaults reflect Nov-20 context."
      : "Active model: Experiment A (Same-Month OHLC Baseline). Note: High/Low are realized at month end.";

    featLabels.forEach((_, i) => {
      document.getElementById(`pred-in-${i}`).addEventListener("input", updatePrediction);
    });
    updatePrediction();
  }

  function updatePrediction() {
    if (!activeModelInfo) return;
    const { fitted, featLabels, isCausal, model, alpha } = activeModelInfo;
    const vals = featLabels.map((_, i) => parseFloat(document.getElementById(`pred-in-${i}`).value) || 0);
    const modelInput = isCausal ? vals.map((v) => Math.log1p(Math.max(0, v))) : vals;
    const raw = fitted.predict(modelInput);
    const pred = isCausal ? Math.max(0, Math.expm1(raw)) : Math.max(0, raw);
    document.getElementById("pred-value").textContent = fmtINR(pred);
    document.getElementById("pred-sub").textContent = `${model === "ols" ? "OLS Linear" : `Ridge (α=${alpha.toFixed(1)})`} • ${isCausal ? "Causal log1p" : "OHLC Baseline"}`;
  }

  // ---------- Wire Controls ----------
  document.querySelectorAll("#regime-filters .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#regime-filters .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      explorerState.regime = btn.dataset.regime;
      renderMainChart();
    });
  });
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      explorerState.mode = btn.dataset.mode;
      renderMainChart();
    });
  });
  document.getElementById("toggle-ma3").addEventListener("change", (e) => {
    explorerState.ma3 = e.target.checked;
    renderMainChart();
  });
  document.getElementById("toggle-ma12").addEventListener("change", (e) => {
    explorerState.ma12 = e.target.checked;
    renderMainChart();
  });
  document.querySelectorAll("[data-hist]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hist]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      histMode = btn.dataset.hist;
      renderHistogram();
    });
  });
  document.querySelectorAll("#exp-toggle .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#exp-toggle .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      mlState.exp = btn.dataset.exp;
      renderMLLab();
    });
  });
  document.querySelectorAll("#model-toggle .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#model-toggle .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      mlState.model = btn.dataset.model;
      renderMLLab();
    });
  });
  document.getElementById("alpha-slider").addEventListener("input", (e) => {
    mlState.alpha = parseFloat(e.target.value);
    renderMLLab();
  });

  // ---------- Initial Render ----------
  renderHeroSpark();
  renderKPIs();
  renderMainChart();
  renderYearlyChart();
  renderHistogram();
  renderVolatility();
  renderSeasonality();
  renderHypothesisScatter();
  renderHeatmap();
  renderStatsTable();
  renderMLLab();
})();
