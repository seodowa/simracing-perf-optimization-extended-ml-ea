// ---- shared helpers and the track map (canvas). S = state, V = current map view.
const $ = id => document.getElementById(id);
const FONT = 'system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif';
const INK = "#18181B", MUTED = "#71717A", ASPHALT = "#D4D4D8", ASPHALT_EDGE = "#A1A1AA";
function syncSeg(id, v) {            // mark the segmented-control button holding value v
  for (const b of $(id).children) {
    const on = b.dataset.v === String(v);
    if ((b.getAttribute("aria-checked") === "true") !== on) b.setAttribute("aria-checked", on);
  }
}
function bindSeg(id, onPick) {
  $(id).addEventListener("click", e => { const b = e.target.closest("button");
    if (b) onPick(b.dataset.v); });
}
function fillRange(el) {             // filled part of a range track, via --p
  el.style.setProperty("--p", ((el.value - el.min) / (el.max - el.min) * 100) + "%");
}
const T = P.track, L = T.length, N = T.x.length;
const TMAX = Math.max(P.laps.you.time, P.laps.opt.time);
const ZMIN = 0.15, ZMAX = 25, CAMS = ["whole", "follow-you", "follow-opt", "selected"];
let S = null, V = null;
const cv = $("cv"), ctx = cv.getContext("2d");
const sector = i => P.sectors[i - 1];
const lerp = (a, b, f) => a + (b - a) * f;
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const clampZ = z => clamp(z, ZMIN, ZMAX);
const tcl = () => clamp(S.t, 0, TMAX);
function fail(msg) { const e = $("err"); e.style.display = "block"; e.textContent += msg + "\n"; }

function bsearch(arr, v) {            // largest i with arr[i] <= v, clamped to [0, n-2]
  let lo = 0, hi = arr.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] <= v) lo = m; else hi = m; }
  return lo;
}
function dAt(lap, t) {
  const a = P.laps[lap], tt = clamp(t, 0, a.time), i = bsearch(a.t, tt);
  return lerp(a.d[i], a.d[i + 1], clamp((tt - a.t[i]) / ((a.t[i + 1] - a.t[i]) || 1), 0, 1));
}
function tAtDist(lap, d) {            // time the lap reaches distance d (d is monotone in t)
  const a = P.laps[lap];
  if (d <= a.d[0]) return a.t[0];
  if (d >= a.d[a.d.length - 1]) return a.t[a.t.length - 1];
  const i = bsearch(a.d, d);
  return lerp(a.t[i], a.t[i + 1], (d - a.d[i]) / ((a.d[i + 1] - a.d[i]) || 1));
}
const ringD = T.d.concat([T.d[0] + L]), ringX = T.x.concat([T.x[0]]), ringY = T.y.concat([T.y[0]]);
const RING = {};                       // cars ride their estimated lines, rings indexed by d
for (const k of ["you", "opt"]) { const l = P.lines[k];
  RING[k] = { d: l.d.concat([l.d[0] + L]), x: l.x.concat([l.x[0]]), y: l.y.concat([l.y[0]]) }; }
function posAt(lap, d) {
  const r = RING[lap]; d = ((d % L) + L) % L; if (d < r.d[0]) d += L;
  const i = bsearch(r.d, d), f = (d - r.d[i]) / ((r.d[i + 1] - r.d[i]) || 1);
  return [lerp(r.x[i], r.x[i + 1], f), lerp(r.y[i], r.y[i + 1], f)];
}
const speedAt = (lap, t) => (dAt(lap, t + 0.05) - dAt(lap, t - 0.05)) / 0.1 * 3.6;
function sectorAt(d) {
  d = clamp(d, 0, L - 1e-6);
  return P.sectors.find(s => d >= s.d0 && d < s.d1);
}
const bbox = (xs, ys) => [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
const wholeBox = bbox(T.lx.concat(T.rx), T.ly.concat(T.ry));

// ---- view
function fit(box, pad) {
  const w = box[1] - box[0] + 2 * pad, h = box[3] - box[2] + 2 * pad;
  return { cx: (box[0] + box[1]) / 2, cy: (box[2] + box[3]) / 2, s: Math.min(S.W / w, S.H / h) };
}
const selBox = () => { const s = sector(S.sel); return bbox(s.x, s.y); };
function curView(tc) {
  if (S.cam === "whole") return fit(wholeBox, 60);
  if (S.cam === "selected") { const b = selBox();
    return { cx: (b[0] + b[1]) / 2, cy: (b[2] + b[3]) / 2, s: S.zoom }; }
  if (S.cam === "follow-you" || S.cam === "follow-opt") {
    const lap = S.cam === "follow-you" ? "you" : "opt", p = posAt(lap, dAt(lap, tc));
    return { cx: p[0], cy: p[1], s: S.zoom };
  }
  return S.free;
}
function setCam(c, fitSel) {
  S.cam = c;
  if (c === "selected" && fitSel) S.zoom = clampZ(fit(selBox(), 25).s);
}
function toFree() { if (S.cam !== "free") { S.free = Object.assign({}, curView(S.t)); S.cam = "free"; } }

// ---- drawing
const sx = x => (x - V.cx) * V.s + S.W / 2, sy = y => S.H / 2 - (y - V.cy) * V.s;
function poly(xs, ys, i0, i1) {
  for (let i = i0; i <= i1; i++) ctx[i === i0 ? "moveTo" : "lineTo"](sx(xs[i]), sy(ys[i]));
}
function halo(text, x, y, color) {
  ctx.lineWidth = 3; ctx.strokeStyle = "rgba(250,250,250,.92)"; ctx.strokeText(text, x, y);
  ctx.fillStyle = color; ctx.fillText(text, x, y);
}
function drawStartFinish() {
  let k = 0; for (let i = 0; i < N; i++) if (Math.abs(T.d[i]) < Math.abs(T.d[k])) k = i;
  const x1 = sx(T.rx[k]), y1 = sy(T.ry[k]), x2 = sx(T.lx[k]), y2 = sy(T.ly[k]);
  const len = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / len, uy = (y2 - y1) / len;
  const th = Math.max(3 * V.s, 8), n = 8, c = len / n;
  for (let r = 0; r < 2; r++) for (let j = 0; j < n; j++) {
    ctx.fillStyle = (j + r) % 2 ? "#fff" : INK;
    const ax = x1 + ux * c * j + uy * th * (r - 1) / 2, ay = y1 + uy * c * j - ux * th * (r - 1) / 2;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax + ux * c, ay + uy * c);
    ctx.lineTo(ax + ux * c + uy * th / 2, ay + uy * c - ux * th / 2);
    ctx.lineTo(ax + uy * th / 2, ay - ux * th / 2); ctx.fill();
  }
}
function drawCar(lap, t, color, tag, dy) {
  for (let k = 15; k >= 1; k--) {      // trail of the last 1.5 s, fading
    const a = posAt(lap, dAt(lap, t - k * 0.1)), b = posAt(lap, dAt(lap, t - (k - 1) * 0.1));
    ctx.strokeStyle = color; ctx.globalAlpha = 0.6 * (1 - k / 16);
    ctx.lineWidth = Math.max(2 * V.s, 3); ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(sx(a[0]), sy(a[1])); ctx.lineTo(sx(b[0]), sy(b[1])); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  const p = posAt(lap, dAt(lap, t)), x = sx(p[0]), y = sy(p[1]), r = Math.max(2.5 * V.s, 6);
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = color; ctx.fill();
  ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
  ctx.font = "600 12px " + FONT; ctx.textAlign = "left";
  halo(tag, x + r + 4, y + dy, INK);           // text stays ink; the dot carries the series colour
}
function drawMap() {
  const t = tcl(); V = curView(t);
  ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
  ctx.fillStyle = "#FAFAFA"; ctx.fillRect(0, 0, S.W, S.H);
  ctx.lineJoin = "round"; ctx.lineCap = "butt";
  ctx.beginPath(); poly(T.lx, T.ly, 0, N - 1); ctx.closePath();     // tarmac ring
  poly(T.rx, T.ry, 0, N - 1); ctx.closePath();
  ctx.fillStyle = ASPHALT; ctx.fill("evenodd");
  ctx.strokeStyle = ASPHALT_EDGE; ctx.lineWidth = 1.5;
  for (const [xs, ys] of [[T.lx, T.ly], [T.rx, T.ry]]) {
    ctx.beginPath(); poly(xs, ys, 0, N - 1); ctx.closePath(); ctx.stroke();
  }
  for (const s of P.sectors) {                                       // gain-coloured centre line
    ctx.beginPath(); poly(s.x, s.y, 0, s.x.length - 1);
    ctx.strokeStyle = s.color; ctx.lineWidth = Math.max(1.5 * V.s, 2); ctx.stroke();
  }
  const R = P.raceline;                                              // theoretical line
  ctx.beginPath(); poly(R.x, R.y, 0, R.x.length - 1); ctx.closePath();
  ctx.setLineDash([6, 5]); ctx.strokeStyle = INK; ctx.lineWidth = 1.25; ctx.stroke();
  ctx.setLineDash([]);
  const zoomed = S.cam === "selected";                              // estimated driver lines
  ctx.globalAlpha = zoomed ? 0.85 : 0.55; ctx.lineWidth = zoomed ? 2.5 : 1.5;
  for (const k of ["opt", "you"]) { const l = P.lines[k];
    ctx.beginPath(); poly(l.x, l.y, 0, l.x.length - 1); ctx.closePath();
    ctx.strokeStyle = P.colors[k]; ctx.stroke(); }
  ctx.globalAlpha = 1;
  const sel = sector(S.sel), ia = ringD.findIndex(d => d >= sel.d0);
  const ib = ringD.findIndex(d => d > sel.d1) - 1;
  ctx.beginPath(); poly(T.lx, T.ly, ia, ib);                         // selected outline
  for (let i = ib; i >= ia; i--) ctx.lineTo(sx(T.rx[i]), sy(T.ry[i]));
  ctx.closePath(); ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.stroke();
  ctx.lineCap = "round"; ctx.lineWidth = Math.max(2 * V.s, 3);
  for (const [lanes, c] of [[P.your_lanes, P.colors.you], [P.sug_lanes, P.colors.opt]]) {
    ctx.strokeStyle = c;
    for (const z of lanes) { ctx.beginPath(); poly(z.x, z.y, 0, z.x.length - 1); ctx.stroke(); }
  }
  ctx.font = "600 11px " + FONT; ctx.textAlign = "center";
  for (const s of P.sectors) halo(String(s.ms), sx(s.label[0]), sy(s.label[1]) - 10, MUTED);
  drawStartFinish();
  drawCar("you", t, P.colors.you, "You", -10);
  drawCar("opt", t, P.colors.opt, "Optimized", 16);
}
function hitSector(mx, my) {          // nearest sector centre line within reach of the click
  let best = null, bd = Math.max(16, 8 * V.s);
  for (const s of P.sectors) for (let i = 0; i < s.x.length; i++) {
    const d = Math.hypot(sx(s.x[i]) - mx, sy(s.y[i]) - my);
    if (d < bd) { bd = d; best = s.ms; }
  }
  return best;
}

// ---- readout under the map
const fmt = (v, n) => v.toFixed(n);
const RO = {};
function buildReadout() {            // three cells: label (swatch + name), big value, detail
  for (const [k, color, name] of [["you", P.colors.you, "You"], ["opt", P.colors.opt, "Optimized"],
      ["gap", null, "Gap to optimized"]]) {
    const c = document.createElement("div"), l = document.createElement("div");
    c.className = "rc"; l.className = "l";
    if (color) { const d = document.createElement("i"); d.className = "dot";
      d.style.background = color; l.appendChild(d); }
    l.append(name);
    RO[k] = ["v", "s"].map(n => { const e = document.createElement("div"); e.className = n; return e; });
    c.append(l, ...RO[k]); $("ro").appendChild(c);
  }
}
function readoutMap() {
  const t = tcl(), dy = dAt("you", t), dop = dAt("opt", t), tg = t - tAtDist("opt", dy);
  const car = (lap, d) => t >= P.laps[lap].time ? "finished" : `${sectorAt(d).ms} ${sectorAt(d).name}`;
  const kmh = lap => t >= P.laps[lap].time ? "-" : fmt(speedAt(lap, t), 0);
  const set = (k, v, s) => { RO[k][0].innerHTML = v; RO[k][1].textContent = s; };
  set("you", `${kmh("you")} <small>km/h</small>`, car("you", dy));
  set("opt", `${kmh("opt")} <small>km/h</small>`, car("opt", dop));
  set("gap", `${tg >= 0 ? "+" : ""}${fmt(tg, 2)} <small>s</small>`,
    `Optimized is ${fmt(dop - dy, 0)} m ahead (${tg >= 0 ? "+" : ""}${fmt(tg, 2)} s)`);
  if (document.activeElement !== $("zoom")) $("zoom").value = Math.log10(clampZ(V.s));
  fillRange($("zoom")); syncSeg("cam", S.cam);
  $("zv").textContent = fmt(V.s, V.s < 1 ? 2 : 1) + " px/m";
}
function resizeMap() {
  const r = $("wrap").getBoundingClientRect(); S.dpr = window.devicePixelRatio || 1;
  S.W = Math.max(r.width - 2, 10); S.H = Math.max(r.height - 2, 10);
  cv.width = Math.round(S.W * S.dpr); cv.height = Math.round(S.H * S.dpr);
}
function bindMap() {
  bindSeg("cam", v => setCam(v, true));
  const nudge = d => { const z = $("zoom"); z.value = +z.value + d; z.oninput({ target: z }); };
  $("zout").onclick = () => nudge(-0.1); $("zin").onclick = () => nudge(0.1);
  $("zoom").oninput = e => { const z = clampZ(Math.pow(10, +e.target.value));
    if (S.cam === "whole") toFree(); if (S.cam === "free") S.free.s = z; else S.zoom = z; };
  $("reset").onclick = () => setCam("whole", false);
  cv.addEventListener("wheel", e => {
    e.preventDefault(); toFree();
    const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, v = S.free;
    const wx = v.cx + (mx - S.W / 2) / v.s, wy = v.cy - (my - S.H / 2) / v.s;
    v.s = clampZ(v.s * Math.exp(-e.deltaY * 0.0015));
    v.cx = wx - (mx - S.W / 2) / v.s; v.cy = wy + (my - S.H / 2) / v.s;
  }, { passive: false });
  let drag = null, moved = 0;
  cv.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; moved = 0;
    cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; $("app").focus(); });
  cv.addEventListener("pointermove", e => { if (!drag) return;
    moved += Math.abs(e.clientX - drag[0]) + Math.abs(e.clientY - drag[1]);
    if (moved > 4) { toFree();
      S.free.cx -= (e.clientX - drag[0]) / S.free.s; S.free.cy += (e.clientY - drag[1]) / S.free.s; }
    drag = [e.clientX, e.clientY]; });
  cv.addEventListener("pointerup", e => {
    if (drag && moved <= 4) {          // a click, not a pan: select the sector under it
      const r = cv.getBoundingClientRect(), ms = hitSector(e.clientX - r.left, e.clientY - r.top);
      if (ms) selectMs(ms, true);
    }
    drag = null; cv.style.cursor = "grab"; });
}
