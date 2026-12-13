// ---- shared helpers and the track map (canvas). S = state, V = current map view.
const $ = id => document.getElementById(id);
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
function posAt(d) {
  d = ((d % L) + L) % L; if (d < ringD[0]) d += L;
  const i = bsearch(ringD, d), f = (d - ringD[i]) / ((ringD[i + 1] - ringD[i]) || 1);
  return [lerp(ringX[i], ringX[i + 1], f), lerp(ringY[i], ringY[i + 1], f)];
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
  if (S.cam === "whole") return fit(wholeBox, 30);
  if (S.cam === "selected") { const b = selBox();
    return { cx: (b[0] + b[1]) / 2, cy: (b[2] + b[3]) / 2, s: S.zoom }; }
  if (S.cam === "follow-you" || S.cam === "follow-opt") {
    const p = posAt(dAt(S.cam === "follow-you" ? "you" : "opt", tc));
    return { cx: p[0], cy: p[1], s: S.zoom };
  }
  return S.free;
}
function setCam(c, fitSel) {
  S.cam = c;
  if (c === "selected" && fitSel) S.zoom = clampZ(fit(selBox(), 25).s);
  if (CAMS.includes(c)) $("cam").value = c;
}
function toFree() { if (S.cam !== "free") { S.free = Object.assign({}, curView(S.t)); S.cam = "free"; } }

// ---- drawing
const sx = x => (x - V.cx) * V.s + S.W / 2, sy = y => S.H / 2 - (y - V.cy) * V.s;
function poly(xs, ys, i0, i1) {
  for (let i = i0; i <= i1; i++) ctx[i === i0 ? "moveTo" : "lineTo"](sx(xs[i]), sy(ys[i]));
}
function halo(text, x, y, color) {
  ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.strokeText(text, x, y);
  ctx.fillStyle = color; ctx.fillText(text, x, y);
}
function drawStartFinish() {
  let k = 0; for (let i = 0; i < N; i++) if (Math.abs(T.d[i]) < Math.abs(T.d[k])) k = i;
  const x1 = sx(T.rx[k]), y1 = sy(T.ry[k]), x2 = sx(T.lx[k]), y2 = sy(T.ly[k]);
  const len = Math.hypot(x2 - x1, y2 - y1) || 1, ux = (x2 - x1) / len, uy = (y2 - y1) / len;
  const th = Math.max(3 * V.s, 8), n = 8, c = len / n;
  for (let r = 0; r < 2; r++) for (let j = 0; j < n; j++) {
    ctx.fillStyle = (j + r) % 2 ? "#fff" : "#111";
    const ax = x1 + ux * c * j + uy * th * (r - 1) / 2, ay = y1 + uy * c * j - ux * th * (r - 1) / 2;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax + ux * c, ay + uy * c);
    ctx.lineTo(ax + ux * c + uy * th / 2, ay + uy * c - ux * th / 2);
    ctx.lineTo(ax + uy * th / 2, ay - ux * th / 2); ctx.fill();
  }
}
function drawCar(lap, t, color, tag, dy) {
  for (let k = 15; k >= 1; k--) {      // trail of the last 1.5 s, fading
    const a = posAt(dAt(lap, t - k * 0.1)), b = posAt(dAt(lap, t - (k - 1) * 0.1));
    ctx.strokeStyle = color; ctx.globalAlpha = 0.6 * (1 - k / 16);
    ctx.lineWidth = Math.max(2 * V.s, 3); ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(sx(a[0]), sy(a[1])); ctx.lineTo(sx(b[0]), sy(b[1])); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  const p = posAt(dAt(lap, t)), x = sx(p[0]), y = sy(p[1]), r = Math.max(2.5 * V.s, 6);
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = color; ctx.fill();
  ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
  ctx.font = "bold 12px system-ui,sans-serif"; ctx.textAlign = "left";
  halo(tag, x + r + 4, y + dy, color);
}
function drawMap() {
  const t = tcl(); V = curView(t);
  ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
  ctx.fillStyle = "#e4efd9"; ctx.fillRect(0, 0, S.W, S.H);
  ctx.lineJoin = "round"; ctx.lineCap = "butt";
  ctx.beginPath(); poly(T.lx, T.ly, 0, N - 1); ctx.closePath();     // tarmac ring
  poly(T.rx, T.ry, 0, N - 1); ctx.closePath();
  ctx.fillStyle = "#9a9a9a"; ctx.fill("evenodd");
  ctx.strokeStyle = "#555"; ctx.lineWidth = 1.5;
  for (const [xs, ys] of [[T.lx, T.ly], [T.rx, T.ry]]) {
    ctx.beginPath(); poly(xs, ys, 0, N - 1); ctx.closePath(); ctx.stroke();
  }
  for (const s of P.sectors) {                                       // gain-coloured centre line
    ctx.beginPath(); poly(s.x, s.y, 0, s.x.length - 1);
    ctx.strokeStyle = s.color; ctx.lineWidth = Math.max(1.5 * V.s, 2); ctx.stroke();
  }
  const sel = sector(S.sel), ia = ringD.findIndex(d => d >= sel.d0);
  const ib = ringD.findIndex(d => d > sel.d1) - 1;
  ctx.beginPath(); poly(T.lx, T.ly, ia, ib);                         // selected outline
  for (let i = ib; i >= ia; i--) ctx.lineTo(sx(T.rx[i]), sy(T.ry[i]));
  ctx.closePath(); ctx.strokeStyle = "#1a1a1a"; ctx.lineWidth = 3; ctx.stroke();
  ctx.lineCap = "round"; ctx.lineWidth = Math.max(2 * V.s, 3);
  for (const [lanes, c] of [[P.your_lanes, P.colors.you], [P.sug_lanes, P.colors.opt]]) {
    ctx.strokeStyle = c;
    for (const z of lanes) { ctx.beginPath(); poly(z.x, z.y, 0, z.x.length - 1); ctx.stroke(); }
  }
  ctx.font = "bold 12px system-ui,sans-serif"; ctx.textAlign = "center";
  for (const s of P.sectors) halo(String(s.ms), sx(s.label[0]), sy(s.label[1]) - 10, "#222");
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
function readoutMap() {
  const t = tcl(), dy = dAt("you", t), dop = dAt("opt", t), tg = t - tAtDist("opt", dy);
  const car = (lap, d) => t >= P.laps[lap].time ? "finished" : `${sectorAt(d).ms} ${sectorAt(d).name}`;
  const kmh = lap => t >= P.laps[lap].time ? "-" : fmt(speedAt(lap, t), 0) + " km/h";
  const ro = $("ro"); ro.textContent = "";
  for (const [color, text] of [
    [P.colors.you, `You: ${car("you", dy)}, ${kmh("you")}`],
    [P.colors.opt, `Optimized: ${car("opt", dop)}, ${kmh("opt")}`],
    ["#222", `Optimized is ${fmt(dop - dy, 0)} m ahead (${tg >= 0 ? "+" : ""}${fmt(tg, 2)} s)`]]) {
    const s = document.createElement("span"); s.style.color = color; s.textContent = text;
    ro.appendChild(s);
  }
  if (document.activeElement !== $("zoom")) $("zoom").value = Math.log10(clampZ(V.s));
  $("zv").textContent = fmt(V.s, V.s < 1 ? 2 : 1) + " px/m";
}
function resizeMap() {
  const r = $("wrap").getBoundingClientRect(); S.dpr = window.devicePixelRatio || 1;
  S.W = Math.max(r.width - 2, 10); S.H = Math.max(r.height - 2, 10);
  cv.width = Math.round(S.W * S.dpr); cv.height = Math.round(S.H * S.dpr);
}
function bindMap() {
  $("cam").onchange = e => { setCam(e.target.value, true); };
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
      if (ms) selectMs(ms);
    }
    drag = null; cv.style.cursor = "grab"; });
}
