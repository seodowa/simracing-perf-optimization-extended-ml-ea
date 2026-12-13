// ---- corner detail (Turn sectors): line across the track width, and apex bars (canvas).
const CC = $("cc"), CA = $("ca"), cctx = CC.getContext("2d"), actx = CA.getContext("2d");
const OFF = P.offsets, OFF_STEP = OFF.d[1] - OFF.d[0], PAD_M = 40, TICK_M = 20;
const CORNER_COLORS = { you: P.colors.you, fast: P.colors.opt };
function offAt(arr, d) {               // linear sample of a 2 m lap array, wrapping at the lap
  const f = (((d % L) + L) % L) / OFF_STEP, i = Math.floor(f), n = arr.length;
  return lerp(arr[i % n], arr[(i + 1) % n], f - i);
}
function sizeCanvas(c, ctx2) {         // match the backing store to the layout size; false if hidden
  const w = c.clientWidth, h = c.clientHeight, k = window.devicePixelRatio || 1;
  if (!w || !h) return false;
  if (c.width !== Math.round(w * k) || c.height !== Math.round(h * k)) {
    c.width = Math.round(w * k); c.height = Math.round(h * k); }
  ctx2.setTransform(k, 0, 0, k, 0, 0);
  return true;
}
function haloText(c, text, x, y, color, align) {
  c.textAlign = align; c.lineWidth = 3; c.strokeStyle = "rgba(255,255,255,.9)";
  c.strokeText(text, x, y); c.fillStyle = color; c.fillText(text, x, y);
}
function drawLineChart(s) {
  const W = CC.clientWidth, H = CC.clientHeight, ln = s.line, c = cctx;
  const ml = 56, mr = 10, mt = 6, mb = 18, pw = W - ml - mr, ph = H - mt - mb;
  const a = s.d0 - PAD_M, b = s.d1 + PAD_M, flip = ln.dir === "right" ? 1 : -1;
  const xs = k => ml + (k - a) / (b - a) * pw, step = 2;
  const ds = []; for (let k = a; k <= b + 1e-6; k += step) ds.push(k);
  const u = (arr, k) => flip * offAt(arr, k);          // up = outside of the corner
  const edge = k => { const l = flip * offAt(OFF.wl, k), r = -flip * offAt(OFF.wr, k);
    return [Math.max(l, r), Math.min(l, r)]; };
  let lo = Infinity, hi = -Infinity;
  for (const k of ds) { const e = edge(k); hi = Math.max(hi, e[0]); lo = Math.min(lo, e[1]); }
  const ys = v => mt + (hi - v) / (hi - lo) * ph;
  c.clearRect(0, 0, W, H); c.font = "11px " + FONT;
  c.beginPath(); ds.forEach((k, i) => c[i ? "lineTo" : "moveTo"](xs(k), ys(edge(k)[0])));
  for (let i = ds.length - 1; i >= 0; i--) c.lineTo(xs(ds[i]), ys(edge(ds[i])[1]));
  c.closePath(); c.globalAlpha = 0.4; c.fillStyle = ASPHALT; c.fill(); c.globalAlpha = 1;
  c.fillStyle = "rgba(24,24,27,.06)"; c.fillRect(xs(s.d0), mt, xs(s.d1) - xs(s.d0), ph);
  c.strokeStyle = ASPHALT_EDGE; c.lineWidth = 1;
  for (const j of [0, 1]) { c.beginPath();
    ds.forEach((k, i) => c[i ? "lineTo" : "moveTo"](xs(k), ys(edge(k)[j]))); c.stroke(); }
  const path = (arr, color, w, dash) => { c.beginPath();
    ds.forEach((k, i) => c[i ? "lineTo" : "moveTo"](xs(k), ys(arr ? u(arr, k) : 0)));
    c.setLineDash(dash); c.strokeStyle = color; c.lineWidth = w; c.stroke(); c.setLineDash([]); };
  path(null, ASPHALT_EDGE, 1.5, [1.5, 3]);                    // centre line, dotted grey
  path(OFF.ideal, INK, 1.5, [6, 4]);
  path(OFF.you, CORNER_COLORS.you, 2, []); path(OFF.fast, CORNER_COLORS.fast, 2, []);
  c.strokeStyle = INK; c.lineWidth = 1; c.globalAlpha = 0.7; c.beginPath();
  c.moveTo(xs(ln.apex_d), mt); c.lineTo(xs(ln.apex_d), mt + ph); c.stroke(); c.globalAlpha = 1;
  c.fillStyle = MUTED; c.textAlign = "center"; c.textBaseline = "alphabetic";
  const tick = pw / (b - a) * TICK_M < 46 ? 2 * TICK_M : TICK_M;  // metres from corner start
  const first = Math.ceil((a - s.d0) / tick) * tick;
  for (let m = first; xs(s.d0 + m) <= ml + pw - 12; m += tick) c.fillText(m + " m", xs(s.d0 + m), H - 4);
  const right = xs(ln.apex_d) < ml + pw / 2;
  haloText(c, "apex (ideal line)", xs(ln.apex_d) + (right ? 4 : -4), mt + 24, MUTED,
    right ? "left" : "right");
  const t = tcl(), wid = (offAt(OFF.wl, ln.apex_d) + offAt(OFF.wr, ln.apex_d));
  c.textAlign = "right"; c.fillStyle = MUTED;
  c.fillText("outside", ml - 6, mt + 9); c.fillText("inside", ml - 6, mt + ph - 2);
  c.fillText(fmt(wid, 1) + " m", ml - 6, mt + ph / 2); c.fillText("wide", ml - 6, mt + ph / 2 + 12);
  for (const [lap, key] of [["you", "you"], ["opt", "fast"]]) {  // live cursors
    const d = dAt(lap, t); if (d < a || d > b) continue;
    c.strokeStyle = P.colors[lap]; c.lineWidth = 1; c.beginPath();
    c.moveTo(xs(d), mt); c.lineTo(xs(d), mt + ph); c.stroke();
    c.beginPath(); c.arc(xs(d), ys(u(OFF[key], d)), 3.5, 0, 7); c.fillStyle = P.colors[lap]; c.fill();
    c.lineWidth = 1.5; c.strokeStyle = "#fff"; c.stroke();
  }
}
function drawApexBars(ln) {
  const W = CA.clientWidth, c = actx, rowH = 14, gap = 5;
  const groups = [
    ["Apex radius (m)", [["You", ln.you, P.colors.you], ["Fast drivers", ln.fast, P.colors.opt],
      ["Theoretical line", ln.ideal, "ink"], ["Centre line", ln.centre, ASPHALT_EDGE]]],
    ["Apex speed (km/h)", [["You (recorded)", ln.v_you, P.colors.you],
      ["Fast drivers (median)", ln.v_fast, P.colors.opt]]]];
  c.clearRect(0, 0, W, CA.clientHeight); c.font = "11px " + FONT; c.textBaseline = "middle";
  let y = 2;
  for (const [title, bars] of groups) {
    c.fillStyle = MUTED; c.font = "600 11px " + FONT; c.textAlign = "left"; c.fillText(title, 0, y + 7);
    y += 18; c.font = "11px " + FONT;
    const lw = Math.max(...bars.map(r => c.measureText(r[0]).width)) + 8, vw = 34;
    const full = Math.max(W - lw - vw, 20), mx = Math.max(...bars.map(r => r[1]));
    for (const [name, v, color] of bars) {
      const w = Math.max(v / mx * full, 4);
      c.fillStyle = MUTED; c.textAlign = "left"; c.fillText(name, 0, y + rowH / 2);
      c.beginPath(); c.roundRect(lw, y, w, rowH, 4);
      if (color === "ink") { c.fillStyle = "#fff"; c.fill(); c.strokeStyle = INK; c.lineWidth = 1.5; c.stroke(); }
      else { c.fillStyle = color; c.fill(); }
      c.fillStyle = INK; c.fillText(fmt(v, 1), lw + w + 6, y + rowH / 2);
      y += rowH + gap;
    }
    y += 6;
  }
}
function drawCorner() {
  const s = sector(S.sel), box = $("cor");
  box.style.display = s.line ? "" : "none";
  if (!s.line || !sizeCanvas(CC, cctx) || !sizeCanvas(CA, actx)) return;
  drawLineChart(s); drawApexBars(s.line);
}
