// ---- stacked traces against lap distance (canvas) and the cursor readout table.
const tc = $("tc"), tctx = tc.getContext("2d");
const TR = P.traces, B = P.bounds, NS = P.sectors.length;
const ML = 46, MR = 8, AX = 30, HDR = 14, GREY = "#555", BAND = "rgba(150,150,150,.45)";
const PURPLE = "#6a51a3";
const PANELS = [
  { key: "speed", title: "Speed (km/h)", w: 1.8, src: TR.speed,
    hint: "solid = model prediction, dashed = your recorded lap; grey band = recorded min-max" },
  { key: "brake", title: "Brake (%)", w: 1, src: TR.brake },
  { key: "throttle", title: "Throttle (%)", w: 1, src: TR.throttle },
  { key: "steer", title: "Steering, absolute (deg)", w: 1, src: TR.steer },
  { key: "gain", title: "Time gained (s)", w: 1.1,
    hint: "predicted time the optimized lap is ahead of yours, summed up to here" }];
const TICK_HINT = "orange = your recorded avg, blue = optimized target, grey dashes = fast median, " +
  "band = min-max";
let TW = 0, TH = 0;
const xOf = d => ML + d / L * (TW - ML - MR), dOf = x => (x - ML) / (TW - ML - MR) * L;

function range(p) {                    // [lo, hi] of the panel's y axis
  if (p.key === "speed") {
    const all = TR.speed.lo.concat(TR.speed.hi, TR.speed.you, TR.speed.opt);
    const lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.06;
    return [Math.floor(lo - pad), Math.ceil(hi + pad)];
  }
  if (p.key === "brake" || p.key === "throttle") return [0, 100];
  if (p.key === "steer") return [0, Math.ceil(Math.max(...TR.steer.hi) * 1.05)];
  return [Math.min(0, ...TR.gain), Math.max(...TR.gain) * 1.1];
}
function layoutTraces() {              // y extents of each panel: header strip + plot
  const total = PANELS.reduce((a, p) => a + p.w, 0), h = TH - AX - 4;
  let y = 2;
  for (const p of PANELS) {
    const ph = h * p.w / total;
    p.y0 = y; p.top = y + HDR; p.bot = y + ph - 3; y += ph;
    p.rng = range(p);
  }
}
const yOf = (p, v) => p.bot - (v - p.rng[0]) / (p.rng[1] - p.rng[0]) * (p.bot - p.top);
function line(pts, p, color, w, dash) {
  tctx.beginPath(); tctx.setLineDash(dash || []); tctx.strokeStyle = color; tctx.lineWidth = w;
  pts.forEach(([d, v], i) => tctx[i ? "lineTo" : "moveTo"](xOf(d), yOf(p, v))); tctx.stroke();
  tctx.setLineDash([]);
}
function drawPanel(p) {
  const x0 = xOf(0), x1 = xOf(L), src = p.src;
  tctx.fillStyle = "#fafafa"; tctx.fillRect(x0, p.top, x1 - x0, p.bot - p.top);
  tctx.strokeStyle = "#e1e1e1"; tctx.lineWidth = 1;
  for (const b of B) {
    tctx.beginPath(); tctx.moveTo(xOf(b) + .5, p.top); tctx.lineTo(xOf(b) + .5, p.bot); tctx.stroke();
  }
  if (p.key === "gain") line([[0, 0], [L, 0]], p, "#999", 1);
  else for (let i = 0; i < NS; i++) {  // recorded min-max band per microsector
    const a = xOf(B[i]), b = xOf(B[i + 1]), hi = yOf(p, src.hi[i]), lo = yOf(p, src.lo[i]);
    tctx.fillStyle = BAND; tctx.fillRect(a + 1, hi, b - a - 2, Math.max(lo - hi, 1));
  }
  if (p.key === "speed") {
    line(src.rec_start.flatMap((v, i) => [[B[i], v], [B[i + 1], src.rec_end[i]]]),
      p, P.colors.you, 1.6, [5, 4]);
    line(src.you.map((v, i) => [B[i], v]), p, P.colors.you, 2.2);
    line(src.opt.map((v, i) => [B[i], v]), p, P.colors.opt, 2.2);
  } else if (p.key === "gain") {
    const pts = TR.gain.map((v, i) => [B[i], v]);
    tctx.beginPath(); tctx.moveTo(xOf(0), yOf(p, 0));
    for (const [d, v] of pts) tctx.lineTo(xOf(d), yOf(p, v));
    tctx.lineTo(xOf(L), yOf(p, 0)); tctx.closePath();
    tctx.fillStyle = "rgba(106,81,163,.18)"; tctx.fill();
    line(pts, p, PURPLE, 2.2);
  } else {
    for (const [arr, color, w, dash] of [[src.rec, P.colors.you, 3], [src.opt, P.colors.opt, 3],
        [src.fast, GREY, 2, [4, 3]]])
      for (let i = 0; i < NS; i++) line([[B[i] + 3, arr[i]], [B[i + 1] - 3, arr[i]]], p, color, w, dash);
  }
  tctx.font = "10px system-ui,sans-serif"; tctx.textAlign = "right"; tctx.fillStyle = "#555";
  const dp = p.key === "gain" ? 1 : 0;
  tctx.fillText(fmt(p.rng[1], dp), ML - 4, p.top + 8); tctx.fillText(fmt(p.rng[0], dp), ML - 4, p.bot);
  tctx.textAlign = "left"; tctx.font = "bold 11.5px system-ui,sans-serif"; tctx.fillStyle = "#222";
  tctx.fillText(p.title, ML, p.y0 + 11);
  const tw = tctx.measureText(p.title).width;
  tctx.font = "10.5px system-ui,sans-serif"; tctx.fillStyle = "#666";
  tctx.fillText(p.hint || TICK_HINT, ML + tw + 10, p.y0 + 11);
}
function drawTraces() {
  const t = tcl();
  tctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0); tctx.fillStyle = "#fff"; tctx.fillRect(0, 0, TW, TH);
  const sel = sector(S.sel), bot = PANELS[PANELS.length - 1].bot;
  for (const p of PANELS) {            // selected microsector shaded on every trace
    drawPanel(p); tctx.fillStyle = "rgba(255,213,79,.32)";
    tctx.fillRect(xOf(sel.d0), p.top, xOf(sel.d1) - xOf(sel.d0), p.bot - p.top);
  }
  tctx.font = "9.5px system-ui,sans-serif"; tctx.textAlign = "center"; tctx.fillStyle = "#444";
  for (let i = 0; i < NS; i++) {       // microsector numbers, then lap distance
    const a = xOf(B[i]), b = xOf(B[i + 1]);
    if (b - a > 11) tctx.fillText(String(i + 1), (a + b) / 2, bot + 11);
  }
  for (let m = 0; m <= L; m += 500) tctx.fillText(m + (m === 0 ? " m" : ""), xOf(m), bot + 23);
  for (const [lap, color, w] of [["opt", P.colors.opt, 1.2], ["you", P.colors.you, 2.2]]) {
    const x = xOf(dAt(lap, t));        // blue = optimized car, orange = your car
    tctx.strokeStyle = color; tctx.lineWidth = w; tctx.beginPath();
    for (const p of PANELS) { tctx.moveTo(x, p.top); tctx.lineTo(x, p.bot); }
    tctx.stroke();
  }
}
function resizeTraces() {
  const r = $("twrap").getBoundingClientRect(); S.dpr = window.devicePixelRatio || 1;
  TW = Math.max(r.width, 100); TH = Math.max(r.height, 100);
  tc.width = Math.round(TW * S.dpr); tc.height = Math.round(TH * S.dpr); layoutTraces();
}

// ---- cursor readout: values of each panel at YOUR car's distance
const CELLS = {};
function buildCur() {
  const tb = document.createElement("table"), head = tb.insertRow();
  CELLS.head = document.createElement("th"); head.appendChild(CELLS.head);
  for (const h of ["Speed (km/h)", "Brake (%)", "Throttle (%)", "Steering (deg)",
      "Time gained by optimized lap so far (predicted)"]) {
    const th = document.createElement("th"); th.textContent = h; head.appendChild(th);
  }
  for (const [row, label, color] of [["you", "You", P.colors.you], ["opt", "Optimized", P.colors.opt],
      ["fast", "Fast median", GREY]]) {
    const tr = tb.insertRow(), th = document.createElement("th");
    th.textContent = label; th.style.color = color; tr.appendChild(th);
    for (const c of ["speed", "brake", "throttle", "steer", "gain"]) CELLS[row + c] = tr.insertCell();
  }
  $("cur").appendChild(tb);
}
function readoutTraces() {
  const d = clamp(dAt("you", tcl()), 0, L - 1e-6), s = sectorAt(d), i = s.ms - 1;
  const f = (d - B[i]) / (B[i + 1] - B[i]);
  const at = a => lerp(a[i], a[i + 1], f), n0 = v => fmt(v, 0);
  CELLS.head.textContent = `At your car: ${n0(d)} m, ${s.ms} ${s.name}`;
  const set = (k, html) => { if (CELLS[k].innerHTML !== html) CELLS[k].innerHTML = html; };
  set("youspeed", `${n0(at(TR.speed.you))} <small>pred.</small> &middot; ` +
    `${n0(lerp(TR.speed.rec_start[i], TR.speed.rec_end[i], f))} <small>rec.</small>`);
  set("optspeed", `${n0(at(TR.speed.opt))} <small>pred.</small>`);
  set("fastspeed", "-"); set("fastgain", "-"); set("yougain", "-");
  for (const [k, src] of [["brake", TR.brake], ["throttle", TR.throttle], ["steer", TR.steer]]) {
    set("you" + k, `${fmt(src.rec[i], 1)} <small>rec. avg</small>`);
    set("opt" + k, `${fmt(src.opt[i], 1)} <small>target</small>`);
    set("fast" + k, fmt(src.fast[i], 1));
  }
  const g = at(TR.gain);
  set("optgain", `<b>${g >= 0 ? "+" : ""}${fmt(g, 2)} s</b>`);
}
function bindTraces() {
  let down = false;
  const seek = e => {                  // put your car at the clicked distance, paused
    const d = clamp(dOf(e.clientX - tc.getBoundingClientRect().left), 0, L - 1e-3);
    S.playing = false; S.t = tAtDist("you", d); selectMs(sectorAt(d).ms);
  };
  tc.addEventListener("pointerdown", e => { down = true; tc.setPointerCapture(e.pointerId);
    $("app").focus(); seek(e); });
  tc.addEventListener("pointermove", e => { if (down) seek(e); });
  tc.addEventListener("pointerup", () => { down = false; });
}
