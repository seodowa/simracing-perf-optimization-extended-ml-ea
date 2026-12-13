// ---- state, persistence, legend, "Where to gain time", "What to change", main loop.
const HOLD = 1.0, KEY = "kaow-workspace:" + P.store_key;
const BAR_ROWS = [];
function warn(msg) { const e = $("warn"); e.style.display = "block"; e.textContent += msg + "\n"; }
window.onerror = (m, src, line) => { fail("JS error: " + m + " (line " + line + ")"); };
window.onunhandledrejection = ev => fail("Unhandled promise rejection: " + ev.reason);

function openStore() {                 // sessionStorage can be blocked by the browser
  try {
    sessionStorage.setItem(KEY + ":probe", "1"); sessionStorage.removeItem(KEY + ":probe");
    return sessionStorage;
  } catch (e) { warn("Playback state is not kept across reloads: " + e.message); return null; }
}
function loadState(store) {            // URL hash > sessionStorage (this run) > defaults
  const hash = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  let st = {}, raw = store && store.getItem(KEY);
  if (raw) {
    try { st = JSON.parse(raw); } catch (e) {
      warn("Saved player state was unreadable and was reset: " + e.message); store.removeItem(KEY);
    }
  }
  const pick = (k, d) => hash[k] !== undefined ? hash[k] : (st[k] !== undefined ? st[k] : d);
  const cam = pick("camera", "whole"), sel = +pick("ms", P.default_ms);
  if (![...CAMS, "free"].includes(cam) || (cam === "free" && !st.free)) throw new Error("bad camera: " + cam);
  if (!(sel >= 1 && sel <= P.sectors.length)) throw new Error("bad microsector: " + sel);
  const playing = hash.paused !== undefined ? hash.paused !== "1" : (st.playing !== undefined ? st.playing : true);
  return { t: +pick("t", 0), playing, speed: +pick("speed", 1), cam, zoom: +pick("zoom", 4),
    free: st.free || null, sel, W: 0, H: 0, dpr: 1,
    zoomGiven: hash.zoom !== undefined || st.zoom !== undefined };
}
function saveState(store) {
  if (!store) return;
  store.setItem(KEY, JSON.stringify({ t: S.t, playing: S.playing, speed: S.speed, cam: S.cam,
    zoom: S.zoom, free: S.free, sel: S.sel }));
}

function selectMs(ms, explicit) {      // single place that changes the selected microsector
  if (explicit) {                      // a click on a bar or the map also frames the sector
    S.sel = ms; setCam("selected", true); showSelection(); return;
  }
  if (ms === S.sel) return;            // seeking on the traces keeps the camera
  S.sel = ms;
  if (S.cam === "selected") S.zoom = clampZ(fit(selBox(), 25).s);
  showSelection();
}
function showSelection() {
  for (const r of BAR_ROWS) r.el.classList.toggle("sel", r.ms === S.sel);
  const s = sector(S.sel), b = s.brake, tail = "estimated; brake length unit inferred ≈ m";
  $("it").textContent = `What to change in ${s.ms} ${s.name}`;
  let text = `Predicted gain ${s.gain >= 0 ? "+" : ""}${fmt(s.gain, 2)} s` +
    (s.within_error ? " (within model error). " : ". ");
  text += `Brake zone: yours ≈ ${fmt(b.you, 0)} m, suggested ≈ ${fmt(b.sug, 0)} m`;
  if (b.on_end && b.you !== b.sug)
    text += `: start braking ≈ ${fmt(Math.abs(b.you - b.sug), 0)} m ${b.sug < b.you ? "later" : "earlier"}`;
  $("brk").textContent = text + ` (${tail}).`;
  $("lin").textContent = s.line ? s.line.advice + " (estimated from the apex radius; the line is not measured)." : "";
  const body = $("tbl").tBodies[0]; body.textContent = "";
  const num = v => String(Number(v.toFixed(2)));
  for (const r of s.inputs) {
    const tr = body.insertRow();
    [[r.kpi], [r.unit], [num(r.you), "n"], [num(r.opt), "n"], [num(r.fast), "n"],
     [(r.diff > 0 ? "+" : "") + num(r.diff), "n"], [r.text, "ins"]].forEach(([v, c]) => {
      const td = tr.insertCell(); td.textContent = v; if (c) td.className = c;
    });
  }
}
function buildBars() {
  $("gh").textContent = "Predicted gain per microsector, largest first. Grey = within the model's " +
    `error for that microsector (lap-time error ε = ${fmt(P.epsilon, 3)} s). Click to select.`;
  const rows = P.sectors.slice().sort((a, b) => b.gain - a.gain);
  for (const s of rows) {
    const el = document.createElement("div"), mk = document.createElement("span");
    el.className = "row"; el.onclick = () => selectMs(s.ms, true);
    const parts = ["lab", "trk", "val"].map(c => { const d = document.createElement("span"); d.className = c; return d; });
    parts[0].textContent = `${s.ms} ${s.name}`;
    const bar = document.createElement("div"); bar.className = "bar";
    bar.style.width = Math.max(s.gain / P.max_gain * 100, 1) + "%";
    bar.style.background = s.within_error ? "#D4D4D8" : s.color; parts[1].appendChild(bar);
    parts[2].textContent = `+${fmt(s.gain, 2)} s`;
    if (s.within_error) { const m = document.createElement("small");
      m.textContent = " within model error"; parts[2].appendChild(m); }
    mk.className = "mk";
    const dots = ["you", "opt"].map(k => { const i = document.createElement("i");
      i.style.background = P.colors[k]; i.style.display = "none";
      i.title = (k === "you" ? "Your car" : "Optimized car") + " is in this microsector"; mk.appendChild(i); return i; });
    el.append(...parts, mk); $("bars").appendChild(el);
    BAR_ROWS.push({ ms: s.ms, el, dots });
  }
}
let liveKey = "";
function updateLive() {                // mark where each car is right now
  const t = tcl(), a = sectorAt(dAt("you", t)).ms, b = sectorAt(dAt("opt", t)).ms, k = a + "," + b;
  if (k === liveKey) return;
  liveKey = k;
  for (const r of BAR_ROWS) { r.dots[0].style.display = r.ms === a ? "" : "none";
    r.dots[1].style.display = r.ms === b ? "" : "none"; }
}
function buildLegend() {
  const sw = c => `<i class="sw" style="background:${c}"></i>`;
  const dot = c => `<i class="dot" style="background:${c}"></i>`;
  const chip = h => `<span class="chip">${h}</span>`;
  const by = P.sectors.slice().sort((a, b) => a.gain - b.gain), lo = by[0], hi = by[by.length - 1];
  $("leg").innerHTML = [
    sw(P.colors.you) + "You", sw(P.colors.opt) + "Optimized",
    '<i class="bd"></i>Recorded min-max', '<i class="dsh"></i>Fast-driver median',
    `Gain (predicted): ${fmt(lo.gain, 2)} s <i class="sw" style="width:48px;height:6px;` +
      `background:linear-gradient(90deg,${lo.color},${hi.color})"></i> ${fmt(hi.gain, 2)} s`,
    '<i class="rl"></i>Theoretical line (minimum curvature, not driven)',
    `<i class="sl" style="background:${P.colors.you}"></i>Your line (estimated from apex radius)`,
    `<i class="sl" style="background:${P.colors.opt}"></i>Fast drivers' line (estimated)`,
    sw(P.colors.you) + "Estimated brake zone: yours (outer left lane)",
    sw(P.colors.opt) + "Suggested (outer right lane)",
    dot(P.colors.you) + dot(P.colors.opt) + "Cars (estimated positions: you on your estimated line, optimized on the fast drivers' line)",
    `Lap times (predicted): you ${fmt(P.laps.you.time, 3)} s, optimized ${fmt(P.laps.opt.time, 3)} s`,
  ].map(chip).join("");
}
function bindTransport() {
  const pause = () => { S.playing = false; };
  const step = d => { pause(); S.t = clamp(tcl() + d, 0, TMAX); };
  $("play").onclick = () => { S.playing = !S.playing; if (S.t >= TMAX) S.t = 0; };
  bindSeg("speed", v => { S.speed = +v; });
  $("bk").onclick = () => step(-0.1); $("fw").onclick = () => step(0.1);
  $("scrub").max = TMAX; $("scrub").oninput = e => { pause(); S.t = +e.target.value; };
  document.addEventListener("keydown", e => {
    const big = e.shiftKey ? 1 : 0.1;
    if (e.key === " ") $("play").click(); else if (e.key === "ArrowLeft") step(-big);
    else if (e.key === "ArrowRight") step(big); else return;
    e.preventDefault();
  });
}
function start() {
  const store = openStore();
  S = loadState(store);
  buildLegend(); buildBars(); buildReadout(); buildCur(); bindTransport(); bindMap(); bindTraces();
  new ResizeObserver(() => { resizeMap(); resizeTraces(); }).observe($("app"));
  resizeMap(); resizeTraces(); setCam(S.cam, !S.zoomGiven); showSelection();
  setInterval(() => saveState(store), 500);
  window.addEventListener("pagehide", () => saveState(store));
  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.25); last = now;
    if (S.playing) { S.t += dt * S.speed; if (S.t > TMAX + HOLD) S.t = 0; }
    try {
      drawMap(); drawTraces(); drawCorner(); readoutMap(); readoutTraces(); updateLive();
      $("scrub").value = tcl(); fillRange($("scrub")); syncSeg("speed", S.speed);
      $("tt").textContent = `t = ${fmt(tcl(), 2)} s`;
      $("play").dataset.p = S.playing ? "1" : "0";
      $("play").setAttribute("aria-label", S.playing ? "Pause" : "Play");
    } catch (e) { fail("Draw failed: " + e.stack); return; }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
try { start(); } catch (e) { fail("Startup failed: " + e.stack); }
