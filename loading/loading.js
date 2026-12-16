// Streamlit mounts a fresh copy on every draw(), so all animation state lives here, per run.
const S = { run: undefined };
const HOLD = 7000;
const FADE = 0.3;
const COLORS = ['ink', 'graphite', 'slate', 'fill', 'hairline', 'hairline-strong', 'coupled', 'independent'];
const STEPS = ['Data preprocessing', 'Performance stratification', 'Feature selection', 'Surrogate model', 'Fitness functions', 'Genetic algorithm'];
const reduce = matchMedia('(prefers-reduced-motion: reduce)');

const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const ease = (t) => (reduce.matches ? 1 : 1 - (1 - clamp(t)) ** 3);
const jit = (i) => { const s = Math.sin(i * 12.9898 + 1) * 43758.5453; return (s - Math.floor(s)) * 2 - 1; };
const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const sec = (v) => `${v.toFixed(3)} s`;
const chunk = (d) => (d.facts.grid.seconds - (d.grid.at(-4) ?? 0)) / Math.min(3, d.facts.grid.done);
const DASH = { coupled: [8, 4], independent: [2, 3] };

function reset(run) {
  Object.assign(S, { run, tick: -1, data: null, at: 0, clock: 0, scene: null, prev: null, newest: undefined, since: 0, seen: new Map(), dom: null });
}

function available(d) {
  const list = [];
  if (d.laps?.time.length) list.push('prep');
  if (d.laps?.time.length && d.tiers) list.push('clusters');
  if (d.kpis) list.push('features');
  if (d.ga.length) list.push('ga');
  return list;
}

function pick(now) {
  const list = available(S.data);
  const newest = list.at(-1) || null;
  if (reduce.matches) {
    S.scene = newest;
    S.prev = null;
    return;
  }
  let next = S.scene;
  if (newest !== S.newest) next = newest;
  else if (S.scene !== 'ga' && now - S.since >= HOLD) next = list[(list.indexOf(S.scene) + 1) % list.length] || null;
  S.newest = newest;
  if (next !== S.scene) Object.assign(S, { prev: S.scene, scene: next, since: now });
}

function since(now) {
  return (now - S.at) / 1000;
}

function elapsed(now) {
  S.clock = Math.max(S.clock, S.data.elapsed + since(now));
  return S.clock;
}

function gridText(d, now) {
  const g = d.facts.grid;
  if (!g) return '';
  if (g.done >= g.total) return `grid search ${g.total} of ${g.total} done, fitting the model`;
  const left = chunk(d) * (g.total - g.done) - since(now);
  return `grid search ${g.done} of ${g.total} done, ${left > 60 ? `about ${Math.round(left / 60)} min left` : 'under a minute left'} (estimate)`;
}

function headline(d, now) {
  if (!d.step) return 'Starting main.py';
  const live = { 4: gridText(d, now), 6: d.ga_total ? `run ${d.ga.length} of ${d.ga_total}` : '' }[d.step];
  return `Step ${d.step}: ${STEPS[d.step - 1]}${live ? `, ${live}` : ''}`;
}

function texts(d) {
  const f = d.facts;
  const prep = () => {
    const out = [];
    if (f.laps) out.push(['Laps kept', `${f.laps.after} of ${f.laps.before}`], ['Removed as |z| > 3 outliers', `${f.laps.z}`]);
    if (f.split) out.push(['Train', `${f.split.train_drivers} drivers, ${f.split.train_laps} laps`],
      ['Test', `${f.split.test_drivers} drivers, ${f.split.test_laps} laps`]);
    return out;
  };
  switch (S.scene) {
    case 'prep':
      return [`Recap of step 1, preprocessing: ${f.laps ? `${f.laps.after} of ${f.laps.before} laps kept, ` : ''}split by driver`, prep()];
    case 'clusters':
      return [`Recap of step 2, K-means: lap times in k = ${d.tiers.length} clusters, Fast cluster highlighted`,
        d.tiers.slice(0, 4).map((t) => [t.tier, `${t.laps} laps, up to ${sec(t.max)}`])];
    case 'features': {
      const k = d.kpis.rows.filter((r) => r.selected).length;
      return [`Recap of step 3, feature selection: top ${k} of ${d.kpis.candidates} KPIs kept`, [
        ['Passed Pearson filter', `${d.kpis.passed} of ${d.kpis.candidates}`], ['Kept', `K = ${k}`],
        ['Top KPI', d.kpis.rows[0]?.kpi || 'none'], ['Microsectors', `${d.kpis.ms.length}`]]];
    }
    case 'ga': {
      const of = (v) => d.ga.filter((p) => p.variant === v).map((p) => p.time);
      const med = (v) => (of(v).length ? sec(median(of(v))) : 'waiting');
      return ['Chained lap time per seed, coupled and independent fitness', [
        ['GA runs', `${d.ga.length} of ${d.ga_total}`], ['Median so far, coupled', med('coupled')],
        ['Median so far, independent', med('independent')], ['Model error ε', f.epsilon ? sec(f.epsilon.s) : 'n/a']]];
    }
    default:
      return ['', prep()];
  }
}

function set(el, value) {
  if (el.textContent !== value) el.textContent = value;
}

function text(c, s, x, y, color, align = 'left', weight = 400) {
  c.fillStyle = color;
  c.textAlign = align;
  c.font = `${weight} 11px ${S.font}`;
  c.fillText(s, x, y);
}

function lapScale(d, w) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of d.laps.time) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  lo = Math.floor(lo / 5) * 5;
  hi = Math.max(Math.ceil(hi / 5) * 5, lo + 5);
  const x = (v) => 20 + ((v - lo) / (hi - lo)) * (w - 40);
  return { lo, hi, x, at: (v) => (v - lo) / (hi - lo) };
}

function lapAxis(c, col, sc, w, y) {
  c.fillStyle = col.hairline;
  c.fillRect(0, y, w, 1);
  const step = (sc.hi - sc.lo) / 5 > w / 70 ? 10 : 5;
  for (let v = sc.lo; v <= sc.hi; v += step) text(c, `${v} s`, sc.x(v), y + 14, col.slate, 'center');
}

function splitY(d, i, h, t) {
  const mid = (h - 22) / 2;
  const band = h * 0.12;
  const row = d.laps.train[i] ? mid - h * 0.19 : mid + h * 0.19;
  const s = ease((t - 1.4) / 1.0);
  return mid + jit(i) * band + (row + jit(i) * band * 0.45 - mid - jit(i) * band) * s;
}

function drawPrep(c, col, d, t, w, h, alpha) {
  const sc = lapScale(d, w);
  lapAxis(c, col, sc, w, h - 22);
  d.laps.time.forEach((v, i) => {
    const a = ease((t - 0.8 * sc.at(v)) / 0.4);
    if (a <= 0) return;
    c.globalAlpha = alpha * a;
    c.fillStyle = d.laps.train[i] ? col.graphite : col.slate;
    c.beginPath();
    c.arc(sc.x(v), splitY(d, i, h, t), 2.5, 0, 7);
    c.fill();
  });
  c.globalAlpha = alpha * ease((t - 1.8) / 0.5);
  const mid = (h - 22) / 2;
  text(c, 'train', 0, mid - h * 0.19 - h * 0.06 - 8, col.graphite);
  text(c, 'test', 0, mid + h * 0.19 - h * 0.06 - 8, col.graphite);
  c.globalAlpha = alpha;
}

function drawClusters(c, col, d, t, w, h, alpha) {
  const sc = lapScale(d, w);
  const tiers = [...d.tiers].sort((a, b) => a.min - b.min);
  const fast = d.tiers[0];
  const mid = (h - 22) / 2;
  const top = 34;
  const merge = ease(t / 1.0);
  const sweep = 8 + clamp((t - 1.2) / 1.2) * (w - 16) + (reduce.matches ? w : 0);
  c.globalAlpha = alpha * ease((t - 1.2) / 0.6);
  c.fillStyle = col.fill;
  c.fillRect(sc.x(fast.min) - 4, top - 6, sc.x(fast.max) - sc.x(fast.min) + 8, h - 22 - top + 6);
  tiers.slice(1).forEach((tier, i) => {
    const bx = Math.round(sc.x((tiers[i].max + tier.min) / 2));
    const len = (h - 22 - top) * ease((t - 1.2 - 0.3 * i) / 0.5);
    c.globalAlpha = alpha;
    c.fillStyle = col.slate;
    c.fillRect(bx, h - 22 - len, 1, len);
  });
  const tierOf = (v) => tiers.find((tier) => v <= tier.max) || tiers.at(-1);
  const slow = tiers.at(-1);
  d.laps.time.forEach((v, i) => {
    const x = sc.x(v);
    const y0 = splitY(d, i, h, 99);
    const y1 = mid + 12 + jit(i) * h * 0.2;
    const tier = x <= sweep ? tierOf(v) : null;
    c.globalAlpha = alpha;
    c.beginPath();
    if (tier === slow && tier !== fast) {
      c.strokeStyle = col.slate;
      c.lineWidth = 1.2;
      c.arc(x, y0 + (y1 - y0) * merge, 1.9, 0, 7);
      c.stroke();
      return;
    }
    c.fillStyle = tier === fast ? col.ink : col.slate;
    c.arc(x, y0 + (y1 - y0) * merge, 2.5, 0, 7);
    c.fill();
  });
  c.globalAlpha = alpha * ease((t - 2.2) / 0.5);
  tiers.forEach((tier) => {
    const cx = (sc.x(tier.min) + sc.x(tier.max)) / 2;
    const room = sc.x(tier.max) - sc.x(tier.min);
    if (room < 28) return;
    text(c, tier.tier, cx, 12, tier === fast ? col.ink : col.graphite, 'center', 600);
    if (room > 56) text(c, `${tier.laps} laps`, cx, 26, col.slate, 'center');
  });
  c.globalAlpha = alpha;
  lapAxis(c, col, sc, w, h - 22);
}

function drawFeatures(c, col, d, t, w, h, alpha) {
  const rows = d.kpis.rows;
  const k = rows.filter((r) => r.selected).length;
  const rh = Math.min(14, (h - 30) / rows.length);
  const y = (i) => 24 + rh * i + rh / 2;
  c.font = `400 11px ${S.font}`;
  const lw = Math.max(...rows.map((r) => c.measureText(r.kpi).width)) + 12;
  const heat = w >= 560 && d.kpis.importance.length;
  const bw = heat ? w * 0.3 : w - lw - 8;
  const max = Math.max(...rows.map((r) => r.importance || 0)) || 1;
  const cut = ease((t - 1.6) / 0.4);
  text(c, 'overall importance', lw, 10, col.slate);
  rows.forEach((r, i) => {
    text(c, r.kpi, 0, y(i) + 4, r.selected ? col.ink : col.slate);
    if (r.importance === null) {
      text(c, 'failed Pearson filter', lw, y(i) + 4, col.slate);
      return;
    }
    const len = Math.round(bw * (r.importance / max) * ease((t - 0.04 * i) / 0.5));
    if (len < 1) return;
    const [bx, by] = [Math.round(lw), Math.round(y(i) - 3.5)];
    c.strokeStyle = col.slate;
    c.lineWidth = 1;
    c.strokeRect(bx + 0.5, by + 0.5, len - 1, 6);
    c.globalAlpha = alpha * (r.selected ? 1 : 1 - cut);
    c.fillStyle = col.ink;
    c.fillRect(bx, by, len, 7);
    c.globalAlpha = alpha;
  });
  c.globalAlpha = alpha * cut;
  c.fillStyle = col.slate;
  for (let x = 0; x < lw + bw; x += 6) c.fillRect(x, y(k) - rh / 2, 3, 1);
  text(c, `K = ${k}`, lw + bw, y(k) - rh / 2 - 3, col.slate, 'right');
  c.globalAlpha = alpha;
  if (!heat) return;
  const hx = lw + bw + 24;
  const ms = d.kpis.ms;
  const cw = (w - hx) / ms.length;
  const vmax = Math.max(...d.kpis.importance.flat()) || 1;
  text(c, 'importance per microsector', hx, 10, col.slate);
  ms.forEach((m, j) => {
    const a = ease((t - 2.0 - 0.05 * j) / 0.4);
    d.kpis.importance.forEach((row, i) => {
      c.globalAlpha = alpha * a * clamp(row[j] / vmax, 0.04, 1);
      c.fillStyle = col.ink;
      c.fillRect(hx + j * cw + 1, y(i) - rh / 2 + 1, cw - 2, rh - 2);
    });
    c.globalAlpha = alpha * a;
    if (cw >= 16 || j % 2 === 0) text(c, `${m}`, hx + j * cw + cw / 2, y(k - 1) + rh / 2 + 13, col.slate, 'center');
  });
  c.globalAlpha = alpha;
}

function drawGa(c, col, d, now, w, h, alpha) {
  const L = 64;
  const wide = w >= 480;
  const R = wide ? w - 128 : w - 8;
  const top = 30;
  const bot = h - 22;
  const times = d.ga.map((p) => p.time);
  const lo = Math.min(...times);
  const hi = Math.max(...times);
  const pad = Math.max(0.25, (hi - lo) * 0.15);
  const target = [lo - pad, hi + pad];
  if (!S.dom || reduce.matches) S.dom = target;
  else S.dom = S.dom.map((v, i) => v + (target[i] - v) * 0.08);
  if (Math.abs(S.dom[0] - target[0]) + Math.abs(S.dom[1] - target[1]) > 0.001) S.moving = true;
  const [y0, y1] = S.dom;
  const seeds = Math.max(d.ga_total / 2, ...d.ga.map((p) => p.seed));
  const x = (s) => L + ((s - 0.5) / seeds) * (R - L);
  const y = (v) => bot - ((v - y0) / (y1 - y0)) * (bot - top);
  const step = y1 - y0 > 4 ? 1 : 0.5;
  for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) {
    c.fillStyle = col.hairline;
    c.fillRect(L, Math.round(y(v)), R - L, 1);
    text(c, sec(v), L - 8, y(v) + 4, col.slate, 'right');
  }
  const every = Math.ceil(seeds / Math.max(2, Math.floor((R - L) / 48)));
  for (let s = 1; s <= seeds; s += every) text(c, `${s}`, x(s), bot + 14, col.slate, 'center');
  text(c, 'seed', L - 8, bot + 14, col.slate, 'right');
  let fresh = 0;
  const pop = (p) => {
    const key = `${p.variant} ${p.seed}`;
    if (!S.seen.has(key)) S.seen.set(key, now + 60 * fresh++);
    const grow = reduce.matches ? 1 : ease((now - S.seen.get(key)) / 400);
    if (grow < 1) S.moving = true;
    return grow;
  };
  const bySeed = {};
  d.ga.forEach((p) => { (bySeed[p.seed] ||= {})[p.variant] = p.time; });
  c.fillStyle = col['hairline-strong'];
  Object.entries(bySeed).forEach(([s, v]) => {
    if (v.coupled === undefined || v.independent === undefined) return;
    const [a, b] = [y(v.coupled), y(v.independent)].sort((m, n) => m - n);
    if (b - a > 7) c.fillRect(Math.round(x(+s)), a + 3.5, 1, b - a - 7);
  });
  d.ga.forEach((p) => {
    const r = 3.5 * pop(p);
    if (r > 0) mark(c, col, p.variant, x(p.seed), y(p.time), r);
  });
  const meds = ['coupled', 'independent'].map((v) => {
    const own = d.ga.filter((p) => p.variant === v).map((p) => p.time);
    return own.length ? { v, m: median(own), ly: y(median(own)) } : null;
  }).filter(Boolean);
  if (meds.length === 2 && Math.abs(meds[0].ly - meds[1].ly) < 14) {
    const [hiM, loM] = [...meds].sort((a, b) => a.ly - b.ly);
    const mid = (hiM.ly + loM.ly) / 2;
    hiM.ly = mid - 7;
    loM.ly = mid + 7;
  }
  meds.forEach(({ v, m, ly }) => {
    dash(c, col[v], DASH[v], L, R, Math.round(y(m)) + 0.5);
    if (wide) text(c, `median ${sec(m)}`, R + 8, ly + 4, col[v]);
  });
  [['coupled', L], ['independent', L + 104]].forEach(([v, lx]) => {
    mark(c, col, v, lx + 4, 9, 3.5);
    dash(c, col[v], DASH[v], lx + 12, lx + 30, 9.5);
    text(c, v, lx + 36, 13, col.graphite);
  });
  c.globalAlpha = alpha;
}

function mark(c, col, v, x, y, r) {
  c.beginPath();
  if (v === 'independent') {
    c.strokeStyle = col[v];
    c.lineWidth = 1.5;
    c.arc(x, y, Math.max(r - 0.75, 0), 0, 7);
    c.stroke();
    return;
  }
  c.fillStyle = col[v] || col.slate;
  c.arc(x, y, r, 0, 7);
  c.fill();
}

function dash(c, color, pattern, x0, x1, y) {
  c.strokeStyle = color;
  c.lineWidth = 1;
  c.setLineDash(pattern);
  c.beginPath();
  c.moveTo(x0, y);
  c.lineTo(x1, y);
  c.stroke();
  c.setLineDash([]);
}

function drawStrip(c, col, d, now, w, y) {
  const g = d.facts.grid;
  text(c, g ? 'Grid search' : 'Training the surrogate model', 0, y + 12, col.graphite);
  if (!g) return;
  const gap = 3;
  const cw = (w - gap * (g.total - 1)) / g.total;
  for (let i = 0; i < g.total; i++) {
    const cx = i * (cw + gap);
    if (i < g.done) {
      c.fillStyle = col.ink;
      c.fillRect(cx, y + 22, cw, 6);
    } else {
      c.strokeStyle = col.slate;
      c.lineWidth = 1;
      c.strokeRect(Math.round(cx) + 0.5, y + 22.5, Math.round(cw) - 1, 5);
    }
    if (i === g.done) {
      c.fillStyle = col.slate;
      c.fillRect(cx, y + 22, cw * clamp(since(now) / chunk(d), 0, 0.95), 6);
    }
  }
}

function frame(ui, now) {
  const d = S.data;
  pick(now);
  S.moving = false;
  const { canvas: cv, c, col } = ui;
  const w = cv.clientWidth;
  const h = cv.clientHeight;
  const r = devicePixelRatio || 1;
  if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) {
    cv.width = Math.round(w * r);
    cv.height = Math.round(h * r);
  }
  c.setTransform(r, 0, 0, r, 0, 0);
  c.clearRect(0, 0, w, h);
  const strip = d.step === 4 && S.scene !== 'ga';
  const sh = strip ? h - 40 : h;
  const t = (now - S.since) / 1000;
  const draw = (scene, st, alpha) => {
    c.globalAlpha = alpha;
    if (scene === 'prep') drawPrep(c, col, d, st, w, sh, alpha);
    if (scene === 'clusters') drawClusters(c, col, d, st, w, sh, alpha);
    if (scene === 'features') drawFeatures(c, col, d, st, w, sh, alpha);
    if (scene === 'ga') drawGa(c, col, d, now, w, sh, alpha);
  };
  const idle = d.step ? 'Reading the data' : 'Starting main.py';
  if (!S.scene) text(c, idle, w / 2, sh / 2, col.slate, 'center');
  else if (S.prev && t < FADE && !reduce.matches && available(d).includes(S.prev)) {
    draw(S.prev, 99, 1 - t / FADE);
    draw(S.scene, t, t / FADE);
  } else draw(S.scene, reduce.matches ? 99 : t, 1);
  c.globalAlpha = 1;
  if (strip) drawStrip(c, col, d, now, w, h - 32);
  const [caption, facts] = texts(d);
  const g = d.facts.grid;
  const label = (caption || idle) + (!strip ? '' : g ? `, and grid search settings, ${g.done} of ${g.total} done` : ', and surrogate model training');
  set(ui.title, headline(d, now));
  set(ui.recap, caption);
  if (cv.getAttribute('aria-label') !== label) cv.setAttribute('aria-label', label);
  set(ui.clock, `${mmss(elapsed(now))} elapsed`);
  set(ui.status, d.status);
  const key = JSON.stringify(facts);
  if (ui.factsKey !== key) {
    ui.factsKey = key;
    ui.facts.replaceChildren(...facts.map(([k, v]) => {
      const box = document.createElement('div');
      const dt = document.createElement('dt');
      const dd = document.createElement('dd');
      dt.textContent = k;
      dd.textContent = v;
      dd.title = v;
      box.append(dt, dd);
      return box;
    }));
  }
  return !reduce.matches && ((S.scene && t < 3.5) || S.moving);
}

function uiOf(root) {
  if (root.lsUi) return root.lsUi;
  const style = getComputedStyle(root);
  if (!style.getPropertyValue('--ls-ink')) return null;
  S.font = style.getPropertyValue('--ls-font').trim();
  const canvas = root.querySelector('canvas');
  root.lsUi = {
    canvas, c: canvas.getContext('2d'),
    col: Object.fromEntries(COLORS.map((k) => [k, style.getPropertyValue(`--ls-${k}`).trim()])),
    title: root.querySelector('.ls-title'), recap: root.querySelector('.ls-recap'), clock: root.querySelector('.ls-clock'),
    facts: root.querySelector('.ls-facts'), status: root.querySelector('.ls-status'),
  };
  return root.lsUi;
}

// The new copy is painted from the last data before the browser renders it, so a remount never shows a blank frame.
const watch = new MutationObserver(() => {
  if (!S.data) return;
  for (const root of document.querySelectorAll('.ls')) if (!root.lsUi && uiOf(root)) frame(root.lsUi, performance.now());
});

export default function ({ data, parentElement }) {
  if (!parentElement.isConnected) return () => {};
  if (data.run !== S.run) reset(data.run);
  if (data.tick > S.tick) {
    if (data.elapsed !== S.data?.elapsed) S.at = performance.now();
    Object.assign(S, { data, tick: data.tick });
  }
  watch.disconnect();
  watch.observe(parentElement.closest('[data-testid="stVerticalBlock"]') || document.body, { childList: true, subtree: true });
  const root = parentElement.querySelector('.ls');
  let raf = 0;
  let timer = 0;
  const loop = (now) => {
    if (!root.isConnected) return;
    const ui = uiOf(root);
    if (ui && !frame(ui, now)) timer = setTimeout(() => loop(performance.now()), 1005 - (elapsed(now) % 1) * 1000);
    else raf = requestAnimationFrame(loop);
  };
  loop(performance.now());
  return () => {
    cancelAnimationFrame(raf);
    clearTimeout(timer);
    setTimeout(() => { if (!document.querySelector('.ls')) watch.disconnect(); }, 1000);
  };
}
