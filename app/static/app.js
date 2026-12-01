/* Isolate front end. The server does all measuring; this file draws, animates and collects corrections. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (x, d = 1) => (x == null || Number.isNaN(x)) ? '–' : Number(x).toFixed(d);
const pct = x => x == null ? '–' : `${Math.round(x * 100)}%`;
function svg(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.appendChild(e); return e; }

let toastT;
function toast(msg, ms = 3200) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), ms); }

const Admin = { get() { try { return sessionStorage.getItem('isolateAdmin') || ''; } catch { return ''; } },
  set(v) { try { sessionStorage.setItem('isolateAdmin', v); } catch {} } };
/* '' = this page is served by the Isolate server itself. On GitHub Pages, static/config.js (written by the Pages workflow)
   points it at the hosted server, e.g. 'https://isolate.example.edu'. */
const API = String(window.ISOLATE_API || '').replace(/\/+$/, '');
async function api(path, opts = {}, raw = false) {
  let r;
  const headers = { ...(opts.headers || {}) }; const k = Admin.get(); if (k) headers['X-Admin-Token'] = k;
  try { r = await fetch(API + path, { ...opts, headers }); }
  catch { throw new Error(API ? 'Cannot reach the Isolate server. It may be restarting; try again in a minute.' : 'Cannot reach the Isolate server. Check that the app window is still running.'); }
  if (!r.ok) { let m = `${r.status}`; try { const j = await r.json(); m = j.detail || m; } catch {} throw new Error(m); }
  return raw ? r : r.json();
}
const postJSON = (p, body) => api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

/* ------------------------------------------------------------ state */
const BUILD = '2026-11-25.5';                 // must match BUILD in server.py
const S = { queue: [], cur: -1, meta: null, edit: null, showMarks: true, busy: false };
const ABX_NAMES = {};

async function loadMeta() {
  try { S.meta = await api('/api/meta'); (S.meta.antibiotics || []).forEach(a => ABX_NAMES[a.code] = a.name); } catch (e) { toast(e.message); }
  if (S.meta && (!S.meta.models.colony || !S.meta.models.zones)) toast('A trained model file is missing. Run the training steps in README.md first.', 7000);
  if (S.meta && S.meta.build !== BUILD) {      // page files are new but the running server is an old copy
    const b = document.createElement('div'); b.className = 'stalebar'; b.setAttribute('role', 'alert');
    b.textContent = 'An old copy of the Isolate server is still running, so some fixes are not active. Close every Isolate window, then double-click START_APP.bat again.';
    document.body.prepend(b);
  }
}

/* ------------------------------------------------------------ home: demo dish (one orchestrated moment) */
function drawDemo() {
  const g = $('#demo'); g.innerHTML = '';
  const defs = svg('defs', {}, g);
  const rg = svg('radialGradient', { id: 'agar', cx: '50%', cy: '45%', r: '60%' }, defs);
  svg('stop', { offset: '0%', 'stop-color': '#FBF4E6' }, rg); svg('stop', { offset: '100%', 'stop-color': '#EBDDBF' }, rg);
  svg('circle', { cx: 200, cy: 200, r: 182, fill: '#fff', stroke: '#C7D0D6', 'stroke-width': 1.5 }, g);
  svg('circle', { cx: 200, cy: 200, r: 172, fill: 'url(#agar)' }, g);
  // seeded scatter so the demo is the same every time
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const cols = svg('g', {}, g);
  const n = 64;
  for (let i = 0; i < n; i++) {
    const a = Math.PI * (0.55 + rnd() * 0.9), rr = 20 + Math.sqrt(rnd()) * 140;
    const x = 200 + rr * Math.cos(a), y = 200 + rr * Math.sin(a) * 1;
    const c = svg('circle', { cx: x, cy: y, r: 2.2 + rnd() * 3.4, fill: '#C9892B', opacity: .9 }, cols);
    const ang = (Math.atan2(y - 200, x - 200) * 180 / Math.PI + 450) % 360;
    c.style.animation = reduceMotion ? 'none' : `pop .5s ${0.3 + ang / 360 * 1.6}s cubic-bezier(.2,.7,.2,1) both`;
    c.style.transformBox = 'fill-box'; c.style.transformOrigin = 'center';
  }
  const disks = [[262, 128, 46], [300, 230, 62], [240, 300, 30]];
  disks.forEach(([x, y, r], i) => {
    const z = svg('g', {}, g);
    svg('circle', { cx: x, cy: y, r, fill: 'rgba(30,127,122,.10)', stroke: '#1E7F7A', 'stroke-width': 1.6 }, z);
    z.style.transformBox = 'fill-box'; z.style.transformOrigin = 'center';
    z.style.animation = reduceMotion ? 'none' : `diffuse 1.4s ${1.9 + i * .18}s cubic-bezier(.2,.7,.2,1) both`;
    svg('circle', { cx: x, cy: y, r: 9, fill: '#fff', stroke: '#C7D0D6' }, g);
  });
  const sw = svg('line', { x1: 200, y1: 200, x2: 200, y2: 28, stroke: '#4B3A8F', 'stroke-width': 1.6, opacity: 0 }, g);
  if (!reduceMotion) sw.animate([{ transform: 'rotate(0deg)', opacity: .9 }, { transform: 'rotate(360deg)', opacity: .9 }, { opacity: 0 }],
    { duration: 2000, delay: 300, easing: 'cubic-bezier(.4,0,.2,1)', fill: 'forwards' });
  sw.style.transformOrigin = '200px 200px';
}

/* ------------------------------------------------------------ queue */
function opts() {
  return { mode: $('input[name=mode]:checked').value, dilution: $('#dilution').value.trim(), volume: $('#volume').value.trim(), plate_mm: $('#plateMm').value.trim() };
}
function addFiles(files) {
  const imgs = [...files].filter(f => f.type.startsWith('image/') || /\.(jpe?g|png|bmp|tiff?|webp|heic)$/i.test(f.name));
  if (!imgs.length) { toast('Those files are not images. Use JPG or PNG photos of the plate.'); return; }
  const o = opts();
  for (const f of imgs) S.queue.push({ key: crypto.randomUUID?.() || String(Math.random()), file: f, name: f.name || 'camera photo', status: 'queued', o, preview: URL.createObjectURL(f), events: [] });
  showWork();
  if (S.edit) toast(`${imgs.length} photo${imgs.length > 1 ? 's' : ''} added to the queue. Save or cancel your corrections to view ${imgs.length > 1 ? 'them' : 'it'}.`);
  else if (S.cur < 0 || S.queue[S.cur]?.status === 'done') select(S.queue.length - imgs.length);
  renderRail(); pump();
}
async function pump() {
  if (S.busy) return;
  const it = S.queue.find(q => q.status === 'queued'); if (!it) return;
  S.busy = true;
  try {
    it.status = 'running'; it.text = 'Uploading'; it.progress = 0.02; refresh(it);
    const fd = new FormData(); fd.append('file', it.file, it.name);
    Object.entries(it.o).forEach(([k, v]) => fd.append(k, v));
    const { job, item } = await api('/api/analyze', { method: 'POST', body: fd });
    it.iid = item; await follow(it, job);
  } catch (e) { it.status = 'error'; it.error = e.message; refresh(it); }
  S.busy = false; renderRail(); pump();
}
async function follow(it, job) {
  for (;;) {
    await new Promise(r => setTimeout(r, 320));
    const j = await api(`/api/jobs/${job}`);
    it.text = j.text; it.progress = j.progress; it.events = j.events || [];
    if (j.status === 'done') { it.pred = j.result; it.status = 'done'; it.fresh = true; it.kb = { ids: {}, species: '', overrides: {} }; refresh(it); return; }
    if (j.status === 'error') { it.status = 'error'; it.error = j.error; refresh(it); return; }
    refresh(it);
  }
}
function refresh(it) { renderRail(); if (S.queue[S.cur] === it) renderCurrent(); }

function renderRail() {          // this session only: a compact pager instead of a strip of thumbnails
  const n = S.queue.length; $('#pager').hidden = n < 2;
  if (n < 2) return;
  const waiting = S.queue.filter(q => q.status === 'queued' || q.status === 'running').length;
  $('#pageCount').textContent = `${S.cur + 1} of ${n}${waiting ? ` · ${waiting} analysing` : ''}`;
  $('#prevPhoto').disabled = S.cur <= 0; $('#nextPhoto').disabled = S.cur >= n - 1;
}

function select(i) {
  if (S.edit && !confirm('Leave without saving your corrections?')) return;
  S.edit = null; S.cur = i; renderRail(); renderCurrent(true); $('#panel').scrollTop = 0;
}

/* ------------------------------------------------------------ viewer */
const V = { s: 1, tx: 0, ty: 0, w: 0, h: 0, src: null };
const vp = () => $('#viewport');
function applyT() { $('#canvas').style.transform = `translate(${V.tx}px,${V.ty}px) scale(${V.s})`; $('#overlay').style.setProperty('--k', 1 / V.s); scaleLabels(); }
function fit() { const r = vp().getBoundingClientRect(); if (!V.w) return; V.s = Math.min(r.width / V.w, r.height / V.h) * 0.9; V.tx = (r.width - V.w * V.s) / 2; V.ty = (r.height - V.h * V.s) / 2; applyT(); }
function zoomAt(f, cx, cy) {
  const r = vp().getBoundingClientRect(); cx ??= r.width / 2; cy ??= r.height / 2;
  const ns = Math.min(Math.max(V.s * f, 0.05), 40); V.tx = cx - (cx - V.tx) * ns / V.s; V.ty = cy - (cy - V.ty) * ns / V.s; V.s = ns; applyT();
}
function focusOn(x, y, size) {
  const r = vp().getBoundingClientRect(); V.s = Math.min(r.width, r.height) / Math.max(size * 8, 60);
  V.tx = r.width / 2 - x * V.s; V.ty = r.height / 2 - y * V.s;
  $('#canvas').style.transition = reduceMotion ? '' : 'transform .35s cubic-bezier(.2,.7,.2,1)'; applyT();
  setTimeout(() => $('#canvas').style.transition = '', 400);
}
function toImg(e) { const r = vp().getBoundingClientRect(); return { x: (e.clientX - r.left - V.tx) / V.s, y: (e.clientY - r.top - V.ty) / V.s }; }
function setImage(src, w, h, lift) {
  const img = $('#plateImg'), ov = $('#overlay');
  if (V.src !== src) { img.src = src; V.src = src; }
  V.w = w; V.h = h; img.width = w; img.height = h;
  ov.setAttribute('width', w); ov.setAttribute('height', h); ov.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const c = $('#canvas'); c.classList.remove('lift'); if (lift && !reduceMotion) { void c.offsetWidth; c.classList.add('lift'); }
  fit();
}
(function bindViewer() {
  const el = vp(); const pts = new Map(); let start = null, moved = false, pinch = null;
  el.addEventListener('wheel', e => { e.preventDefault(); const r = el.getBoundingClientRect(); zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
  el.addEventListener('pointerdown', e => {
    if (e.target.closest('.handle')) return;
    el.setPointerCapture(e.pointerId); pts.set(e.pointerId, e); moved = false;
    start = { x: e.clientX, y: e.clientY, tx: V.tx, ty: V.ty };
    if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), s: V.s }; }
  });
  el.addEventListener('pointermove', e => {
    if (!pts.has(e.pointerId)) return; pts.set(e.pointerId, e);
    if (pts.size === 2 && pinch) {
      const [a, b] = [...pts.values()]; const d = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
      const r = el.getBoundingClientRect(); zoomAt(pinch.s * d / pinch.d / V.s, (a.clientX + b.clientX) / 2 - r.left, (a.clientY + b.clientY) / 2 - r.top); moved = true; return;
    }
    const dx = e.clientX - start.x, dy = e.clientY - start.y;
    if (Math.hypot(dx, dy) > 4) { moved = true; el.classList.add('dragging'); V.tx = start.tx + dx; V.ty = start.ty + dy; applyT(); }
  });
  const up = e => { const was = pts.has(e.pointerId); pts.delete(e.pointerId); if (pts.size < 2) pinch = null; el.classList.remove('dragging'); if (was && !moved && pts.size === 0) stageClick(e); };
  el.addEventListener('pointerup', up); el.addEventListener('pointercancel', e => { pts.delete(e.pointerId); el.classList.remove('dragging'); });
  $('#zoomIn').onclick = () => zoomAt(1.4); $('#zoomOut').onclick = () => zoomAt(1 / 1.4); $('#zoomFit').onclick = fit;
  $('#toggleOverlay').onclick = e => { S.showMarks = !S.showMarks; e.currentTarget.setAttribute('aria-pressed', S.showMarks); $('#overlay').style.display = S.showMarks ? '' : 'none'; };
  addEventListener('resize', () => V.w && fit());
})();

/* ------------------------------------------------------------ main render */
function showWork() { $('#home').hidden = true; $('#work').hidden = false; }
function showHome() {
  if (S.edit && !confirm('Leave without saving your corrections?')) return;
  S.edit = null; $('#work').hidden = true; $('#home').hidden = false; drawDemo();
}
function renderCurrent(newImage) {
  const it = S.queue[S.cur]; if (!it) return;
  const panel = $('#panel');
  $('#analysing').hidden = it.status !== 'running' && it.status !== 'queued';
  if (it.status !== 'done') {
    $('#overlay').innerHTML = ''; $('#editTools').hidden = true; $('#stageHint').hidden = true;
    const im = new Image(); im.onload = () => setImage(it.preview, im.naturalWidth, im.naturalHeight, false); im.src = it.preview;
    panel.innerHTML = it.status === 'error' ? errorHTML(it) : progressHTML(it);
    if (it.status === 'error') $('#retryBtn').onclick = () => { it.status = 'queued'; it.error = null; renderCurrent(); pump(); };
    return;
  }
  const p = it.pred, sz = p.quality;
  const src = `${API}/api/items/${it.iid}/image`;
  if (V.src !== src || newImage || it.fresh) setImage(src, sz.width, sz.height, it.fresh);
  const swap = it.fresh;
  if (p.kind === 'none') renderRejected(it); else if (p.kind === 'colony') renderColony(it); else renderKB(it);
  if (swap && !reduceMotion) { const pn = $('#panel'); pn.classList.remove('enter'); void pn.offsetWidth; pn.classList.add('enter'); }
  it.fresh = false;
}
function progressHTML(it) {
  const looks = (it.events || []).filter(e => e.look);
  return `<p class="fname">${esc(it.name)}</p><p class="sub">${it.status === 'queued' ? 'Waiting in line' : 'Analysing'}</p>
    <p class="stageText">${esc(it.text || 'Waiting')}</p>
    <div class="progress"><i style="transform:scaleX(${it.progress || 0})"></i></div>
    ${looks.length ? `<h2>Looking again from different angles</h2>${convergeSVG(looks.map(l => l.estimate), looks[0].max, true)}
      <p class="sub">Each look rotates or mirrors the plate. Isolate stops when the last three looks agree.</p>` : ''}`;
}
/* "Wrong plate type?" — always offered, so a misread plate can be corrected and the app learns from it */
function typeBar(it) {
  if (S.edit) return '';
  const k = it.pred.kind, other = k === 'colony' ? 'kb' : 'colony';
  return `<div class="typebar"><span>Read as <b>${k === 'colony' ? 'a colony plate' : 'an antibiotic plate'}</b>${it.pred.notice?.type === 'learned' ? ' (from your earlier corrections)' : ''}</span>
    <button class="btn small ghost" data-retype="${other}">No, it's ${other === 'colony' ? 'a colony plate' : 'an antibiotic plate'}</button></div>`;
}
async function retype(it, kind) {
  try {
    let job;
    try { ({ job } = await postJSON(`/api/items/${it.iid}/plate_type`, { kind, dilution: it.o?.dilution, volume: it.o?.volume, plate_mm: it.o?.plate_mm })); }
    catch (e) {                                  // older server without the learning endpoint: still re-read the plate
      if (!/not found|404/i.test(e.message)) throw e;
      const fd = new FormData(); fd.append('mode', kind); ['dilution', 'volume', 'plate_mm'].forEach(k => fd.append(k, it.o?.[k] ?? ''));
      ({ job } = await api(`/api/reanalyze/${it.iid}`, { method: 'POST', body: fd }));
    }
    S.edit = null; it.status = 'running'; it.pred = null; it.verified = false; it.kb = { ids: {}, species: '', overrides: {} }; it.reason = null; refresh(it);
    await follow(it, job); toast('Re-read as you said. Confirm the result and Isolate will remember it for similar plates.', 5000);
  } catch (e) { toast(e.message); }
}
function renderRejected(it) {
  $('#overlay').innerHTML = ''; editTools(it);
  const n = it.pred.notice;
  $('#panel').innerHTML = `<p class="fname">${esc(it.name)}</p><p class="sub">Not analysed</p>
    <p class="stageText">This doesn't look like a Petri dish.</p>
    <p class="muted">Isolate looks for three things before it measures: the rim of a dish, colonies, or antibiotic disks with printed codes. It found none of them, so it did not make up a result.</p>
    ${it.pred.quality.issues.map(q => `<div class="notice warn">${esc(q.text)}</div>`).join('')}
    <h2>It is a plate?</h2>
    <p class="sub">Retake the photo with the whole dish in frame, or analyse it anyway:</p>
    <div class="btnrow"><button class="btn" data-force="colony">Analyse as colony plate</button><button class="btn" data-force="kb">Analyse as antibiotic plate</button></div>`;
  bindCommon(it);
}
function errorHTML(it) {
  return `<p class="fname">${esc(it.name)}</p><div class="notice err"><b>This photo could not be analysed.</b><span>${esc(it.error)}</span>
    <button class="btn small" id="retryBtn">Try again</button></div>`;
}
function convergeSVG(vals, max, live) {
  if (!vals.length) return '';
  const W = 320, H = 70, n = Math.max(max || vals.length, 3), lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max(2, (hi - lo) * 0.25 + 1), y0 = lo - pad, y1 = hi + pad;
  const X = i => 12 + i * (W - 24) / (n - 1), Y = v => H - 6 - (v - y0) / (y1 - y0) * (H - 18);
  const last = vals[vals.length - 1], band = Math.max(1, 0.02 * last);
  const pts = vals.map((v, i) => `${X(i)},${Y(v)}`).join(' ');
  return `<div class="converge"><svg viewBox="0 0 ${W} ${H + 14}" role="img" aria-label="Count after each look: ${vals.join(', ')}">
    ${!live ? `<rect class="band" x="0" width="${W}" y="${Y(last + band)}" height="${Math.max(2, Y(last - band) - Y(last + band))}"/>` : ''}
    <polyline class="line" points="${pts}"/>${vals.map((v, i) => `<circle class="pt" cx="${X(i)}" cy="${Y(v)}" r="3.5"/>`).join('')}
    ${vals.map((v, i) => `<text x="${X(i)}" y="${H + 12}" text-anchor="middle">${i + 1}</text>`).join('')}</svg></div>`;
}
function noticesHTML(p, it) {
  let h = '';
  if (p.notice) {
    const other = p.notice.asked === 'kb' ? 'antibiotic zones' : 'colony count';
    h += `<div class="notice ${p.notice.type === 'not_plate' ? 'err' : p.notice.type === 'forced' ? 'warn' : 'info'}"><span>${esc(p.notice.text)}</span>
      ${p.notice.type === 'switched' ? `<button class="btn small ghost" data-force="${p.notice.asked}">Read as ${other} anyway</button>` : ''}</div>`;
  }
  for (const q of p.quality.issues) h += `<div class="notice warn">${esc(q.text)}</div>`;
  return h;
}

/* ------------------------------------------------------------ colonies */
function colonyMarks(it, reveal) {
  const p = it.pred, r = p.result, ov = $('#overlay'); ov.innerHTML = '';
  const defs = svg('defs', {}, ov); const lg = svg('linearGradient', { id: 'fan' }, defs);
  svg('stop', { offset: '0', 'stop-color': '#4B3A8F', 'stop-opacity': '0' }, lg); svg('stop', { offset: '1', 'stop-color': '#4B3A8F', 'stop-opacity': '.18' }, lg);
  const pl = r.plate; if (pl.found) svg('circle', { cx: pl.cx, cy: pl.cy, r: pl.r, class: 'platering' }, ov);
  const g = svg('g', { class: reveal && !reduceMotion ? 'reveal' : '' }, ov);
  const E = S.edit;
  const ctr = b => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, Math.max(3, (b[2] - b[0] + b[3] - b[1]) / 4)];
  const dur = 1.5;
  r.colonies.forEach(c => {
    const [x, y, rad] = ctr(c.box);
    const removed = E && E.removed.has(c.id);
    if (removed && E.byHand) return;                 // counting by hand: model marks stay out of the way
    const cl = svg('circle', { cx: x, cy: y, r: rad + 1.5, class: `col${c.flags.length ? ' unsure' : ''}${removed ? ' removed' : ''}${E && E.focus === `c${c.id}` ? ' focus' : ''}` }, g);
    if (E) { cl.classList.add('hit'); cl.dataset.c = c.id; }
    if (reveal && !reduceMotion) { const a = (Math.atan2(y - pl.cy, x - pl.cx) * 180 / Math.PI + 450) % 360; cl.style.animationDelay = `${0.15 + a / 360 * dur}s`; }
    if (removed) { svg('line', { x1: x - rad, y1: y - rad, x2: x + rad, y2: y + rad, class: 'xmark' }, g); }
  });
  if (E) {
    E.added.forEach((a, i) => { const c = svg('circle', { cx: a.x, cy: a.y, r: a.r || 6, class: `col added hit${E.focus === `a${i}` ? ' focus' : ''}` }, g); c.dataset.a = i; });
    E.suggestions.forEach((s, i) => { if (s.state !== 'open') return; const [x, y, rad] = ctr(s.box); const c = svg('circle', { cx: x, cy: y, r: rad + 2, class: `col sugg hit${E.focus === `s${i}` ? ' focus' : ''}` }, g); c.dataset.s = i; });
    if (E.showFaint) r.candidates.forEach((s, i) => { if (E.faintState[i]) return; const [x, y, rad] = ctr(s.box); const c = svg('circle', { cx: x, cy: y, r: rad + 2, class: `col sugg hit${E.focus === `f${i}` ? ' focus' : ''}` }, g); c.dataset.f = i; });
  }
  if (reveal && !reduceMotion && pl.found) {
    const sw = svg('g', {}, ov);
    svg('path', { d: `M${pl.cx},${pl.cy} L${pl.cx},${pl.cy - pl.r} A${pl.r},${pl.r} 0 0,0 ${pl.cx - pl.r * Math.sin(0.5)},${pl.cy - pl.r * Math.cos(0.5)} Z`, class: 'sweepfan' }, sw);
    svg('line', { x1: pl.cx, y1: pl.cy, x2: pl.cx, y2: pl.cy - pl.r, class: 'sweep' }, sw);
    sw.style.transformOrigin = `${pl.cx}px ${pl.cy}px`;
    sw.animate([{ transform: 'rotate(0deg)', opacity: 1 }, { transform: 'rotate(360deg)', opacity: 1 }, { opacity: 0 }], { duration: dur * 1000 + 300, delay: 150, easing: 'linear', fill: 'forwards' });
    setTimeout(() => sw.remove(), dur * 1000 + 700);
  }
}
function poissonCI(n) {   // Wilson-Hilferty approximation of the exact Poisson 95% interval
  const lo = n === 0 ? 0 : n * Math.pow(1 - 1 / (9 * n) - 1.96 / (3 * Math.sqrt(n)), 3);
  const m = n + 1, hi = m * Math.pow(1 - 1 / (9 * m) + 1.96 / (3 * Math.sqrt(m)), 3); return [lo, hi];
}
function settled(v) { if (v.length < 3) return false; const l = v.slice(-3); return Math.max(...l) - Math.min(...l) <= Math.max(1, 0.02 * l[1]); }
function tick(el, to, ms = 1650) {
  if (reduceMotion) { el.textContent = to; return; }
  const t0 = performance.now(); const step = t => { const k = Math.min(1, (t - t0) / ms); el.textContent = Math.round(to * (1 - Math.pow(1 - k, 2.2))); if (k < 1) requestAnimationFrame(step); }; requestAnimationFrame(step);
}
function quadSVG(q) {
  const L = [[66, 34], [30, 34], [30, 70], [66, 70]];
  return `<svg viewBox="0 0 96 96" aria-label="Quadrant counts"><circle cx="48" cy="52" r="40" fill="#FBF4E6" stroke="#C7D0D6"/><line x1="8" y1="52" x2="88" y2="52" stroke="#C7D0D6"/><line x1="48" y1="12" x2="48" y2="92" stroke="#C7D0D6"/>
    ${q.map((v, i) => `<text x="${L[i][0]}" y="${L[i][1] + 5}" text-anchor="middle">${v}</text>`).join('')}</svg>`;
}
function renderColony(it) {
  const p = it.pred, r = p.result, E = S.edit;
  colonyMarks(it, it.fresh);
  editTools(it);
  if (E) return renderColonyEdit(it);
  const ran = r.running_estimates, ev = r.quadrant_evenness, range = r.countable_range;
  const rangeCls = range.startsWith('countable') ? 'good' : 'warnc';
  const reviewN = r.review.uncertain + r.review.faint;
  $('#panel').innerHTML = `${noticesHTML(p, it)}
    <p class="fname">${esc(it.name)}</p><p class="sub">${it.verified ? 'Verified by you' : 'Colony count'}</p>
    ${typeBar(it)}
    ${p.notice?.type === 'corrected' && !it.verified && (reviewN || r.count === 0) ? `<div class="notice warn"><span>${r.count === 0
      ? 'No colonies were found. Mark them yourself: click each colony on the photo, then save.'
      : `Isolate is not sure about ${reviewN} spot${reviewN === 1 ? '' : 's'} on this plate. Check them one by one (yes / no) so the count is exact.`}</span>
      <button class="btn small" data-review>${r.count === 0 ? 'Mark colonies' : 'Check the unsure spots'}</button></div>` : ''}
    <div class="big"><span class="num" id="bigNum">${r.count}</span><span class="unit">colonies</span></div>
    <p class="range">95% range ${Math.round(r.poisson_ci95[0])} to ${Math.round(r.poisson_ci95[1])}</p>
    <p class="explainer">Each colony grew from one living bacterium in your sample, so this number is the colony-forming units (CFU) on the plate. The range is natural counting noise: a repeat plate of the same sample would usually land inside it.</p>
    <h2>How sure it is</h2>
    ${convergeSVG(ran, ran.length, false)}
    <p class="sub">${settled(ran) ? `The last three looks agreed, so it stopped after ${r.passes_used}.` : `It used all ${r.passes_used} looks and the counts still varied (${Math.min(...ran)} to ${Math.max(...ran)}), so check the spots it flags.`} Raw counts per look: ${r.per_pass_counts.join(', ')}.</p>
    <dl class="facts">
      <div class="fact"><dt>Agreement between looks</dt><dd class="${r.mean_agreement > .9 ? 'good' : 'warnc'}">${pct(r.mean_agreement)}</dd></div>
      <div class="fact"><dt>Spots worth a second look</dt><dd class="${reviewN ? 'warnc' : 'good'}">${reviewN}</dd></div>
      <div class="fact"><dt>Countable range</dt><dd class="${rangeCls}">${esc(range.split(' (')[0])}</dd></div>
      ${ev ? `<div class="fact"><dt>Spread across the plate</dt><dd class="${ev.even ? 'good' : 'warnc'}">${ev.even ? 'Even' : 'Uneven'}</dd></div>` : ''}
      ${r.cfu ? `<div class="fact"><dt>CFU per mL</dt><dd>${Number(r.cfu.cfu_per_ml).toExponential(2)}</dd></div>` : ''}
      ${r.zoom && r.zoom !== 1 ? `<div class="fact"><dt>Auto-zoom for small colonies</dt><dd>×${fmt(r.zoom, 1)}</dd></div>` : ''}
    </dl>
    <h2>Quadrants</h2>
    <div class="quad">${quadSVG(r.quadrants)}<p class="sub">Clockwise from top right. Compare with the counts written on the plate.</p></div>
    ${!range.startsWith('countable') ? `<div class="notice warn">${esc(range)}.</div>` : ''}
    <div class="btnrow"><button class="btn primary" id="editBtn">Review and correct</button>
      <button class="btn" id="handBtn" title="Hide the model's marks and click every colony yourself">Count by hand</button>
      <button class="btn" id="pngBtn">Download image</button><button class="btn" id="csvBtn">Download CSV</button></div>`;
  if (it.fresh) tick($('#bigNum'), r.count);
  bindCommon(it);
  $('#editBtn').onclick = () => { startEdit(it); $('#panel').scrollTop = 0; };
  $('#handBtn').onclick = () => {
    startEdit(it); const E2 = S.edit; it.pred.result.colonies.forEach(c => E2.removed.add(c.id)); E2.stepI = E2.steps?.length ?? 0; E2.focus = null; E2.showFaint = false; E2.byHand = true;
    toast('Model marks hidden. Click each colony on the photo; click a mark again to undo.', 5000); fit(); renderCurrent(); $('#panel').scrollTop = 0;
  };
  $('[data-review]') && ($('[data-review]').onclick = () => { startEdit(it); $('#panel').scrollTop = 0; });
}

/* ---- colony verification */
function startEdit(it) {
  const r = it.pred.result;
  if (it.pred.kind === 'colony') {
    S.edit = { kind: 'colony', removed: new Set(), added: [], suggestions: [], faintState: {}, showFaint: true, steps: null, stepI: 0, focus: null, explain: null, tool: 'mark' };
    const steps = [];
    r.colonies.forEach(c => c.flags.length && steps.push({ t: 'c', i: c.id, q: `Is this one colony? (${c.flags.join(', ')})` }));
    r.candidates.forEach((c, i) => steps.push({ t: 'f', i, q: 'Faint spot: is this a colony?' }));
    S.edit.steps = steps;
  } else {
    S.edit = { kind: 'kb', radii: {}, sel: null };
  }
  renderCurrent();
}
function editTools(it) {
  const E = S.edit, box = $('#editTools');
  if (!E || E.kind !== 'colony') { box.hidden = true; $('#stageHint').hidden = true; vp().classList.remove('addmode'); return; }
  vp().classList.add('addmode');
  $('#stageHint').hidden = false; $('#stageHint').textContent = 'Click empty agar to add a colony. Click a mark to remove or restore it.';
}
function colonyNow(it) {
  const E = S.edit, r = it.pred.result;
  return r.colonies.length - E.removed.size + E.added.length + E.suggestions.filter(s => s.state === 'yes').length
    + Object.values(E.faintState).filter(v => v === 'yes').length;
}
function renderColonyEdit(it) {
  const E = S.edit, r = it.pred.result, now = colonyNow(it);
  const st = E.steps[E.stepI];
  const open = E.suggestions.filter(s => s.state === 'open').length;
  $('#panel').innerHTML = `<p class="fname">${esc(it.name)}</p><p class="sub">Review and correct</p>
    <div class="counter"><span><b>${r.count}</b>model</span><span><b id="nowNum">${now}</b>now</span>
      <span><b>${E.added.length + E.suggestions.filter(s => s.state === 'yes').length + Object.values(E.faintState).filter(v => v === 'yes').length}</b>added</span><span><b>${E.removed.size}</b>removed</span></div>
    ${E.steps.length ? `<h2>Spots worth a second look</h2>
      <div class="reviewbox">${st ? `<canvas class="crop" id="crop" width="220" height="220"></canvas>
        <p><b>${esc(st.q)}</b></p><p class="sub">${E.stepI + 1} of ${E.steps.length}</p>
        <div class="btnrow"><button class="btn small primary" id="yesBtn">Colony <kbd>Y</kbd></button><button class="btn small" id="noBtn">Not a colony <kbd>N</kbd></button><button class="btn small ghost" id="skipBtn">Skip</button></div>
        <button class="btn small ghost" id="restBtn">Keep the model's choice for the remaining ${E.steps.length - E.stepI}</button>`
        : '<p>All flagged spots reviewed.</p>'}</div>` : ''}
    <h2>Fix what it missed</h2>
    <p class="sub">Mark a few missed colonies (or remove wrong ones) on the plate, then recount. Isolate learns what it got wrong on this plate and looks again.</p>
    <div class="btnrow"><button class="btn" id="recountBtn">Recount with my corrections</button></div>
    ${E.explain ? `<ul class="explain">${E.explain.explanation.map(x => `<li>${esc(x)}</li>`).join('')}</ul><p class="sub">${esc(E.explain.message)}</p>` : ''}
    ${open ? `<div class="btnrow"><button class="btn small primary" id="accAll">Accept all ${open}</button><button class="btn small" id="rejAll">Reject the rest</button></div>` : ''}
    <h2>Your own count (optional)</h2>
    <label class="field">Hand count, for comparison<input id="handCount" inputmode="numeric" placeholder="e.g. 265" value="${E.hand ?? ''}"></label>
    <div class="btnrow"><button class="btn primary" id="saveBtn">Save verified count (${now})</button><button class="btn ghost" id="cancelBtn">Cancel</button></div>
    <p class="sub">Saved plates become training examples, so the next model learns from your corrections.</p>`;
  if (st) { $('#restBtn').onclick = () => { E.stepI = E.steps.length; E.focus = null; fit(); renderCurrent(); }; drawCrop(it, st); const S2 = st; $('#yesBtn').onclick = () => answer(it, S2, true); $('#noBtn').onclick = () => answer(it, S2, false); $('#skipBtn').onclick = () => { E.stepI++; renderCurrent(); }; focusStep(it, st); }
  $('#recountBtn').onclick = () => doRecount(it);
  $('#saveBtn').onclick = () => saveColony(it);
  $('#cancelBtn').onclick = () => { S.edit = null; renderCurrent(); };
  $('#handCount').oninput = e => E.hand = e.target.value;
  if (open) { $('#accAll').onclick = () => { E.suggestions.forEach(s => s.state === 'open' && (s.state = 'yes')); renderCurrent(); }; $('#rejAll').onclick = () => { E.suggestions.forEach(s => s.state === 'open' && (s.state = 'no')); renderCurrent(); }; }
}
function stepBox(it, st) { const r = it.pred.result; return st.t === 'c' ? r.colonies.find(c => c.id === st.i).box : st.t === 'f' ? r.candidates[st.i].box : S.edit.suggestions[st.i].box; }
function focusStep(it, st) { const b = stepBox(it, st); S.edit.focus = `${st.t}${st.i}`; focusOn((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, Math.max(b[2] - b[0], b[3] - b[1])); colonyMarks(it, false); }
function drawCrop(it, st) {
  const b = stepBox(it, st), img = $('#plateImg'), c = $('#crop'); if (!c) return; const g = c.getContext('2d');
  const s = Math.max(b[2] - b[0], b[3] - b[1]) * 3.2, cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
  const draw = () => { g.fillStyle = '#F2F5F6'; g.fillRect(0, 0, 220, 220); g.drawImage(img, cx - s / 2, cy - s / 2, s, s, 0, 0, 220, 220);
    g.strokeStyle = '#4B3A8F'; g.lineWidth = 2; g.setLineDash([5, 4]); g.beginPath(); g.arc(110, 110, 220 / 3.2 / 2 + 6, 0, 7); g.stroke(); };
  img.complete ? draw() : img.addEventListener('load', draw, { once: true });
}
function answer(it, st, yes) {
  const E = S.edit;
  if (st.t === 'c') yes ? E.removed.delete(st.i) : E.removed.add(st.i);
  else if (st.t === 'f') E.faintState[st.i] = yes ? 'yes' : 'no';
  else E.suggestions[st.i].state = yes ? 'yes' : 'no';
  E.stepI++; renderCurrent();
}
function stageClick(e) {
  const it = S.queue[S.cur], E = S.edit; if (!it || it.status !== 'done') return;
  const t = e.target;
  if (E && E.kind === 'colony') {
    if (t.dataset.c !== undefined) { const id = +t.dataset.c; E.removed.has(id) ? E.removed.delete(id) : E.removed.add(id); }
    else if (t.dataset.a !== undefined) E.added.splice(+t.dataset.a, 1);
    else if (t.dataset.s !== undefined) { const s = E.suggestions[+t.dataset.s]; s.state = s.state === 'yes' ? 'no' : 'yes'; }
    else if (t.dataset.f !== undefined) E.faintState[+t.dataset.f] = 'yes';
    else { const p = toImg(e); if (p.x < 0 || p.y < 0 || p.x > V.w || p.y > V.h) return; E.added.push({ x: p.x, y: p.y, r: (it.pred.result.typical_size_px || 12) / 2 }); }
    colonyMarks(it, false); renderColonyEdit(it); return;
  }
  if (it.pred.kind === 'kb' && t.dataset.disk) selectDisk(it, +t.dataset.disk);
}
async function doRecount(it) {
  const E = S.edit; const b = $('#recountBtn'); b.disabled = true; b.textContent = 'Looking again…';
  try {
    const sugg = await postJSON(`/api/items/${it.iid}/recount`, { added: E.added.map(a => ({ x: a.x, y: a.y })), removed: [...E.removed] });
    E.explain = sugg;
    if (sugg.added_boxes) sugg.added_boxes.forEach((bx, i) => E.added[i] && (E.added[i].r = Math.max(3, (bx[2] - bx[0]) / 2)));
    const base = E.suggestions.length;
    sugg.suggestions.forEach(s => E.suggestions.push({ ...s, state: 'open' }));
    sugg.suggestions.forEach((s, i) => E.steps.push({ t: 's', i: base + i, q: 'Suggested by the recount: is this a colony?' }));
  } catch (err) { toast(err.message); }
  renderCurrent();
}
async function saveColony(it) {
  const E = S.edit, r = it.pred.result, cols = [];
  r.colonies.forEach(c => !E.removed.has(c.id) && cols.push({ box: c.box, source: 'model' }));
  E.added.forEach(a => cols.push({ box: [a.x - a.r, a.y - a.r, a.x + a.r, a.y + a.r], source: 'user' }));
  E.suggestions.forEach(s => s.state === 'yes' && cols.push({ box: s.box, source: 'recount' }));
  Object.entries(E.faintState).forEach(([i, v]) => v === 'yes' && cols.push({ box: r.candidates[+i].box, source: 'faint' }));
  const hand = parseInt(E.hand, 10);
  try {
    const res = await postJSON(`/api/items/${it.iid}/verify`, { colonies: cols, hand_count: Number.isFinite(hand) ? hand : null, removed: [...E.removed] });
    it.verified = true; S.edit = null;
    const c = res.comparison;
    toast(`Saved. ${res.training_pool.verified} verified plate${res.training_pool.verified === 1 ? '' : 's'} ready for training.`);
    // from now on the plate shows what you confirmed, not the model's first answer
    r.colonies = cols.map((x, i) => ({ id: i, box: x.box, agreement: 1, flags: [], score: 1 }));
    r.candidates = []; r.count = c.verified; r.poisson_ci95 = poissonCI(c.verified);
    r.review = { uncertain: 0, faint: 0 }; it.verifyNote = c;
    renderCurrent(); fit(); $('#panel').scrollTop = 0;
    const n = document.createElement('div'); n.className = 'notice info';
    n.innerHTML = `<b>Verified: ${c.verified} colonies.</b><span>The model said ${c.model} (${c.difference >= 0 ? '+' : ''}${c.difference}, ${c.error_pct}% off).${c.hand_count ? ` Your hand count ${c.hand_count}: ${esc(c.hand_vs_verified)}.` : ''}</span>`;
    $('#panel').prepend(n);
  } catch (err) { toast(err.message); }
}

/* ------------------------------------------------------------ antibiotic zones */
function zoneMM(it, d) {
  const r2 = S.edit?.radii?.[d.id]; const cal = S.meta?.calibration || { a: 1, b: 0 }; const px = it.pred.result.px_per_mm;
  if (r2 != null) return Math.max(6, +(cal.a * (2 * r2 / px) + cal.b).toFixed(1));
  return d.inner.mm;
}
function callOf(it, id) { return it.reason?.disks?.find(x => x.id === id)?.sir; }
function arcPath(cx, cy, r, a0, a1) {
  const p = a => [cx + r * Math.cos(a * Math.PI / 180), cy + r * Math.sin(a * Math.PI / 180)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1); return `M${x0},${y0} A${r},${r} 0 ${a1 - a0 > 180 ? 1 : 0},1 ${x1},${y1}`;
}
function kbMarks(it, reveal) {
  const r = it.pred.result, ov = $('#overlay'); ov.innerHTML = '';
  const g = svg('g', { class: reveal && !reduceMotion ? 'ripple' : '' }, ov);
  const px = r.px_per_mm;
  r.disks.forEach((d, k) => {
    const call = callOf(it, d.id)?.call || 'U';
    const R = S.edit?.radii?.[d.id] ?? d.inner.r_px;
    const zg = svg('g', { class: 'zg' }, g);
    if (reveal && !reduceMotion) zg.style.animationDelay = `${0.1 + k * 0.06}s`;
    if (d.outer.mm - d.inner.mm > 0.8) svg('circle', { cx: d.x, cy: d.y, r: d.outer.r_px, class: 'zone outer' }, zg);
    svg('circle', { cx: d.x, cy: d.y, r: R, class: `zone inner ${call}` }, zg);
    // arcs where the zone is cut by the plate edge or merges with a neighbour
    const st = d.inner.ray_status || [], n = st.length;
    for (let i = 0; i < n; i++) {
      if (st[i] === 'ok') continue; let j = i; while (j + 1 < n && st[j + 1] !== 'ok') j++;
      svg('path', { d: arcPath(d.x, d.y, R, i * 360 / n, (j + 1) * 360 / n), class: 'zone cut' }, zg); i = j;
    }
    const hit = svg('circle', { cx: d.x, cy: d.y, r: Math.max(d.disk_r_px * 1.4, 10), fill: 'transparent', class: 'hit' }, g); hit.dataset.disk = d.id;
    if (S.edit?.kind === 'kb') {
      const h = svg('circle', { cx: d.x + R * Math.cos(-Math.PI / 4), cy: d.y + R * Math.sin(-Math.PI / 4), r: 7, class: 'handle' }, g);
      h.dataset.handle = d.id; dragHandle(it, h, d);
    }
  });
  const lab = svg('g', { id: 'labels' }, ov);
  r.disks.forEach(d => {
    const L = svg('g', { class: `zlabel${S.edit?.sel === d.id || it.selDisk === d.id ? ' sel' : ''}`, 'data-x': d.x, 'data-y': d.y - d.disk_r_px }, lab);
    const mm = zoneMM(it, d), lb = d.inner.kind === 'lower_bound' ? '≥' : '';
    L.dataset.id = d.id; L.dataset.txt = `${lb}${fmt(mm)} mm`;
  });
  scaleLabels();
}
function scaleLabels() {
  const lab = $('#labels'); if (!lab) return; const k = 1 / V.s;
  $$('.zlabel', lab).forEach(L => {
    const x = +L.dataset.x, y = +L.dataset.y, t = L.dataset.txt; L.innerHTML = '';
    const w = (t.length * 7.2 + 34) * k, h = 24 * k, top = y - h - 7 * k, left = x - w / 2;
    svg('rect', { x: left, y: top, width: w, height: h, rx: 12 * k }, L);
    svg('circle', { cx: left + 12 * k, cy: top + h / 2, r: 8.5 * k, class: 'idc' }, L);
    const it = svg('text', { x: left + 12 * k, y: top + h / 2 + 4 * k, 'text-anchor': 'middle', 'font-size': 11 * k, class: 'idt' }, L); it.textContent = L.dataset.id;
    const tx = svg('text', { x: left + 25 * k, y: top + h / 2 + 4.5 * k, 'font-size': 13 * k }, L); tx.textContent = t;
  });
}
function dragHandle(it, h, d) {
  h.addEventListener('pointerdown', e => {
    e.stopPropagation(); h.setPointerCapture(e.pointerId);
    const move = ev => { const p = toImg(ev); const R = Math.max(d.disk_r_px * 1.05, Math.hypot(p.x - d.x, p.y - d.y)); S.edit.radii[d.id] = R; S.edit.sel = d.id; kbMarks(it, false); updateDiskRow(it, d); };
    const up = () => { h.removeEventListener('pointermove', move); h.removeEventListener('pointerup', up); scheduleReason(it); };
    h.addEventListener('pointermove', move); h.addEventListener('pointerup', up);
  });
}
function selectDisk(it, id) {
  if (S.edit?.kind === 'kb') S.edit.sel = id; else it.selDisk = id;
  kbMarks(it, false); $$('.disk').forEach(x => x.classList.toggle('sel', +x.dataset.id === id));
  const inp = $(`.disk[data-id="${id}"] input`); inp && inp.focus();
}
const COMMON = ['AMC', 'AM10', 'AMP', 'AK', 'ATM', 'CAZ', 'CIP', 'CN', 'CPD', 'CRO', 'CTX', 'DA', 'E', 'ETP', 'F100', 'FEP', 'FF', 'FOX', 'IPM', 'LEV', 'MEM', 'PEF', 'SAM', 'SXT', 'TGC', 'TOB', 'TPZ', 'VA'];
const PANEL16 = ['AM10', 'FEP', 'FOX', 'MEM', 'CPD', 'AMC', 'CRO', 'TPZ', 'CAZ', 'FF', 'F100', 'CN', 'ETP', 'CIP', 'PEF', 'SXT'];
const EXPLAIN_KB = `<details class="howto"><summary>How to read this plate</summary>
  <svg viewBox="0 0 300 120" class="howto-fig" aria-hidden="true">
    <rect x="0" y="0" width="300" height="120" rx="10" fill="#EFE3C6"/>
    <g fill="#D7C59B">${Array.from({ length: 140 }, (_, i) => `<circle cx="${(i * 37) % 300}" cy="${(i * 53) % 120}" r="2.2"/>`).join('')}</g>
    <circle cx="90" cy="60" r="40" fill="#F7F0DD"/><circle cx="90" cy="60" r="11" fill="#fff" stroke="#B9C2C8"/>
    <line x1="50" y1="60" x2="130" y2="60" stroke="#1E7F7A" stroke-width="2"/><path d="M50 55v10M130 55v10" stroke="#1E7F7A" stroke-width="2"/>
    <text x="90" y="108" text-anchor="middle" font-size="11" fill="#17212B">clear zone, measured across</text>
    <circle cx="225" cy="60" r="11" fill="#fff" stroke="#B9C2C8"/><text x="225" y="108" text-anchor="middle" font-size="11" fill="#17212B">no zone = 6 mm</text>
  </svg>
  <ol class="howto-steps">
    <li><b>The plate</b> is covered with one bacterium (the cloudy lawn). Each white paper disk holds one antibiotic.</li>
    <li><b>The zone</b> is the clear ring where the antibiotic stopped growth. Its width is measured across, disk included, so a disk with no clear ring reads 6.0 mm (the disk itself).</li>
    <li><b>Why name the antibiotic:</b> every antibiotic has its own cut-off. 18 mm can mean "works" for one drug and "fails" for another.</li>
    <li><b>Why name the organism:</b> cut-offs differ between bacteria (E. coli, Staphylococcus, Pseudomonas ...).</li>
    <li><b>S / I / R:</b> S = the antibiotic works at a normal dose. I = it works only at a higher dose. R = resistant, it will not work.</li>
  </ol></details>`;
const CALL_WORDS = { S: 'Susceptible', I: 'Susceptible at a higher dose', R: 'Resistant' };
function renderKB(it) {
  const p = it.pred, r = p.result;
  kbMarks(it, it.fresh); editTools(it);
  if (r.error) { $('#panel').innerHTML = `${noticesHTML(p, it)}${typeBar(it)}<div class="notice err">${esc(r.error)}</div>`; bindCommon(it); return; }
  const E = S.edit?.kind === 'kb' ? S.edit : null;
  const grid = r.disks.length === 16;
  const stds = S.meta?.standards || {};
  it.kb.standard ??= 'eucast16';
  const orgs = (S.meta?.organisms || []).map(o => `<option value="${esc(o.name)}">${esc(o.group)}</option>`).join('');
  const abx = (S.meta?.antibiotics || []).map(a => `<option value="${esc(a.code)}">${esc(a.name)}</option>`).join('');
  $('#panel').innerHTML = `${noticesHTML(p, it)}${r.warning && !p.notice ? `<div class="notice warn">${esc(r.warning)}</div>` : ''}
    <p class="fname">${esc(it.name)}</p><p class="sub">${E ? 'Adjust zones: drag the white handle on any ring' : it.verified ? 'Verified by you' : 'Antibiotic zones (Kirby–Bauer)'}</p>
    ${typeBar(it)}
    <div class="big"><span class="num" id="bigNum">${r.disks.length}</span><span class="unit">${r.disks.length === 1 ? 'disk' : 'disks'}</span></div>
    <p class="range">Scale ${fmt(r.px_per_mm, 2)} px per mm, measured from the 6 mm disks</p>
    <div id="summaryBox">${summaryHTML(it)}</div>
    ${EXPLAIN_KB}
    <h2>Organism</h2>
    <div class="row2"><input id="species" list="speciesList" placeholder="e.g. Escherichia coli" value="${esc(it.kb.species)}" aria-label="Organism">
      <select id="standard" aria-label="Breakpoint standard">${Object.entries(stds).map(([k, v]) => `<option value="${k}"${k === it.kb.standard ? ' selected' : ''}>${esc(v.label)}</option>`).join('')}</select></div>
    <p class="sub" id="groupLine">${groupLine(it)}</p>
    <datalist id="speciesList">${orgs}</datalist>
    <h2>Zones <span class="h2note">type the code printed on each disk</span></h2>
    ${grid ? `<button class="btn small ghost" id="panelFill">Fill the 16-disk course panel</button>` : ''}
    <div class="disks" id="disks">${r.disks.map(d => diskRow(it, d)).join('')}</div>
    <datalist id="abx">${abx}</datalist>
    <p class="sub legend"><i class="lg S"></i>susceptible <i class="lg I"></i>higher dose <i class="lg R"></i>resistant <i class="lg U"></i>not named yet <i class="lg cut"></i>cut by edge or neighbour <i class="lg out"></i>where growth is complete</p>
    <h2>Why it is resistant</h2><div id="mechBox">${mechHTML(it)}</div>
    <h2>Zone shape</h2><div id="shapeBox">${shapeHTML(it)}</div>
    <div class="btnrow">${E ? `<button class="btn primary" id="saveKB">Save verified zones</button><button class="btn ghost" id="cancelBtn">Cancel</button>`
      : `<button class="btn primary" id="editBtn">Adjust zones</button>`}
      <button class="btn" id="pngBtn">Download image</button><button class="btn" id="csvBtn">Download CSV</button></div>
    <p class="sub" id="stdSource">${esc(stds[it.kb.standard]?.source || '')}</p>`;
  if (it.fresh) tick($('#bigNum'), r.disks.length, 900);
  bindCommon(it);
  $('#species').oninput = e => { it.kb.species = e.target.value; $('#groupLine').innerHTML = groupLine(it); scheduleReason(it); };
  $('#standard').onchange = e => { it.kb.standard = e.target.value; $('#stdSource').textContent = stds[it.kb.standard]?.source || ''; scheduleReason(it, 0); };
  $$('.disk input').forEach(inp => inp.oninput = e => { it.kb.ids[+inp.dataset.id] = e.target.value.trim(); scheduleReason(it); });
  $$('.disk').forEach(row => row.onclick = e => { if (e.target.tagName !== 'INPUT') selectDisk(it, +row.dataset.id); });
  if (grid) $('#panelFill').onclick = () => {
    const ds = [...r.disks].sort((a, b) => a.y - b.y); const rows = [0, 1, 2, 3].map(i => ds.slice(i * 4, i * 4 + 4).sort((a, b) => a.x - b.x));
    rows.flat().forEach((d, i) => it.kb.ids[d.id] = PANEL16[i]); it.kb.standard = 'course2022'; renderKB(it); scheduleReason(it, 0);
  };
  if (E) { $('#saveKB').onclick = () => saveKB(it); $('#cancelBtn').onclick = () => { S.edit = null; renderCurrent(); scheduleReason(it, 0); }; }
  else $('#editBtn').onclick = () => { startEdit(it); $('#panel').scrollTop = 0; };
}
function groupLine(it) {
  const sp = (it.kb.species || '').toLowerCase(); if (!sp) return 'Optional. Without it, cut-offs for E. coli-like bacteria (Enterobacterales) are used.';
  const o = (S.meta?.organisms || []).find(o => o.name.toLowerCase() === sp || o.name.toLowerCase().startsWith(sp));
  const g = it.reason?.organism_group || o?.group;
  return g ? `Group: ${esc(g)}${(S.meta?.standards?.[it.kb.standard]?.groups || []).includes(g) ? '' : '. No cut-offs on file for this group in the chosen standard; zones are still measured.'}` : '';
}
function summaryHTML(it) {
  const s = it.reason?.summary;
  return s ? `<div class="verdict"><p>${esc(s)}</p></div>` : '';
}
function diskRow(it, d) {
  const mm = zoneMM(it, d), info = it.reason?.disks?.find(x => x.id === d.id), sir = info?.sir, z = d.inner;
  const tags = [z.kind === 'no_zone' ? 'no zone' : '', z.kind === 'lower_bound' ? 'at least' : '', z.rays_edge > .15 ? 'touches edge' : '', z.rays_overlap > .15 ? 'overlaps' : ''].filter(Boolean);
  const raw = it.kb.ids[d.id] || '';
  const resolved = info?.name ? `${esc(info.name)}${info.disk_content ? ` ${esc(info.disk_content)} µg` : ''}` : (raw && info?.unknown ? 'Unknown code: pick from the list' : '');
  const note = info?.warning ? `<span class="warnline" title="${esc(info.warning)}">Disk strength differs from the standard</span>`
    : (raw && info?.name && !info.breakpoint ? '<span class="warnline">No cut-off for this drug and organism</span>' : '');
  return `<div class="disk${it.selDisk === d.id ? ' sel' : ''}" data-id="${d.id}">
    <span class="id">${d.id}</span>
    <span class="abxcell"><input list="abx" data-id="${d.id}" placeholder="Code on disk" value="${esc(raw)}" aria-label="Antibiotic on disk ${d.id}" autocomplete="off">
      <small class="resolved">${resolved}</small>${note}</span>
    <span class="mm" id="mm${d.id}">${z.kind === 'lower_bound' ? '≥' : ''}${fmt(mm)} mm<small>${d.outer.mm - z.mm > 0.8 ? `outer ${fmt(d.outer.mm)}` : (tags[0] || '&nbsp;')}</small></span>
    <span class="call">${sir ? `<span class="pill ${sir.call}" title="${CALL_WORDS[sir.call]}">${sir.call}</span><span class="pbar"><i class="s" style="width:${sir.S * 100}%"></i><i class="i" style="width:${sir.I * 100}%"></i><i class="r" style="width:${sir.R * 100}%"></i></span><span class="tag">${sir.needs_review ? 'borderline' : pct(sir.confidence) + ' sure'}</span>` : `<span class="pill U">–</span><span class="tag">${tags.slice(1).join(', ')}</span>`}</span></div>`;
}
function updateDiskRow(it, d) { const el = $(`#mm${d.id}`); if (el) el.firstChild.textContent = `${fmt(zoneMM(it, d))} mm`; }
function mechHTML(it) {
  const m = it.reason?.mechanisms;
  const intro = `<p class="explainer">Bacteria often resist many antibiotics at once because they make an enzyme that destroys them. The pattern of zones reveals which enzyme: <b>ESBL</b> breaks down most penicillins and cephalosporins, <b>AmpC</b> also defeats cefoxitin, and a <b>carbapenemase</b> even breaks down carbapenems, the last-line drugs.</p>`;
  if (!m) return intro + `<p class="sub">${esc(it.reason?.mechanism_note || 'Name at least three antibiotics to estimate these.')}</p>`;
  const names = { esbl: 'ESBL', ampc: 'AmpC', carbapenemase: 'Carbapenemase' };
  const body = Object.entries(m).map(([k, v]) => v.insufficient ? `<div class="mech"><div class="row"><span class="name">${names[k] || k}</span><span class="pct muted">–</span></div>
    <p>Not enough of its key antibiotics on this plate to judge. Add: ${v.missing.map(c => esc(ABX_NAMES[c] || c)).slice(0, 6).join(', ')}.</p></div>` : `<div class="mech${v.flag ? ' flag' : ''}"><div class="row"><span class="name">${names[k] || k}${v.flag ? ' likely' : ''}</span><span class="pct">${Math.round(v.probability * 100)}%</span></div>
    <div class="mbar"><i style="transform:scaleX(${v.probability})"></i></div>
    <p>Driven by ${v.drivers.map(x => `${esc(x.label || x.feature)} (${x.effect === 'raises' ? 'points towards it' : 'points away'})`).join(', ')}.</p>
    <p>Validated on 222 plates: catches ${pct(v.validated.sensitivity)}, false alarms ${pct(1 - v.validated.specificity)}.${v.coverage < 0.6 ? ' Few of its key antibiotics are on this plate, so treat this as rough.' : ''}</p></div>`).join('')
    + (it.reason?.mechanism_note ? `<p class="sub">${esc(it.reason.mechanism_note)}</p>` : '');
  return intro + body;
}
function shapeHTML(it) {
  const f = it.reason?.shape_findings;
  if (!f) return `<p class="sub">Shape checks (keyhole synergy, D-zone, irregular edges) run once the antibiotics are named.</p>`;
  if (!f.length) return `<p class="sub">No keyhole synergy, D-zone or irregular edge found.</p>`;
  return f.map(x => `<div class="finding"><b>Disk ${x.disk}${x.antibiotic ? ` (${esc(x.antibiotic)})` : ''}: ${esc({ synergy_keyhole: 'keyhole towards ' + (x.toward_antibiotic || 'neighbour'), D_zone: 'D-shaped zone', irregular_zone: 'irregular edge' }[x.type])}</b><br>${esc(x.meaning)}</div>`).join('');
}
let reasonT;
function scheduleReason(it, ms = 350) {
  clearTimeout(reasonT);
  reasonT = setTimeout(async () => {
    const overrides = {}; const r = it.pred.result;
    if (S.edit?.kind === 'kb') r.disks.forEach(d => S.edit.radii[d.id] != null && (overrides[d.id] = zoneMM(it, d)));
    try {
      it.reason = await postJSON(`/api/items/${it.iid}/reason`, { antibiotics: it.kb.ids, species: it.kb.species, overrides, standard: it.kb.standard || 'eucast16' });
      if (S.queue[S.cur] !== it) return;
      kbMarks(it, false);
      r.disks.forEach(d => { const row = $(`.disk[data-id="${d.id}"]`); if (row) { const tmp = document.createElement('div'); tmp.innerHTML = diskRow(it, d); const nr = tmp.firstElementChild;
        ['.call', '.mm', '.resolved', '.warnline'].forEach(sel => { const o = row.querySelector(sel), n = nr.querySelector(sel); if (o && n) o.replaceWith(n); else if (o && !n) o.remove(); else if (!o && n) row.querySelector('.abxcell').appendChild(n); }); } });
      $('#mechBox').innerHTML = mechHTML(it); $('#shapeBox').innerHTML = shapeHTML(it); $('#summaryBox').innerHTML = summaryHTML(it); $('#groupLine').innerHTML = groupLine(it);
    } catch (e) { toast(e.message); }
  }, ms);
}
async function saveKB(it) {
  const r = it.pred.result;
  const disks = r.disks.map(d => ({ id: d.id, x: d.x, y: d.y, disk_r_px: d.disk_r_px, r_px: S.edit.radii[d.id] ?? d.inner.r_px, mm: zoneMM(it, d), model_mm: d.inner.mm, antibiotic: it.kb.ids[d.id] || null, code: it.reason?.disks?.find(x => x.id === d.id)?.antibiotic || null }));
  try {
    const res = await postJSON(`/api/items/${it.iid}/verify`, { disks, species: it.kb.species, standard: it.kb.standard, px_per_mm: r.px_per_mm });
    r.disks.forEach(d => { if (S.edit.radii[d.id] != null) { d.inner.r_px = S.edit.radii[d.id]; d.inner.mm = zoneMM(it, d); } });
    it.verified = true; S.edit = null; renderCurrent(); fit(); $('#panel').scrollTop = 0; scheduleReason(it, 0);
    toast(`Saved: ${res.comparison.adjusted} zone${res.comparison.adjusted === 1 ? '' : 's'} adjusted. ${res.training_pool.verified} verified plates ready for training.`);
  } catch (e) { toast(e.message); }
}

/* ------------------------------------------------------------ shared panel actions + exports */
function bindCommon(it) {
  $$('[data-retype]').forEach(b => b.onclick = () => retype(it, b.dataset.retype));
  $$('[data-force]').forEach(b => b.onclick = async () => {
    const fd = new FormData(); fd.append('mode', b.dataset.force); Object.entries(it.o).forEach(([k, v]) => k !== 'mode' && fd.append(k, v));
    try { const { job } = await api(`/api/reanalyze/${it.iid}`, { method: 'POST', body: fd }); it.status = 'running'; it.pred = null; refresh(it); await follow(it, job); } catch (e) { toast(e.message); }
  });
  $('#pngBtn') && ($('#pngBtn').onclick = () => exportPNG(it));
  $('#csvBtn') && ($('#csvBtn').onclick = () => exportCSV(it));
}
function download(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
function stem(it) { return (it.name || 'plate').replace(/\.[^.]+$/, ''); }
function exportPNG(it) {
  const img = $('#plateImg'), r = it.pred.result, k = Math.min(1, 2400 / Math.max(V.w, V.h));
  const c = document.createElement('canvas'); c.width = V.w * k; c.height = V.h * k; const g = c.getContext('2d');
  g.drawImage(img, 0, 0, c.width, c.height); g.scale(k, k); const lw = Math.max(2, V.w / 700);
  if (it.pred.kind === 'colony') {
    r.colonies.forEach(cl => { const b = cl.box; g.strokeStyle = cl.flags.length ? '#6A58B8' : '#C9892B'; g.lineWidth = lw; g.beginPath(); g.arc((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, Math.max(3, (b[2] - b[0] + b[3] - b[1]) / 4) + 1.5, 0, 7); g.stroke(); });
    g.font = `${V.w / 22}px "Instrument Serif", Georgia`; g.fillStyle = '#fff'; g.strokeStyle = 'rgba(0,0,0,.5)'; g.lineWidth = V.w / 300;
    const t = `${r.count} colonies`; g.strokeText(t, V.w * .03, V.w * .07); g.fillText(t, V.w * .03, V.w * .07);
  } else {
    const col = { S: '#1E7F7A', I: '#B47B12', R: '#BF3A4D', U: '#4B3A8F' };
    r.disks.forEach(d => { const call = callOf(it, d.id)?.call || 'U'; g.strokeStyle = col[call]; g.lineWidth = lw * 1.4; g.beginPath(); g.arc(d.x, d.y, S.edit?.radii?.[d.id] ?? d.inner.r_px, 0, 7); g.stroke();
      g.font = `600 ${V.w / 45}px "Schibsted Grotesk", sans-serif`; g.fillStyle = '#fff'; g.strokeStyle = 'rgba(0,0,0,.6)'; g.lineWidth = V.w / 400; const t = `${d.id}: ${fmt(zoneMM(it, d))} mm${it.kb.ids[d.id] ? ' ' + it.kb.ids[d.id] : ''}`;
      g.textAlign = 'center'; g.strokeText(t, d.x, d.y - d.disk_r_px - 8); g.fillText(t, d.x, d.y - d.disk_r_px - 8); });
  }
  c.toBlob(b => download(b, `${stem(it)}_isolate.png`), 'image/png');
}
function exportCSV(it) {
  const r = it.pred.result; let rows;
  if (it.pred.kind === 'colony') {
    rows = [['colony', 'x', 'y', 'diameter_px', 'agreement', 'flags']].concat(r.colonies.map(c => [c.id + 1, fmt((c.box[0] + c.box[2]) / 2), fmt((c.box[1] + c.box[3]) / 2), fmt((c.box[2] - c.box[0] + c.box[3] - c.box[1]) / 2), c.agreement, c.flags.join('; ')]));
    rows.push([], ['total', r.count], ['95% low', r.poisson_ci95[0]], ['95% high', r.poisson_ci95[1]], ['quadrants TR TL BL BR', ...r.quadrants]);
  } else {
    rows = [['disk', 'code_on_disk', 'antibiotic', 'clear_zone_mm', 'outer_zone_mm', 'kind', 'call', 'P_S', 'P_I', 'P_R', 'breakpoint_S>=', 'breakpoint_R<']].concat(r.disks.map(d => { const x = it.reason?.disks?.find(q => q.id === d.id), s = x?.sir; return [d.id, it.kb.ids[d.id] || '', x?.name || '', zoneMM(it, d), d.outer.mm, d.inner.kind, s?.call || '', s?.S ?? '', s?.I ?? '', s?.R ?? '', x?.breakpoint?.S ?? '', x?.breakpoint?.R ?? '']; }));
    rows.push([], ['organism', it.kb.species || ''], ['standard', it.reason?.standard?.label || '']);
    const m = it.reason?.mechanisms; if (m) { rows.push([]); Object.entries(m).forEach(([k, v]) => rows.push([k, v.probability, v.flag ? 'likely' : ''])); }
  }
  download(new Blob([rows.map(r => r.map(x => `"${String(x ?? '').replace(/"/g, '""')}"`).join(',')).join('\n')], { type: 'text/csv' }), `${stem(it)}_isolate.csv`);
}

/* ------------------------------------------------------------ library + accuracy */
async function openItem(iid) {
  try {
    const d = await api(`/api/items/${iid}`); if (!d.prediction) return toast('This photo was never analysed.');
    let i = S.queue.findIndex(q => q.iid === iid);
    if (i < 0) { S.queue.push({ key: iid, iid, name: d.meta.filename, status: 'done', pred: d.prediction, preview: `${API}/api/items/${iid}/thumb`, verified: !!d.verified, kb: { ids: {}, species: d.verified?.species || '', overrides: {} }, o: opts(), events: [] }); i = S.queue.length - 1;
      if (d.verified?.disks) d.verified.disks.forEach(x => x.antibiotic && (S.queue[i].kb.ids[x.id] = x.antibiotic)); }
    $('#library').close(); showWork(); select(i); if (S.queue[i].pred.kind === 'kb' && Object.keys(S.queue[i].kb.ids).length) scheduleReason(S.queue[i], 0);
  } catch (e) { toast(e.message); }
}
const DATA = { items: [], pool: null, training: null, filter: 'all', timer: null };
const STATUS = { ready: ['Ready for training', 'ok'], trained: ['In the current model', 'ver'], unchecked: ['Not confirmed', ''], rejected: ['Not a dish', 'err'] };
async function openLibrary() {
  const dlg = $('#library'); if (!dlg.open) dlg.showModal();
  $('#dataBody').innerHTML = '<p class="muted">Loading…</p>'; $('#adminKey').hidden = true;
  try {
    const d = await api('/api/data'); Object.assign(DATA, d); renderData();
  } catch (e) {
    const locked = /admin/i.test(e.message);
    $('#adminKey').hidden = !locked;
    $('#dataBody').innerHTML = `<div class="notice ${locked ? 'info' : 'err'}"><span>${esc(e.message)}</span></div>`;
  }
}
function renderData() {
  const { items, pool, training: t } = DATA, vk = pool.verified_by_kind || {}, nw = pool.new_since_training || {};
  const count = f => f === 'all' ? items.length : items.filter(i => i.status === f).length;
  const shown = DATA.filter === 'all' ? items : items.filter(i => i.status === DATA.filter);
  const when = x => x ? new Date(x * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }) : 'never';
  const trainBtn = (kind, label, have) => `<button class="btn small" data-train="${kind}" ${t?.running || have < 5 ? 'disabled' : ''}
      title="${have < 5 ? `Confirm at least 5 plates first (${have} so far)` : ''}">${label}</button>`;
  $('#dataBody').innerHTML = `
    <div class="datastats">
      <div><b>${pool.collected}</b><span>photos stored</span></div>
      <div><b>${pool.verified}</b><span>confirmed by you</span></div>
      <div><b>${(nw.colony || 0) + (nw.kb || 0)}</b><span>waiting to be learned</span></div>
    </div>
    <div class="trainrow">
      <div><h3>Fine-tune on your plates</h3>
        <p class="sub">Colony model last updated ${when(pool.last_training?.colony)}, zone model ${when(pool.last_training?.zones)}.
        ${S.meta?.training_available === false
          ? `This server does not hold the original training set, so fine-tuning runs on the training computer:
             <code>python ml/pull_collected.py ${esc(API || location.origin)} &lt;admin key&gt;</code>, then <code>python ml/finetune_collected.py colony</code>, then push.
             Running models: ${Object.entries(S.meta.model_versions || {}).map(([k, v]) => v?.version ? `${k} v${v.version}` : '').filter(Boolean).join(', ')}.`
          : 'Training runs on this computer in the background (about an hour for colonies) and keeps a backup of the old model.'}</p></div>
      <div class="btnrow">${S.meta?.training_available === false ? '' : trainBtn('colony', `Train colony model (${vk.colony || 0})`, vk.colony || 0) + trainBtn('zones', `Train zone model (${vk.kb || 0})`, vk.kb || 0)}
        <button class="btn small ghost" id="exportData" ${pool.verified ? '' : 'disabled'}>Download confirmed plates</button></div>
    </div>
    ${t && (t.running || t.log_tail) ? `<div class="trainlog"><p class="sub">${t.running ? `Training the ${t.kind === 'colony' ? 'colony' : 'zone'} model…`
        : t.exit_code === 0 ? 'Last training finished.' : `Last training stopped (code ${t.exit_code}).`}</p><pre>${esc(t.log_tail.split('\n').slice(-8).join('\n'))}</pre></div>` : ''}
    <div class="seg" role="tablist">${['all', 'ready', 'trained', 'unchecked', 'rejected'].map(f =>
      `<button role="tab" data-filter="${f}" aria-selected="${DATA.filter === f}">${f === 'all' ? 'All' : STATUS[f][0]} <span>${count(f)}</span></button>`).join('')}</div>
    ${shown.length ? `<div class="datagrid">${shown.map(dataCard).join('')}</div>`
      : `<p class="empty">${items.length ? 'Nothing in this group.' : 'No photos yet. Analyse a plate, check the result and press Confirm: it will appear here, ready for training.'}</p>`}`;
  clearTimeout(DATA.timer);
  if (t?.running) DATA.timer = setTimeout(async () => { try { DATA.training = await api('/api/train'); if ($('#library').open) renderData(); } catch {} }, 4000);
}
function dataCard(it) {
  const [label, cls] = STATUS[it.status] || STATUS.unchecked, c = it.comparison;
  const diff = c && c.model != null ? (c.difference ? `Model ${c.model}, you ${c.verified}` : 'Model was right') : c && c.adjusted != null ? `${c.adjusted} zone${c.adjusted === 1 ? '' : 's'} adjusted` : '';
  return `<article class="datacard">
    <button class="dthumb" data-open="${esc(it.id)}" aria-label="Open ${esc(it.filename)}"><img src="${esc(API)}/api/items/${esc(it.id)}/thumb" alt="" loading="lazy" crossorigin="anonymous"></button>
    <div class="dmeta"><b title="${esc(it.filename)}">${esc(it.filename)}</b>
      <span>${esc(it.summary)} · ${new Date(it.created * 1000).toLocaleDateString()}</span>
      <span class="pill ${cls}">${label}</span>${diff ? `<small>${esc(diff)}</small>` : ''}</div>
    <button class="icon del" data-remove="${esc(it.id)}" aria-label="Remove ${esc(it.filename)}" title="Remove from the dataset">×</button></article>`;
}
async function removeItem(id) {
  const it = DATA.items.find(x => x.id === id);
  if (!confirm(`Remove "${it?.filename || id}" from the dataset? It is moved to data/removed and can be restored from there.`)) return;
  try { await api(`/api/items/${id}`, { method: 'DELETE' }); DATA.items = DATA.items.filter(x => x.id !== id); DATA.pool.collected--; if (it?.verified) DATA.pool.verified--; renderData(); toast('Removed from the dataset'); }
  catch (e) { toast(e.message); }
}
async function startTraining(kind) {
  if (!confirm(`Start fine-tuning the ${kind === 'colony' ? 'colony' : 'zone'} model now? It runs in the background and uses most of the CPU; analysis will be slower until it finishes.`)) return;
  try { DATA.training = await postJSON('/api/train', { kind }); renderData(); toast('Training started'); } catch (e) { toast(e.message, 5000); }
}
async function exportData() {
  try { const r = await api('/api/data/export', {}, true); download(await r.blob(), `isolate_confirmed_plates.zip`); toast('Download started'); }
  catch (e) { toast(e.message); }
}
function openAccuracy() {
  const a = S.meta?.accuracy || {}, c = a.colony, z = a.zones, p = a.probability, m = a.mechanisms;
  const x = (v, d = 1) => v == null ? '–' : fmt(v, d);
  $('#accBody').innerHTML = `<p class="muted">Every number below comes from plates the models never saw during training, read from the evaluation files on this computer.</p><div class="accgrid">
    <div><h3>Colony count</h3>${c ? `<p>On ${c.images} test photos the typical error was <b>${x(c.median_AE, 0)} colonies</b> (average ${x(c.MAPE_pct)}%). ${pct(c.within_10pct)} of plates were within 10% of the hand count.</p>` : '<p>Run ml\\colony_eval.py to fill this in.</p>'}</div>
    <div><h3>Zone diameter</h3>${z ? `<p>On ${z.plates} test plates (${z.disks} disks) the median error was <b>${x(z.median_abs_err_mm)} mm</b>; ${pct(z.within_2mm)} of zones were within 2 mm of the clinical scanner. S / I / R agreed ${pct(z.SIR_agreement_same_breakpoints ?? z.SIR_agreement)} of the time.</p>` : '<p>Run ml\\kb_eval.py to fill this in.</p>'}</div>
    <div><h3>Confidence</h3>${p ? `<p>When Isolate says it is at least 90% sure (${pct(p.share_confident_090)} of readings) it is right <b>${pct(p.accuracy_when_confident)}</b> of the time. The rest are marked borderline.</p>` : ''}</div>
    <div><h3>Mechanisms</h3>${m ? Object.entries(m).filter(([, v]) => v.zones_only).map(([k, v]) => `<p><b>${({ esbl: 'ESBL', ampc: 'AmpC', carbapenemase: 'Carbapenemase' })[k]}</b>: catches ${pct(v.zones_only.cv_sensitivity)}, false alarms ${pct(1 - v.zones_only.cv_specificity)} (hand screening rule: ${pct(1 - v.eucast_screen_rule.specificity)}).</p>`).join('') : ''}</div></div>`;
  $('#accuracy').showModal();
}

/* ------------------------------------------------------------ camera */
const Cam = { stream: null, facing: 'environment', timer: null };
async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia || !window.isSecureContext) { $('#nativeCam').click(); return; }
  $('#camera').showModal(); await startStream();
}
async function startStream() {
  stopStream();
  try {
    Cam.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: Cam.facing, width: { ideal: 3840 }, height: { ideal: 2160 } }, audio: false });
    const v = $('#video'); v.srcObject = Cam.stream; await v.play(); meterLoop();
  } catch (e) {
    $('#camera').close(); toast(e.name === 'NotAllowedError' ? 'Camera permission was denied. Allow it in the browser, or upload a photo instead.' : 'No camera found. Upload a photo instead.', 5000);
  }
}
function stopStream() { clearInterval(Cam.timer); Cam.stream?.getTracks().forEach(t => t.stop()); Cam.stream = null; }
function meterLoop() {
  const v = $('#video'), c = document.createElement('canvas'); c.width = 200; c.height = 150; const g = c.getContext('2d', { willReadFrequently: true });
  Cam.timer = setInterval(() => {
    if (!v.videoWidth) return; g.drawImage(v, 0, 0, 200, 150); const d = g.getImageData(0, 0, 200, 150).data;
    const L = new Float32Array(200 * 150); let mean = 0; for (let i = 0; i < L.length; i++) { L[i] = d[i * 4] * .3 + d[i * 4 + 1] * .59 + d[i * 4 + 2] * .11; mean += L[i]; } mean /= L.length;
    let s = 0, s2 = 0, n = 0; for (let y = 1; y < 149; y++) for (let x = 1; x < 199; x++) { const i = y * 200 + x; const lap = 4 * L[i] - L[i - 1] - L[i + 1] - L[i - 200] - L[i + 200]; s += lap; s2 += lap * lap; n++; }
    const varL = s2 / n - (s / n) ** 2, q = Math.min(1, varL / 180);
    $('#camMeter').style.setProperty('--q', `${Math.round(q * 100)}%`);
    $('#camMeterText').textContent = mean < 40 ? 'Too dark: add light' : q > .55 ? 'Sharp: ready' : 'Hold steady or move closer';
  }, 250);
}
async function shoot() {
  const v = $('#video'); if (!v.videoWidth) return;
  const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight; c.getContext('2d').drawImage(v, 0, 0);
  c.toBlob(b => { const f = new File([b], `camera_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.jpg`, { type: 'image/jpeg' }); stopStream(); $('#camera').close(); addFiles([f]); }, 'image/jpeg', 0.95);
}

/* ------------------------------------------------------------ wiring */
function bind() {
  $('#fileInput').onchange = e => { addFiles(e.target.files); e.target.value = ''; };
  $('#nativeCam').onchange = e => { addFiles(e.target.files); e.target.value = ''; };
  $('#uploadLbl').onkeydown = e => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), $('#fileInput').click());
  $('#cameraBtn').onclick = openCamera;
  $('#camClose').onclick = () => { stopStream(); $('#camera').close(); };
  $('#camShoot').onclick = shoot;
  $('#camSwitch').onclick = () => { Cam.facing = Cam.facing === 'environment' ? 'user' : 'environment'; startStream(); };
  $('#camera').addEventListener('close', stopStream);
  $('#homeBtn').onclick = showHome; $('#newBtn').onclick = showHome;
  $('#libraryBtn').onclick = openLibrary;
  $('#prevPhoto').onclick = () => S.cur > 0 && select(S.cur - 1);
  $('#nextPhoto').onclick = () => S.cur < S.queue.length - 1 && select(S.cur + 1);
  $('#addMore').onclick = () => $('#fileInput').click();
  $('#adminKeySave').onclick = () => { Admin.set($('#adminKeyInput').value.trim()); $('#adminKeyInput').value = ''; openLibrary(); };
  $('#library').addEventListener('close', () => clearTimeout(DATA.timer)); $('#accuracyBtn').onclick = openAccuracy;
  $$('[data-close]').forEach(b => b.onclick = () => b.closest('dialog').close());
  document.addEventListener('click', e => {
    const o = e.target.closest('[data-open]'); if (o) openItem(o.dataset.open);
    const df = e.target.closest('[data-filter]'); if (df) { DATA.filter = df.dataset.filter; renderData(); }
    const dl = e.target.closest('[data-remove]'); if (dl) removeItem(dl.dataset.remove);
    const tr = e.target.closest('[data-train]'); if (tr) startTraining(tr.dataset.train);
    if (e.target.id === 'exportData') exportData();
  });
  let depth = 0;
  addEventListener('dragenter', e => { if ([...e.dataTransfer.types].includes('Files')) { depth++; $('#dropveil').hidden = false; } });
  addEventListener('dragleave', () => { if (--depth <= 0) { depth = 0; $('#dropveil').hidden = true; } });
  addEventListener('dragover', e => e.preventDefault());
  addEventListener('drop', e => { e.preventDefault(); depth = 0; $('#dropveil').hidden = true; if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files); });
  addEventListener('paste', e => { const f = [...(e.clipboardData?.files || [])]; if (f.length) addFiles(f); });
  addEventListener('keydown', e => {
    if (e.target.matches('input, select, textarea')) return;
    const st = S.edit?.steps?.[S.edit.stepI];
    if (st && (e.key === 'y' || e.key === 'Y')) answer(S.queue[S.cur], st, true);
    if (st && (e.key === 'n' || e.key === 'N')) answer(S.queue[S.cur], st, false);
    if (!$('#work').hidden && (e.key === '+' || e.key === '=')) zoomAt(1.3);
    if (!$('#work').hidden && e.key === '-') zoomAt(1 / 1.3);
    if (!$('#work').hidden && e.key === '0') fit();
    if (!$('#work').hidden && !S.edit && e.key === 'ArrowLeft' && S.cur > 0) select(S.cur - 1);
    if (!$('#work').hidden && !S.edit && e.key === 'ArrowRight' && S.cur < S.queue.length - 1) select(S.cur + 1);
  });
  addEventListener('beforeunload', e => { if (S.edit || S.queue.some(q => q.status === 'running' || q.status === 'queued')) { e.preventDefault(); e.returnValue = ''; } });
}
async function trySample(name) {
  try { const b = await (await fetch(`static/samples/${name}`)).blob(); addFiles([new File([b], name, { type: 'image/jpeg' })]); }
  catch { toast('The sample image is missing from app/static/samples.'); }
}
$$('[data-sample]').forEach(b => b.onclick = () => trySample(b.dataset.sample));
bind(); drawDemo(); loadMeta();
