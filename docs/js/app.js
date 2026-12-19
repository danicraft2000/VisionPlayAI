/* VisionPlay Beta — aplicativo: estado, créditos, fila da IA (2 h antes),
   notificações, rotas e telas do VisionPlay (quem assiste) e do
   VisionStudio (quem tem canal). */
(() => {
'use strict';
const VP = window.VP, B = VP.brain, TV = VP.TV, ico = VP.ico;
const { esc, clamp, uid, sha256, rng, dateKey, addDays, hmToMin, minToHM, hm, WEEK, WEEK_FULL, fmtDay, dayLabel, rel, fmtDur, fmtMin, brl, num, weekKey, inkFor } = VP.u;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const view = $('#view');
for (const el of $$('[data-ico]')) el.outerHTML = ico(el.dataset.ico);
{ const lg = $('[data-logo]'); if (lg) lg.outerHTML = VP.LOGO; }
const HOUR = 3600e3, DAY = 864e5, FMT = VP.FORMATS;
const isSlot = p => !!(FMT[p.format] && FMT[p.format].slot);
const safeColor = c => (/^#[0-9a-f]{6}$/i.test(c || '') ? c : '#4aa8ff');
const REDUCED = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ================= estado ================= */
const KEY = 'visionplay.state.v1';
const blank = () => ({ v: 1, createdAt: Date.now(), updatedAt: 0, plan: 'free', channels: [], programs: [], follows: [], likes: [], saves: [],
  reminders: [], notifs: [], gen: {}, cr: null, ledger: [], autoEmerg: true, simAt: 0, frozen: false, keys: {}, deviceId: uid('dev') });
function readLocal() { try { const raw = localStorage.getItem(KEY); return raw ? JSON.parse(raw) : null; } catch (e) { return null; } }
function migrate(x) {
  const b = blank();
  if (!x || typeof x !== 'object' || x.v !== 1) return b;
  for (const k of Object.keys(b)) if (x[k] === undefined || (x[k] === null && b[k] !== null)) x[k] = b[k];
  if (!VP.PLANS[x.plan]) x.plan = 'free';
  for (const k of ['channels', 'programs', 'follows', 'likes', 'saves', 'reminders', 'notifs', 'ledger']) if (!Array.isArray(x[k])) x[k] = [];
  if (!x.gen || typeof x.gen !== 'object' || Array.isArray(x.gen)) x.gen = {};
  if (!x.keys || typeof x.keys !== 'object') x.keys = {};
  for (const c of x.channels) { c.color = safeColor(c.color); if (!Array.isArray(c.refs)) c.refs = []; }
  return x;
}
let S = migrate(readLocal());
const UI = { q: '', day: 0, edit: null, fmt: 'telejornal', cur: null, refs: [] };

VP.data = {
  ver: 0, genVer: 0,
  channels: () => VP.SEED.channels.concat(S.channels),
  programs: () => VP.SEED.programs.concat(S.programs),
  channel: id => VP.data.channels().find(c => c.id === id),
  program: id => VP.data.programs().find(p => p.id === id),
  isMine: id => S.channels.some(c => c.id === id),
  spotsOf: id => S.programs.filter(p => p.channelId === id && !isSlot(p)),
  genOk: id => { const x = B.parseEpId(id), p = x && VP.data.program(x.pid); if (!p) return false; return p.seed ? true : !!(S.gen[id] && S.gen[id].ok); },
  generatedIds: () => Object.keys(S.gen).filter(k => S.gen[k].ok),
};
const changed = () => { VP.data.ver++; B.clearCache(); };

/* ================= créditos ================= */
function ledger(kind, amount, note) {
  const prev = S.ledger.length ? S.ledger[S.ledger.length - 1].hash : 'genesis:' + S.deviceId;
  const e = { ts: Date.now(), kind, amount, bal: S.cr ? S.cr.balance : 0, note: String(note).slice(0, 140), prev };
  e.hash = sha256([e.prev, e.ts, e.kind, e.amount, e.bal, e.note].join('|'));
  S.ledger.push(e);
  if (S.ledger.length > 200) S.ledger.splice(0, S.ledger.length - 200);
}
function verifyLedger() {
  for (let i = 0; i < S.ledger.length; i++) {
    const e = S.ledger[i];
    if (i > 0 && e.prev !== S.ledger[i - 1].hash) return false;
    if (sha256([e.prev, e.ts, e.kind, e.amount, e.bal, e.note].join('|')) !== e.hash) return false;
  }
  const last = S.ledger[S.ledger.length - 1];
  return !last || !S.cr || last.bal === S.cr.balance;
}
const Cr = {
  plan: () => VP.PLANS[S.plan],
  cap: () => VP.windowCap(Cr.plan()),
  addPeriod(ms) { if (Cr.plan().period === 'month') { const d = new Date(ms); d.setMonth(d.getMonth() + 1); return d.getTime(); } return ms + 7 * DAY; },
  nextRenew: () => Cr.addPeriod(S.cr.periodStart),
  init() {
    if (S.cr) return;
    const p = Cr.plan(), now = Date.now();
    S.cr = { balance: p.credits, periodStart: now, win: { start: 0, used: 0 }, em: { week: weekKey(now), used: 0 } };
    ledger('grant', p.credits, `Créditos do plano ${p.name}`);
  },
  refresh(now = Date.now()) {
    let ch = false;
    if (now >= Cr.nextRenew()) {
      let ps = S.cr.periodStart, guard = 0;
      while (Cr.addPeriod(ps) <= now && guard++ < 400) ps = Cr.addPeriod(ps);
      S.cr.periodStart = ps; S.cr.balance = Cr.plan().credits;
      ledger('grant', Cr.plan().credits, `Renovação do plano ${Cr.plan().name}`);
      notify(`Seus créditos renovaram: ${Cr.plan().credits} créditos do plano ${Cr.plan().name}.`, '#studio-planos');
      ch = true;
    }
    if (S.cr.win.start && now - S.cr.win.start >= Cr.plan().window * HOUR) { S.cr.win = { start: 0, used: 0 }; ch = true; }
    const wk = weekKey(now);
    if (S.cr.em.week !== wk) { S.cr.em = { week: wk, used: 0 }; ch = true; }
    return ch;
  },
  winPct: () => Math.min(100, Math.round(100 * S.cr.win.used / Cr.cap())),
  winReset: () => (S.cr.win.start ? S.cr.win.start + Cr.plan().window * HOUR : 0),
  emLeft: () => Math.max(0, Cr.plan().emergency - S.cr.em.used),
  spend(amount, note, opt = {}) {
    Cr.refresh();
    if (S.frozen) return { ok: false, reason: 'frozen' };
    const useEm = opt.emergency !== undefined ? opt.emergency : S.autoEmerg;
    if (S.cr.balance >= amount && Cr.cap() - S.cr.win.used >= amount) {
      S.cr.balance -= amount;
      if (!S.cr.win.start) S.cr.win.start = Date.now();
      S.cr.win.used += amount;
      ledger('spend', -amount, note);
      const pct = Cr.winPct();
      if (pct >= 100) notify(`Você usou 100% da janela de uso. Ela renova às ${hm(Cr.winReset())}.`, '#studio-planos', 'w100|' + S.cr.win.start);
      else if (pct >= 80) notify(`Você já usou ${pct}% da janela de uso atual.`, '#studio-planos', 'w80|' + S.cr.win.start);
      return { ok: true };
    }
    const reason = amount > Cr.cap() ? 'teto' : S.cr.balance < amount ? 'saldo' : 'janela';
    if (useEm && Cr.emLeft() >= amount) {
      S.cr.em.used += amount;
      ledger('emerg', -amount, `${note} (emergência)`);
      notify(`Crédito de emergência usado: ${amount} créditos (${reason === 'saldo' ? 'o saldo acabou' : reason === 'teto' ? 'o episódio passa do teto da janela' : 'a janela de uso encheu'}).`, '#studio-planos');
      return { ok: true, emergency: true };
    }
    return { ok: false, reason };
  },
};
function reasonText(r) {
  if (r === 'frozen') return 'Créditos congelados: o registro de uso foi alterado.';
  if (r === 'janela') return `A janela de uso encheu. Ela renova às ${hm(Cr.winReset())}.`;
  if (r === 'teto') return `O episódio custa mais que o teto da janela do plano ${Cr.plan().name} (${Cr.cap()} créditos).`;
  return 'Créditos insuficientes neste período.';
}

/* ================= fila da IA: gera 2 horas antes ================= */
function tickGen(now = Date.now()) {
  let dirty = false;
  for (const p of S.programs) {
    if (!isSlot(p)) continue;
    for (let d = -1; d <= 1; d++) {
      const dk = dateKey(addDays(new Date(now), d));
      if (!B.existsOn(p, dk)) continue;
      const id = B.epId(p.id, dk);
      if (S.gen[id]) continue;
      const air = B.startMs(p, dk), genAt = air - VP.LEAD_MIN * 60000;
      if (now < genAt) continue;
      if (now - genAt > DAY) { S.gen[id] = { ok: 0, ts: now, reason: 'expirado' }; dirty = true; continue; }
      const cost = VP.cost(p.dur * 60, p.res);
      const r = Cr.spend(cost, `IA gerou ${p.name} de ${fmtDay(dk)}`);
      if (r.ok) {
        S.gen[id] = { ok: 1, ts: now, cost, em: r.emergency ? 1 : 0 };
        notify(`A IA gerou ${p.name} de ${fmtDay(dk)}: estreia ${rel(air, now)}.`, '#programa-' + p.id);
      } else {
        S.gen[id] = { ok: 0, ts: now, reason: r.reason };
        notify(`Sem créditos para ${p.name} de ${fmtDay(dk)}: vai ao ar uma reprise. ${reasonText(r.reason)}`, '#studio-planos');
      }
      dirty = true;
    }
  }
  for (const k of Object.keys(S.gen)) if (now - S.gen[k].ts > 14 * DAY) { delete S.gen[k]; dirty = true; }
  if (dirty) { VP.data.genVer++; B.clearCache(); }
  return dirty;
}

/* ================= notificações ================= */
function notify(text, href = '', key = '') {
  if (key) { if (S.keys[key]) return; S.keys[key] = Date.now(); }
  S.notifs.unshift({ id: uid('n'), ts: Date.now(), text: String(text), href, read: 0 });
  if (S.notifs.length > 60) S.notifs.length = 60;
  updateBell();
}
function tickNotifs(now = Date.now()) {
  for (const id of S.follows) {
    const ch = VP.data.channel(id);
    if (!ch) continue;
    const slot = B.slotAt(ch, now);
    if (slot && slot.kind === 'programa' && now - slot.startMs < 15 * 60000 && VP.data.genOk(slot.epId))
      notify(`${ch.name} está ao vivo: ${slot.title}`, '#canal-' + id, 'live|' + slot.epId);
    for (const ep of B.episodesBetween(now, now + VP.LEAD_MIN * 60000, p => p.channelId === id))
      if (now >= ep.genAt && now - ep.genAt < 15 * 60000 && VP.data.genOk(ep.id))
        notify(`Novo episódio pronto: ${ep.program.name}, estreia às ${hm(ep.airStart)}.`, '#assistir-' + ep.id, 'ready|' + ep.id);
  }
  for (const id of S.reminders.slice()) {
    const ep = B.episodeById(id);
    if (!ep || now >= ep.airStart) {
      if (ep && now < ep.airEnd) notify(`Começou agora: ${ep.program.name}.`, '#assistir-' + id, 'rem|' + id);
      S.reminders = S.reminders.filter(x => x !== id);
    }
  }
  for (const k of Object.keys(S.keys)) if (now - S.keys[k] > 3 * DAY) delete S.keys[k];
}

/* ================= persistência: navegador + banco do artefato ================= */
const hasUserData = () => !!(S.channels.length || S.follows.length || S.likes.length || S.saves.length || S.ledger.some(e => e.kind !== 'grant'));
function save() {
  S.updatedAt = Date.now();
  try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* sem armazenamento: segue na memória */ }
  DB.queue();
}
const DB = {
  db: null, path: '', loaded: false, busy: false, again: false, t: 0, tries: 0,
  async init() {
    const C = window.claude;
    if (!C || typeof C.use !== 'function') return;
    try {
      const [db, user] = await Promise.all([C.use('db'), C.use('user')]);
      if (!db || !user) return;
      const id = await user.id();
      if (!id) return;
      this.db = db; this.path = `data/users/${id}/visionplay`;
      const snap = await Promise.race([db.doc(this.path).get(), new Promise((_, no) => setTimeout(() => no(new Error('timeout')), 10000))]);
      if (snap && snap.exists) {
        const remote = migrate(JSON.parse(JSON.stringify(snap.data())));
        this.loaded = true;
        if (!S.updatedAt || remote.updatedAt >= S.updatedAt) {
          S = remote; Cr.init(); if (!verifyLedger()) S.frozen = true;
          changed(); VP.data.genVer++;
          try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* ok */ }
          render();
        } else this.queue();
      } else if (snap && !(snap.metadata && snap.metadata.fromCache)) {
        this.loaded = true;
        if (hasUserData()) this.queue();
      } else if (this.tries++ < 3) { this.db = null; setTimeout(() => this.init(), 8000); }
    } catch (e) { this.db = null; if (this.tries++ < 3) setTimeout(() => this.init(), 8000); }
  },
  queue() { if (!this.db || !this.loaded) return; clearTimeout(this.t); this.t = setTimeout(() => this.flush(), 900); },
  async flush() {
    if (this.busy) { this.again = true; return; }
    if (!hasUserData()) return;
    this.busy = true;
    try { await this.db.doc(this.path).set(JSON.parse(JSON.stringify(S))); } catch (e) { /* tenta de novo na próxima mudança */ }
    this.busy = false;
    if (this.again) { this.again = false; this.queue(); }
  },
};
const Room = {
  r: null, subs: new Set(), me: uid('r'),
  async init() {
    const C = window.claude;
    if (!C || typeof C.use !== 'function') return;
    try {
      this.r = await C.use('room');
      if (!this.r) return;
      this.r.on('chat', d => {
        const x = d && d.data && typeof d.data === 'object' ? d.data : d;
        if (!x || typeof x.text !== 'string' || typeof x.channelId !== 'string' || x.from === this.me) return;
        for (const fn of this.subs) fn({ channelId: x.channelId, text: x.text.slice(0, 200) });
      });
    } catch (e) { this.r = null; }
  },
  emit(d) { try { if (this.r) this.r.emit('chat', { channelId: d.channelId, text: String(d.text).slice(0, 200), from: this.me }); } catch (e) { /* sem sala */ } },
};
const Dl = { p: null, get() { const C = window.claude; if (!C || typeof C.use !== 'function') return Promise.resolve(null); if (!this.p) this.p = C.use('downloads').catch(() => null); return Promise.race([this.p, new Promise(r => setTimeout(() => r(null), 1500))]); } };
async function download(filename, text) {
  const dl = await Dl.get();
  if (dl) {
    try { await dl.save({ filename, data: text }); toast('Arquivo salvo.'); }
    catch (e) { toast(e && e.code === 'declined' ? 'Download cancelado.' : 'Não deu para baixar aqui. Use o botão Copiar.'); }
    return;
  }
  try {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' })); a.download = filename;
    document.body.append(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1500);
  } catch (e) { toast('Não deu para baixar aqui. Use o botão Copiar.'); }
}
async function copy(text, okMsg = 'Copiado.') {
  try { await navigator.clipboard.writeText(text); toast(okMsg); } catch (e) { toast('Seu navegador bloqueou a cópia. Selecione o texto e copie.'); }
}

/* ================= interface: utilidades ================= */
function toast(msg) { const el = $('#toast'); el.textContent = msg; el.classList.add('on'); clearTimeout(toast.t); toast.t = setTimeout(() => el.classList.remove('on'), 3600); }
function ask(title, body, okLabel = 'Confirmar') {
  const dlg = $('#dlg');
  $('#dlg-t').textContent = title; $('#dlg-b').textContent = body; $('#dlg-ok').textContent = okLabel;
  if (typeof dlg.showModal !== 'function') return Promise.resolve(true);
  return new Promise(res => { dlg.onclose = () => res(dlg.returnValue === 'yes'); dlg.returnValue = ''; dlg.showModal(); });
}
const avatar = (ch, cls = '') => `<span class="av ${cls}" style="--c:${safeColor(ch.color)};color:${inkFor(safeColor(ch.color))}">${esc(ch.initials || 'VP')}</span>`;
const fmtChip = f => `<span class="chip" style="--dot:${FMT[f].color}"><i class="dot"></i>${esc(FMT[f].label)}</span>`;
const followers = ch => (ch.followers || 0) + (S.follows.includes(ch.id) ? 1 : 0);
function epStatus(ep, now = Date.now()) {
  const mine = VP.data.isMine(ep.channel.id), g = S.gen[ep.id], ok = !mine || !!(g && g.ok);
  if (now >= ep.airEnd) return ok ? { k: 'aired', label: `Exibido ${rel(ep.airEnd, now)}` } : { k: 'missed', label: g && g.reason !== 'expirado' ? 'Não foi gerado: faltaram créditos' : 'Não foi gerado: o Studio ficou fechado' };
  if (now >= ep.airStart) return ok ? { k: 'live', label: 'No ar agora' } : { k: 'nocred', label: 'No ar: reprise (sem créditos)' };
  if (mine && g) return g.ok ? { k: 'ready', label: `Pronto · estreia ${rel(ep.airStart, now)}` } : { k: 'nocred', label: 'Sem créditos · reprise no lugar' };
  if (now >= ep.genAt) return mine ? { k: 'gen', label: 'A IA está gerando…' } : { k: 'ready', label: `Pronto · estreia ${rel(ep.airStart, now)}` };
  return { k: 'queue', label: `Na fila · a IA gera às ${hm(ep.genAt)}` };
}
function stChip(st, ep, now = Date.now()) {
  if (st.k === 'live') return '<span class="chip live">Ao vivo</span>';
  if (st.k === 'ready') return `<span class="chip acc">Estreia ${esc(rel(ep.airStart, now))}</span>`;
  if (st.k === 'queue' || st.k === 'gen') return '<span class="chip">Na fila da IA</span>';
  if (st.k === 'nocred') return '<span class="chip bad">Sem créditos</span>';
  if (st.k === 'missed') return '<span class="chip bad">Não gerado</span>';
  if (now - ep.airEnd < 3 * HOUR) return '<span class="chip ok">Novo</span>';
  return '';
}
function epCard(ep, now = Date.now()) {
  const st = epStatus(ep, now), live = st.k === 'live';
  const p = live ? clamp((now - ep.airStart) / (ep.airEnd - ep.airStart), 0, 1) : 0;
  return `<a class="card" href="#assistir-${esc(ep.id)}"><div class="th"><canvas data-th="ep:${esc(ep.id)}"></canvas>${stChip(st, ep, now)}<span class="dur">${fmtMin(ep.program.dur)}</span>${live ? `<span class="prog"><i style="width:${(p * 100).toFixed(1)}%"></i></span>` : ''}</div>
    <div class="c-t">${esc(ep.program.name)}: ${esc(ep.title)}</div><div class="c-s">${esc(ep.channel.name)} · ${esc(st.label)}</div></a>`;
}
function slotTitle(slot) {
  if (!slot) return '';
  if (slot.kind === 'programa') return slot.title;
  if (slot.kind === 'reprise') return 'Reprise: ' + slot.title;
  if (slot.kind === 'intervalo') return 'Intervalo e chamadas';
  return 'Vitrine do canal';
}
function liveCard(ch, now = Date.now(), cls = 'card') {
  const slot = B.slotAt(ch, now);
  if (!slot) return '';
  const p = clamp((now - slot.startMs) / (slot.endMs - slot.startMs), 0, 1);
  const nocred = slot.kind === 'programa' && !VP.data.genOk(slot.epId);
  return `<a class="${cls}" href="#canal-${esc(ch.id)}"><div class="th"><canvas data-th="live:${esc(ch.id)}"></canvas><span class="chip live">Ao vivo</span><span class="prog"><i style="width:${(p * 100).toFixed(1)}%"></i></span></div>
    <div class="li-t"><div class="c-t">${esc(ch.name)}</div><div class="c-s">${esc(nocred ? 'Reprise (sem créditos)' : slotTitle(slot))}</div><div class="c-s">até ${hm(slot.endMs)} · ${num(B.viewers(ch, now))} assistindo</div></div></a>`;
}
function progCard(p) {
  const ch = VP.data.channel(p.channelId) || {};
  const days = p.days.length === 7 ? 'Todo dia' : p.days.length === 5 && !p.days.includes(0) && !p.days.includes(6) ? 'Seg a sex' : p.days.map(d => WEEK[d]).join(', ');
  return `<a class="card" href="#programa-${esc(p.id)}"><div class="th"><canvas data-th="prog:${esc(p.id)}"></canvas>${fmtChip(p.format)}</div>
    <div class="c-t">${esc(p.name)}</div><div class="c-s">${esc(ch.name || '')} · ${esc(days)} · ${esc(p.start)} · ${fmtMin(p.dur)}</div></a>`;
}
function chCard(ch) {
  const on = S.follows.includes(ch.id);
  return `<div class="chcard"><a href="#canal-${esc(ch.id)}" class="chcard-a">${avatar(ch, 'lg')}<div><div class="c-t">${esc(ch.name)}</div><div class="c-s">${num(followers(ch))} seguidores</div></div></a>
    <p class="c-s">${esc(ch.desc || '')}</p><button class="btn ${on ? 'on' : 'pri'}" data-act="follow" data-id="${esc(ch.id)}">${on ? ico('check') + 'Seguindo' : ico('plus') + 'Seguir'}</button></div>`;
}
function promoCard(p, now = Date.now()) {
  const nx = B.nextAiring(p, now), ch = VP.data.channel(p.channelId) || {};
  if (!nx) return '';
  return `<a class="card" href="#programa-${esc(p.id)}"><div class="th"><canvas data-th="promo:${esc(p.id)}"></canvas></div><div class="c-t">${esc(p.name)}</div><div class="c-s">${esc(ch.name || '')} · ${esc(B.whenText(nx.ms, now))}</div></a>`;
}
function rail(title, items, more = '') {
  items = items.filter(Boolean);
  if (!items.length) return '';
  return `<section class="sec"><div class="sec-h"><h2>${esc(title)}</h2>${more}</div><div class="rail-wrap">
    <button class="ib rb prev" data-act="rail" data-dir="-1" aria-label="Anteriores">${ico('left')}</button>
    <div class="rail" tabindex="0">${items.join('')}</div>
    <button class="ib rb next" data-act="rail" data-dir="1" aria-label="Próximos">${ico('right')}</button></div></section>`;
}
function followBtn(ch, extra = '') {
  const on = S.follows.includes(ch.id);
  return `<button class="btn ${on ? 'on' : 'pri'} ${extra}" data-act="follow" data-id="${esc(ch.id)}">${on ? ico('check') + 'Seguindo' : ico('plus') + 'Seguir canal'}</button>`;
}
const empty = (title, body, action = '') => `<div class="empty"><h3>${esc(title)}</h3><p>${esc(body)}</p>${action}</div>`;

/* ================= miniaturas ================= */
const repSeg = segs => segs.find(s => ['materia', 'capitulo', 'jogo', 'quadro', 'destaques'].includes(s.type)) || segs[1] || segs[0];
const PLACEHOLDER_CH = { id: 'vp-novo', name: 'Seu canal', color: '#ffd23f', initials: 'VP', genre: 'telejornal' };
const chScene = ch => { ch = ch || PLACEHOLDER_CH; return { tl: { ch, segs: [], kind: 'vitrine' }, seg: { type: 'vinheta', title: ch.name, dur: 12, start: 0 }, segT: 3 }; };
function thumbScene(spec) {
  const i = spec.indexOf(':'), kind = spec.slice(0, i), id = spec.slice(i + 1);
  if (kind === 'ep') { const ep = B.episodeById(id); return ep && { tl: B.episodeTimeline(ep), seg: repSeg(ep.segs), segT: 3.2 }; }
  if (kind === 'live') {
    const ch = VP.data.channel(id), now = Date.now(), slot = ch && B.slotAt(ch, now);
    if (!slot) return chScene(ch);
    const tl = B.timeline(slot, ch), at = B.segAt(tl, tl.offset + (now - slot.startMs) / 1000);
    return { tl, seg: at.seg, segT: Math.max(2.5, at.segT), live: true };
  }
  if (kind === 'prog' || kind === 'promo') {
    const p = VP.data.program(id);
    if (!p) return null;
    const ch = VP.data.channel(p.channelId);
    if (kind === 'promo') { const nx = B.nextAiring(p); return { tl: { ch, segs: [], kind: 'vitrine' }, seg: { type: 'intervalo', title: 'Chamada', dur: 20, start: 0, spots: [{ kind: 'promo', program: p.name, when: nx ? B.whenText(nx.ms) : '', color: ch.color, dur: 20, at: 0 }] }, segT: 2.5 }; }
    const eps = B.programEpisodes(p, 7, 0).filter(e => VP.data.genOk(e.id));
    const ep = eps[eps.length - 1] || B.programEpisodes(p, 0, 7)[0];
    return ep ? { tl: B.episodeTimeline(ep), seg: repSeg(ep.segs), segT: 3.2 } : chScene(ch);
  }
  if (kind === 'ch') return chScene(VP.data.channel(id));
  return null;
}
let fontsReady = false;
function paintThumbs(root = view) {
  const items = $$('canvas[data-th]', root).filter(c => !c.dataset.done);
  let i = 0;
  const step = () => {
    const t0 = performance.now();
    while (i < items.length && performance.now() - t0 < 14) {
      const c = items[i++];
      if (!c.isConnected) continue;
      c.dataset.done = '1';
      try { const sc = thumbScene(c.dataset.th); if (sc) TV.still(c, sc.tl, sc.seg, sc.segT, { live: sc.live }); } catch (e) { /* miniatura opcional */ }
    }
    if (i < items.length) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* ================= player ================= */
class Player {
  constructor(host, opt) {
    this.host = host; this.opt = opt; this.lag = 0; this.vt = opt.start || 0; this.last = performance.now(); this.lastUi = 0; this.lastDraw = 0;
    this.playing = !(REDUCED && !opt.live); this.visible = true;
    host.classList.add('player'); host.tabIndex = 0;
    host.setAttribute('aria-label', 'Player de vídeo');
    host.innerHTML = `<canvas aria-hidden="true"></canvas><button class="p-big" aria-label="Reproduzir"${this.playing ? ' hidden' : ''}>${ico('play')}</button>
      <div class="p-ui"><div class="p-bar" role="slider" tabindex="0" aria-label="Posição no vídeo" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="tr"></div><div class="fill"></div><div class="ticks"></div></div>
      <div class="p-row"><button class="ib p-pp" aria-label="Pausar">${ico(this.playing ? 'pause' : 'play')}</button><span class="p-time"></span><span class="p-seg"></span>
      <button class="btn p-live" hidden>Voltar ao vivo</button><button class="ib p-fs" aria-label="Tela cheia">${ico('full')}</button></div></div>`;
    this.cv = $('canvas', host); this.ctx = this.cv.getContext('2d');
    this.el = { big: $('.p-big', host), pp: $('.p-pp', host), bar: $('.p-bar', host), fill: $('.fill', host), ticks: $('.ticks', host), time: $('.p-time', host), seg: $('.p-seg', host), live: $('.p-live', host), fs: $('.p-fs', host) };
    this.el.pp.onclick = () => this.toggle();
    this.el.big.onclick = () => this.toggle();
    this.el.live.onclick = () => { this.lag = 0; this.playing = true; this.sync(); };
    this.el.fs.onclick = () => { try { if (document.fullscreenElement) document.exitFullscreen(); else if (host.requestFullscreen) host.requestFullscreen().catch(() => toast('Tela cheia indisponível aqui.')); } catch (e) { toast('Tela cheia indisponível aqui.'); } };
    this.el.bar.onclick = e => { const r = this.el.bar.getBoundingClientRect(); this.seekFrac(clamp((e.clientX - r.left) / r.width, 0, 1)); };
    this.el.bar.onkeydown = e => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); this.seekBy(e.key === 'ArrowRight' ? 10 : -10); } };
    host.onkeydown = e => {
      if (e.target !== host) return;
      if (e.key === ' ' || e.key === 'k') { e.preventDefault(); this.toggle(); }
      else if (e.key === 'ArrowRight') this.seekBy(10); else if (e.key === 'ArrowLeft') this.seekBy(-10);
      else if (e.key === 'f') this.el.fs.click();
    };
    host.onpointermove = host.onpointerdown = host.onfocusin = () => { host.classList.remove('idle'); clearTimeout(this.idleT); this.idleT = setTimeout(() => { if (this.playing && !host.contains(document.activeElement)) host.classList.add('idle'); }, 3000); };
    host.onpointermove();
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(host);
    this.io = new IntersectionObserver(es => { this.visible = es[0].isIntersecting; }); this.io.observe(host);
    this.load(); this.resize();
    this.frame = this.frame.bind(this); this.raf = requestAnimationFrame(this.frame);
  }
  load() {
    if (this.opt.live) { const now = Date.now(); this.slot = B.slotAt(this.opt.live, now); this.tl = B.timeline(this.slot, this.opt.live); }
    else this.tl = B.episodeTimeline(this.opt.ep);
    this.lastSeg = null;
    const segs = this.tl.loop ? [] : this.tl.segs.filter(s => s.start > this.tl.offset && s.start < this.tl.offset + this.tl.len);
    this.el.ticks.innerHTML = segs.map(s => `<i style="left:${(100 * (s.start - this.tl.offset) / this.tl.len).toFixed(2)}%"></i>`).join('');
    if (this.opt.onSlot) this.opt.onSlot(this);
  }
  resize() {
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.cv.width = Math.round(w * this.dpr); this.cv.height = Math.round(h * this.dpr);
    this.lastDraw = 0;
  }
  get t() { return this.opt.live ? this.tl.offset + (Date.now() - this.slot.startMs) / 1000 - this.lag : this.vt; }
  liveEdge() { return this.tl.offset + (Date.now() - this.slot.startMs) / 1000; }
  toggle() { this.playing = !this.playing; if (!this.opt.live && this.playing && this.vt >= this.tl.len) this.vt = 0; this.sync(); }
  seekFrac(x) {
    const target = this.tl.offset + x * this.tl.len;
    if (this.opt.live) this.lag = Math.max(0, this.liveEdge() - target); else this.vt = clamp(target, 0, this.tl.len);
    this.lastDraw = 0; this.sync();
  }
  seekBy(d) { if (this.opt.live) this.lag = clamp(this.lag - d, 0, Math.max(0, this.liveEdge() - this.tl.offset)); else this.vt = clamp(this.vt + d, 0, this.tl.len); this.lastDraw = 0; this.sync(); }
  seekTo(sec) { if (this.opt.live) this.lag = clamp(this.liveEdge() - sec, 0, Math.max(0, this.liveEdge() - this.tl.offset)); else this.vt = clamp(sec, 0, this.tl.len); this.playing = true; this.lastDraw = 0; this.sync(); this.host.focus({ preventScroll: true }); }
  sync() {
    this.el.big.hidden = this.playing;
    this.el.pp.innerHTML = ico(this.playing ? 'pause' : 'play');
    this.el.pp.setAttribute('aria-label', this.playing ? 'Pausar' : 'Reproduzir');
    this.lastUi = 0;
  }
  frame(ts) {
    const dt = Math.min(0.25, (ts - this.last) / 1000); this.last = ts;
    if (this.opt.live) {
      if (!this.playing) this.lag = Math.min(this.lag + dt, this.liveEdge() - this.tl.offset);
      if (Date.now() >= this.slot.endMs && (this.lag < 1 || this.t >= this.tl.offset + this.tl.len)) { this.lag = 0; this.load(); }
    } else if (this.playing) {
      this.vt = Math.min(this.tl.len, this.vt + dt);
      if (this.vt >= this.tl.len) { this.playing = false; this.sync(); if (this.opt.onEnd) this.opt.onEnd(); }
    }
    const due = REDUCED ? ts - this.lastDraw > 1000 : (this.playing || ts - this.lastDraw > 500);
    if (this.visible && !document.hidden && due) { this.draw(); this.lastDraw = ts; }
    this.raf = requestAnimationFrame(this.frame);
  }
  draw() {
    const W = this.host.clientWidth, H = this.host.clientHeight;
    if (!W || !H) return;
    const t = Math.max(0, this.t), at = B.segAt(this.tl, t);
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    TV.draw(this.ctx, W, H, { tl: this.tl, seg: at.seg, segT: at.segT, t, live: !!this.opt.live && this.lag < 2, now: Date.now() });
    if (at.seg !== this.lastSeg) { this.lastSeg = at.seg; if (this.opt.onSeg) this.opt.onSeg(at.seg, this); }
    const now = performance.now();
    if (now - this.lastUi < 250) return;
    this.lastUi = now;
    const frac = clamp((t - this.tl.offset) / this.tl.len, 0, 1);
    this.el.fill.style.width = (frac * 100).toFixed(2) + '%';
    this.el.bar.setAttribute('aria-valuenow', String(Math.round(frac * 100)));
    this.el.seg.textContent = at.seg.title || '';
    if (this.opt.live) {
      const behind = this.lag >= 2;
      this.el.time.textContent = behind ? `−${fmtDur(this.lag)}` : 'Ao vivo';
      this.el.live.hidden = !behind;
    } else this.el.time.textContent = `${fmtDur(t)} / ${fmtDur(this.tl.len)}`;
  }
  destroy() { cancelAnimationFrame(this.raf); this.ro.disconnect(); this.io.disconnect(); clearTimeout(this.idleT); }
}

/* ================= chat ao vivo ================= */
const BAD = ['idiota', 'otario', 'burro', 'imbecil', 'lixo humano', 'babaca'];
const normTxt = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
class Chat {
  constructor(host, ch) {
    this.ch = ch; this.host = host; this.r = rng(ch.id + ':' + Date.now()); this.last = 0;
    host.innerHTML = `<div class="chat-h"><b>Chat ao vivo</b><span class="chip"><span class="vc">${num(B.viewers(ch))}</span>&nbsp;assistindo</span></div>
      <div class="chat-l" role="log" aria-live="polite" aria-label="Mensagens do chat"></div>
      <form class="chat-f"><input id="chat-in" type="text" data-keep maxlength="200" placeholder="Diga algo para o canal" aria-label="Mensagem para o chat" autocomplete="off"><button class="btn pri" type="submit">Enviar</button></form>
      <p class="hint chat-rule">Sem links e sem ofensas. Uma mensagem a cada 3 segundos.</p>`;
    this.list = $('.chat-l', host);
    for (let i = 0; i < 7; i++) this.add(B.botLine(ch, this.r));
    const tick = () => { this.add(B.botLine(this.ch, this.r)); this.t = setTimeout(tick, REDUCED ? 6000 : 1600 + this.r() * 3600); };
    this.t = setTimeout(tick, 1500);
    this.v = setInterval(() => { const el = $('.vc', host); if (el) el.textContent = num(B.viewers(ch)); }, 5000);
    $('form', host).onsubmit = e => { e.preventDefault(); const inp = $('#chat-in', host); if (this.send(inp.value)) inp.value = ''; };
    this.sub = d => { if (d.channelId === this.ch.id) this.add({ nick: 'Espectador', text: d.text, color: '#7ef0e0' }); };
    Room.subs.add(this.sub);
  }
  add(m) {
    const row = document.createElement('div'); row.className = 'msg' + (m.me ? ' me' : '');
    const b = document.createElement('b'); b.textContent = m.nick; b.style.color = m.color;
    const s = document.createElement('span'); s.textContent = m.text;
    row.append(b, s);
    const atBottom = this.list.scrollHeight - this.list.scrollTop - this.list.clientHeight < 40;
    this.list.append(row);
    while (this.list.children.length > 80) this.list.firstChild.remove();
    if (atBottom || m.me) this.list.scrollTop = this.list.scrollHeight;
  }
  send(text) {
    text = String(text || '').trim();
    if (!text) return false;
    const now = Date.now();
    if (/(https?:\/\/|www\.|\.(com|net|org|br)\b)/i.test(text)) { toast('Links não são permitidos no chat.'); return false; }
    if (BAD.some(w => normTxt(text).includes(w))) { toast('Mensagem bloqueada pela moderação automática.'); return false; }
    if (now - this.last < 3000) { toast('Calma: uma mensagem a cada 3 segundos.'); return false; }
    this.last = now;
    this.add({ nick: 'Você', text, color: '#ffd23f', me: 1 });
    Room.emit({ channelId: this.ch.id, text });
    return true;
  }
  destroy() { clearTimeout(this.t); clearInterval(this.v); Room.subs.delete(this.sub); }
}

/* ================= rotas ================= */
let cleanups = [];
const onCleanup = fn => cleanups.push(fn);
let pendingDrafts = null;
function applyDrafts() {
  if (!pendingDrafts) return;
  const d = pendingDrafts; pendingDrafts = null;
  for (const [id, val] of Object.entries(d)) {
    const el = document.getElementById(id);
    if (!el || !el.hasAttribute('data-keep')) continue;
    if (el.type === 'checkbox' || el.type === 'radio') { if (el.checked !== val) el.click(); }
    else if (el.value !== val) { el.value = val; el.dispatchEvent(new Event('input', { bubbles: true })); el.dispatchEvent(new Event('change', { bubbles: true })); }
  }
}
function bindRails(root = view) {
  for (const w of $$('.rail-wrap', root)) {
    const r = $('.rail', w), prev = $('.prev', w), next = $('.next', w);
    const upd = () => { prev.hidden = r.scrollLeft < 8; next.hidden = r.scrollLeft + r.clientWidth >= r.scrollWidth - 8; };
    r.addEventListener('scroll', upd, { passive: true });
    upd();
  }
}
function render() {
  for (const fn of cleanups) { try { fn(); } catch (e) { /* ok */ } }
  cleanups = [];
  const h = location.hash.slice(1) || 'inicio';
  try {
    const r = ROUTES.find(([re]) => re.test(h));
    if (r) r[1](...h.match(r[0]).slice(1)); else viewNotFound();
  } catch (e) {
    console.error(e);
    view.innerHTML = `<div class="wrap">${empty('Algo deu errado nesta tela', 'Volte para o início e tente de novo. Se continuar, avise a equipe do Beta.', '<a class="btn pri" href="#inicio">Ir para o início</a>')}</div>`;
  }
  updateHeader(h);
  bindRails();
  if (fontsReady) paintThumbs(); else document.fonts && document.fonts.ready.then(() => { fontsReady = true; paintThumbs(); });
  applyDrafts();
}

/* ---------- VisionPlay: início ---------- */
function viewHome() {
  const now = Date.now(), chans = VP.data.channels();
  const lives = chans.map(ch => ({ ch, slot: B.slotAt(ch, now) })).filter(x => x.slot);
  const onAir = lives.filter(x => x.slot.kind === 'programa' && VP.data.genOk(x.slot.epId));
  const feat = onAir.find(x => S.follows.includes(x.ch.id)) || onAir.slice().sort((a, b) => (b.ch.followers || 0) - (a.ch.followers || 0))[0] || lives[0];
  const fch = feat.ch;
  const upcoming = B.episodesBetween(now, now + VP.LEAD_MIN * 60000);
  const recent = B.episodesBetween(now - 30 * HOUR, now).filter(e => e.airEnd <= now && VP.data.genOk(e.id)).reverse();
  const byFmt = f => B.episodesBetween(now - 2 * DAY, now).filter(e => e.program.format === f && e.airEnd <= now && VP.data.genOk(e.id)).reverse().slice(0, 14);
  const score = {};
  for (const id of S.follows) { const c = VP.data.channel(id); if (c) score[B.genreOf(c)] = (score[B.genreOf(c)] || 0) + 2; }
  for (const id of S.likes.concat(S.saves)) { const ep = B.episodeById(id); if (ep) score[ep.program.format] = (score[ep.program.format] || 0) + 1; }
  const forYou = Object.keys(score).length ? recent.slice().sort((a, b) => (score[b.program.format] || 0) - (score[a.program.format] || 0)).slice(0, 12) : [];
  const promos = VP.data.programs().filter(p => isSlot(p)).map(p => ({ p, nx: B.nextAiring(p, now) })).filter(x => x.nx && x.nx.ms - now < 20 * HOUR)
    .sort((a, b) => a.nx.ms - b.nx.ms).slice(0, 12).map(x => promoCard(x.p, now));
  view.innerHTML = `<div class="wrap">
    <section class="hero">
      <div class="hero-main"><div id="hero-player"></div>
        <div class="hero-info"><a class="ch-line" href="#canal-${esc(fch.id)}">${avatar(fch)}<span>${esc(fch.name)}</span></a>
          <h1 id="hero-title">${esc(slotTitle(feat.slot))}</h1><p class="hero-seg" id="hero-seg">${esc(fch.desc || '')}</p>
          <div class="row-acts"><a class="btn" href="#canal-${esc(fch.id)}">${ico('chat')}Assistir com chat</a>${followBtn(fch)}</div></div></div>
      <aside class="hero-side"><div class="sec-h"><h2>Ao vivo agora</h2><a href="#ao-vivo">Ver todos</a></div>
        ${lives.filter(x => x.ch.id !== fch.id).slice(0, 5).map(x => liveCard(x.ch, now, 'li')).join('')}
        <div class="side-next"><h3>A seguir em ${esc(fch.name)}</h3>${B.nextSlots(fch, now, 3).map(s => `<div class="nx"><b>${hm(s.startMs)}</b><span>${esc(slotTitle(s))}</span></div>`).join('')}</div></aside>
    </section>
    <p class="demo-note">Canais de demonstração com programação fictícia. As imagens são desenhadas pelo navegador enquanto a IA de vídeo do VisionEngine não é treinada.</p>
    ${rail('Estreias nas próximas 2 horas', upcoming.map(e => epCard(e, now)), '<span class="hint">A IA gera cada episódio 2 horas antes de ir ao ar</span>')}
    ${rail('Para você', forYou.map(e => epCard(e, now)), '<span class="hint">Com base no que você segue e marca</span>')}
    ${rail('Acabaram de passar', recent.slice(0, 14).map(e => epCard(e, now)))}
    ${['telejornal', 'esportes', 'documentario', 'entretenimento'].map(f => rail(FMT[f].plural, byFmt(f).map(e => epCard(e, now)), `<a href="#categoria-${f}">Ver tudo</a>`)).join('')}
    ${rail('Chamadas de hoje', promos)}
    ${rail('Canais para seguir', chans.map(chCard))}
  </div>`;
  const pl = new Player($('#hero-player'), {
    live: fch,
    onSeg: seg => { const el = $('#hero-seg'); if (el) el.textContent = seg.title ? `Agora: ${seg.title}` : ''; },
    onSlot: p => { const el = $('#hero-title'); if (el && p.slot) el.textContent = slotTitle(p.slot); },
  });
  onCleanup(() => pl.destroy());
}

function viewLive() {
  const now = Date.now();
  view.innerHTML = `<div class="wrap"><div class="page-h"><h1>Ao vivo agora</h1><p>Todos os canais estão no ar 24 horas, com programas inéditos, reprises, intervalos e chamadas.</p></div>
    <div class="grid">${VP.data.channels().map(ch => {
      const nx = B.nextSlots(ch, now, 1)[0];
      return `<div>${liveCard(ch, now)}${nx ? `<p class="c-s next">A seguir: ${esc(slotTitle(nx))} às ${hm(nx.startMs)}</p>` : ''}</div>`;
    }).join('')}</div></div>`;
}

function viewCategory(f) {
  if (!FMT[f] || !FMT[f].slot) return viewNotFound();
  const now = Date.now();
  const progs = VP.data.programs().filter(p => p.format === f);
  const eps = B.episodesBetween(now - 2 * DAY, now).filter(e => e.program.format === f && e.airEnd <= now && VP.data.genOk(e.id)).reverse();
  const next = B.episodesBetween(now, now + 12 * HOUR).filter(e => e.program.format === f).slice(0, 12);
  view.innerHTML = `<div class="wrap"><div class="page-h">${fmtChip(f)}<h1>${esc(FMT[f].plural)}</h1><p>${esc(FMT[f].hint)}</p></div>
    ${rail('Programas', progs.map(progCard))}
    ${rail('Hoje na grade', next.map(e => epCard(e, now)))}
    <section class="sec"><div class="sec-h"><h2>Episódios recentes</h2></div>${eps.length ? `<div class="grid">${eps.slice(0, 24).map(e => epCard(e, now)).join('')}</div>` : empty('Nada por aqui ainda', 'Os episódios aparecem assim que vão ao ar.')}</section></div>`;
}

/* ---------- canal ---------- */
function gradeRows(ch, dk, now = Date.now(), withStatus = false) {
  return B.daySlots(ch, dk).map(s => {
    const isNow = now >= s.startMs && now < s.endMs;
    let status = '', cls = s.kind;
    if (s.kind === 'programa') {
      const ep = B.episodeById(s.epId), st = ep ? epStatus(ep, now) : null;
      if (st && (st.k === 'nocred' || st.k === 'missed')) cls += ' nocred';
      if (withStatus && st) status = `<span class="c-s">${esc(st.label)}</span>`;
    }
    const kindLbl = { programa: 'Inédito', reprise: 'Reprise', intervalo: 'Intervalo', vitrine: 'Vitrine' }[s.kind];
    const link = s.epId ? `<a href="#assistir-${esc(s.epId)}">${esc(slotTitle(s))}</a>` : esc(slotTitle(s));
    return `<div class="slot ${cls}${isNow ? ' now' : ''}"><span class="s-time">${minToHM(s.start)}–${minToHM(s.end % 1440)}</span>
      <span class="s-main"><span class="s-k k-${s.kind}">${kindLbl}</span> ${link}${isNow ? ' <span class="chip live">Agora</span>' : ''}</span>${status}</div>`;
  }).join('');
}
function viewChannel(id) {
  const ch = VP.data.channel(id);
  if (!ch) return viewNotFound();
  const now = Date.now(), mine = VP.data.isMine(id), color = safeColor(ch.color), ink = inkFor(color);
  const progs = VP.data.programs().filter(p => p.channelId === id && isSlot(p));
  const spots = VP.data.spotsOf(id);
  const nexts = B.nextSlots(ch, now, 4);
  const recent = B.episodesBetween(now - 3 * DAY, now, p => p.channelId === id).filter(e => e.airEnd <= now && VP.data.genOk(e.id)).reverse().slice(0, 12);
  view.innerHTML = `<section class="ch-banner" style="--c:${color};color:${ink}"><div class="wrap ch-top">${avatar(ch, 'xl')}
      <div class="ch-id"><h1>${esc(ch.name)}</h1><p>@${esc(ch.handle || '')} · ${num(followers(ch))} seguidores · ${progs.length} programas</p><p>${esc(ch.desc || '')}</p></div>
      <div class="row-acts">${followBtn(ch, 'on-c')}${mine ? '<a class="btn on-c" href="#studio">Gerenciar no Studio</a>' : ''}</div></div></section>
    <div class="wrap">
      <section class="live-grid"><div><div id="ch-player"></div><div class="now-info"><h2 id="now-title"></h2><p class="c-s" id="now-seg"></p></div></div><div class="chat" id="ch-chat"></div></section>
      <section class="sec"><div class="sec-h"><h2>A seguir</h2></div><div class="next-list">${nexts.map(s => `<div class="nx"><b>${hm(s.startMs)}</b><span>${esc(slotTitle(s))}</span></div>`).join('')}</div></section>
      ${rail('Programas', progs.map(progCard))}
      ${rail('Episódios recentes', recent.map(e => epCard(e, now)))}
      <section class="sec"><div class="sec-h"><h2>Grade de hoje</h2><span class="hint">${esc(dayLabel(dateKey(new Date(now)), now))}</span></div><div class="grade">${gradeRows(ch, dateKey(new Date(now)), now)}</div></section>
      <section class="sec about"><h2>Sobre o canal</h2><dl class="kv">
        <dt>Apresentação</dt><dd>${esc(ch.presenter || 'IA do canal')}</dd><dt>Tom</dt><dd>${esc(ch.tone || '—')}</dd>
        <dt>Ritmo</dt><dd>${esc(ch.pace || '—')}</dd><dt>Público</dt><dd>${esc(ch.audience || '—')}</dd>
        <dt>Instruções para a IA</dt><dd>${esc(ch.instructions || '—')}</dd><dt>Comerciais e chamadas próprios</dt><dd>${spots.length}</dd></dl></section>
    </div>`;
  const setNow = p => { const el = $('#now-title'); if (el && p.slot) el.textContent = (p.tl.note ? p.tl.note + ' · ' : '') + slotTitle(p.slot); };
  const pl = new Player($('#ch-player'), { live: ch, onSlot: setNow, onSeg: seg => { const el = $('#now-seg'); if (el) el.textContent = seg.title || ''; } });
  setNow(pl);
  const chat = new Chat($('#ch-chat'), ch);
  onCleanup(() => { pl.destroy(); chat.destroy(); });
}

/* ---------- programa ---------- */
function partsList(ep, canSeek) {
  return `<ol class="parts">${ep.parts.map(s => `<li>${canSeek ? `<button class="linkish" data-act="seek" data-t="${s.start}">` : '<span>'}<span class="p-at">${fmtDur(s.start)}</span> ${esc(s.title)}${canSeek ? '</button>' : '</span>'}</li>`).join('')}</ol>`;
}
function viewProgram(id) {
  const p = VP.data.program(id);
  if (!p || !isSlot(p)) return viewNotFound();
  const ch = VP.data.channel(p.channelId) || {}, now = Date.now(), mine = VP.data.isMine(ch.id);
  const eps = B.programEpisodes(p, 7, 2, now).reverse();
  const nx = B.nextAiring(p, now);
  const nxEp = nx && B.episode(p, nx.dk);
  const days = p.days.length === 7 ? 'todos os dias' : p.days.map(d => WEEK_FULL[d]).join(', ');
  const liked = S.likes.includes(p.id), saved = S.saves.includes(p.id);
  view.innerHTML = `<div class="wrap">
    <section class="prog-h"><div class="prog-art"><div class="th"><canvas data-th="prog:${esc(p.id)}"></canvas></div></div>
      <div><div class="row-acts">${fmtChip(p.format)}<a class="ch-line" href="#canal-${esc(ch.id)}">${avatar(ch)}<span>${esc(ch.name || '')}</span></a></div>
      <h1>${esc(p.name)}</h1><p class="lead">${esc(p.desc || '')}</p><p class="c-s">${esc(days)}, às ${esc(p.start)} · ${fmtMin(p.dur)} · ${esc(p.res || '480p')}</p>
      <div class="row-acts"><button class="btn ${liked ? 'on' : ''}" data-act="like" data-id="${esc(p.id)}">${ico('like')}Gostei</button>
        <button class="btn ${saved ? 'on' : ''}" data-act="save" data-id="${esc(p.id)}">${ico('save')}${saved ? 'Salvo' : 'Salvar'}</button>${followBtn(ch)}</div>
      ${nxEp ? `<div class="panel next-ep"><b>Próximo episódio:</b> ${esc(B.whenText(nx.ms, now))} · ${esc(epStatus(nxEp, now).label)}<br><span class="c-s">A IA escreve e gera cada episódio 2 horas antes de ir ao ar. As ${esc(FMT[p.format].parts.toLowerCase())} aparecem aqui assim que ficam prontas.</span></div>` : ''}
      </div></section>
    <section class="sec"><div class="sec-h"><h2>Episódios</h2><span class="hint">Últimos 7 dias e próximos 2</span></div>
      <div class="eps">${eps.map(ep => {
        const st = epStatus(ep, now), ready = ['aired', 'live', 'ready'].includes(st.k);
        return `<details class="ep"${st.k === 'live' ? ' open' : ''}><summary><span class="ep-d">${esc(dayLabel(ep.dk, now))}<small>${hm(ep.airStart)}</small></span>
          <span class="ep-t"><b>${esc(ep.title)}</b><span class="c-s">${esc(st.label)}</span></span>${stChip(st, ep, now)}</summary>
          <div class="ep-b">${ready ? `<p>${esc(ep.summary)}</p><h3>${esc(FMT[p.format].parts)}</h3>${partsList(ep, false)}
            ${(st.k !== 'ready' || mine) ? `<a class="btn pri" href="#assistir-${esc(ep.id)}">${ico('play')}${st.k === 'ready' ? 'Ver prévia do criador' : 'Assistir'}</a>` : `<button class="btn" data-act="remind" data-id="${esc(ep.id)}">${ico('bell')}Me avise na estreia</button>`}`
            : st.k === 'queue' ? `<p>A IA ainda não escreveu este episódio. Ela gera às ${hm(ep.genAt)}, 2 horas antes de ir ao ar.</p><button class="btn" data-act="remind" data-id="${esc(ep.id)}">${ico('bell')}Me avise na estreia</button>`
            : `<p>${esc(st.label)}. ${mine ? 'Veja seus créditos no Studio.' : ''}</p>${mine ? '<a class="btn" href="#studio-planos">Ver créditos</a>' : ''}`}</div></details>`;
      }).join('')}</div></section></div>`;
}

/* ---------- assistir ---------- */
function viewWatch(id) {
  const ep = B.episodeById(id);
  if (!ep) return viewNotFound();
  const now = Date.now(), st = epStatus(ep, now), ch = ep.channel, p = ep.program, mine = VP.data.isMine(ch.id);
  const can = st.k === 'aired' || st.k === 'live' || (mine && st.k === 'ready');
  const liked = S.likes.includes(id), saved = S.saves.includes(id), reminded = S.reminders.includes(id);
  const likes = (VP.u.hashStr(id) % 900) + 40 + (liked ? 1 : 0);
  const more = B.programEpisodes(p, 7, 0, now).filter(e => e.id !== id && e.airEnd <= now && VP.data.genOk(e.id)).reverse().slice(0, 6);
  const cover = can ? '' : `<div class="p-cover"><div><h2>${st.k === 'queue' ? `A IA gera este episódio às ${hm(ep.genAt)}` : st.k === 'ready' ? `Estreia ${esc(rel(ep.airStart, now))}` : esc(st.label)}</h2>
    <p>${st.k === 'queue' ? 'Duas horas antes de ir ao ar o roteiro e o vídeo ficam prontos.' : st.k === 'ready' ? `Vai ao ar às ${hm(ep.airStart)} em ${esc(ch.name)}.` : ''}</p>
    ${st.k === 'queue' || st.k === 'ready' ? `<button class="btn pri" data-act="remind" data-id="${esc(id)}">${ico('bell')}${reminded ? 'Lembrete ativado' : 'Me avise na estreia'}</button>` : ''}</div></div>`;
  view.innerHTML = `<div class="wrap watch">
    <div class="w-main"><div class="w-player">${can ? '<div id="w-player"></div>' : `<div class="player static"><canvas data-th="ep:${esc(id)}"></canvas>${cover}</div>`}</div>
      <div class="row-acts">${stChip(st, ep, now)}${fmtChip(p.format)}${st.k === 'live' ? `<a class="btn" href="#canal-${esc(ch.id)}">${ico('live')}Ver ao vivo no canal</a>` : ''}${mine && st.k === 'ready' ? '<span class="chip">Prévia do criador</span>' : ''}</div>
      <h1 class="w-title">${esc(p.name)}: ${esc(ep.title)}</h1>
      <div class="w-ch"><a class="ch-line" href="#canal-${esc(ch.id)}">${avatar(ch)}<span><b>${esc(ch.name)}</b><small class="c-s">${num(followers(ch))} seguidores</small></span></a>${followBtn(ch)}</div>
      <div class="row-acts"><button class="btn ${liked ? 'on' : ''}" data-act="like" data-id="${esc(id)}">${ico('like')}Gostei · ${num(likes)}</button>
        <button class="btn ${saved ? 'on' : ''}" data-act="save" data-id="${esc(id)}">${ico('save')}${saved ? 'Salvo' : 'Salvar'}</button>
        <button class="btn" data-act="share">${ico('link')}Copiar link</button></div>
      <div class="panel desc"><p><b>${esc(dayLabel(ep.dk, now))}, ${hm(ep.airStart)}</b> · ${fmtMin(p.dur)} · ${esc(st.label)}</p><p>${esc(['aired', 'live', 'ready'].includes(st.k) ? ep.summary : p.desc || '')}</p>
        <p class="c-s">Roteiro, imagens e apresentação gerados pela IA do canal (${esc(ch.presenter || 'IA')}).</p></div>
      <section class="sec"><h2>${esc(FMT[p.format].parts)} deste episódio</h2>${['aired', 'live', 'ready'].includes(st.k) ? partsList(ep, can) : `<p class="c-s">As ${esc(FMT[p.format].parts.toLowerCase())} aparecem 2 horas antes da estreia, quando a IA termina o episódio.</p>`}</section>
    </div>
    <aside class="w-side"><h2>Mais de ${esc(p.name)}</h2>${more.length ? more.map(e => epCard(e, now)).join('') : '<p class="c-s">Os episódios anteriores aparecem aqui.</p>'}</aside></div>`;
  if (can) {
    const pl = new Player($('#w-player'), { ep });
    UI.player = pl;
    onCleanup(() => { pl.destroy(); UI.player = null; });
  }
}

/* ---------- seguindo, salvos, busca, sobre ---------- */
function viewFollowing() {
  const now = Date.now(), chans = S.follows.map(id => VP.data.channel(id)).filter(Boolean);
  const eps = B.episodesBetween(now - 2 * DAY, now, p => S.follows.includes(p.channelId)).filter(e => e.airEnd <= now && VP.data.genOk(e.id)).reverse();
  view.innerHTML = `<div class="wrap"><div class="page-h"><h1>Seguindo</h1><p>Você recebe uma notificação quando um canal que segue entra ao vivo ou tem episódio novo pronto.</p></div>
    ${chans.length ? `<div class="grid">${chans.map(ch => liveCard(ch, now)).join('')}</div>${rail('Episódios dos canais que você segue', eps.slice(0, 16).map(e => epCard(e, now)))}`
      : empty('Você ainda não segue nenhum canal', 'Siga um canal para ver aqui o que está no ar e receber avisos.', '<a class="btn pri" href="#inicio">Descobrir canais</a>')}</div>`;
}
function viewSaved() {
  const now = Date.now();
  const items = ids => ids.map(id => B.episodeById(id) ? epCard(B.episodeById(id), now) : VP.data.program(id) ? progCard(VP.data.program(id)) : '').filter(Boolean);
  const saved = items(S.saves), liked = items(S.likes);
  view.innerHTML = `<div class="wrap"><div class="page-h"><h1>Salvos e Gostei</h1><p>O que você guardou para ver depois e o que marcou com Gostei.</p></div>
    <section class="sec"><h2>Salvos</h2>${saved.length ? `<div class="grid">${saved.join('')}</div>` : empty('Nada salvo ainda', 'Use o botão Salvar em um episódio ou programa.')}</section>
    <section class="sec"><h2>Gostei</h2>${liked.length ? `<div class="grid">${liked.join('')}</div>` : empty('Nenhum Gostei ainda', 'Marque Gostei nos episódios que curtir. Isso melhora a fileira Para você.')}</section></div>`;
}
function viewSearch() {
  const q = UI.q.trim(), r = B.search(q), now = Date.now();
  const total = r.channels.length + r.programs.length + r.episodes.length;
  view.innerHTML = `<div class="wrap"><div class="page-h"><h1>Busca</h1><p>${q.length < 2 ? 'Digite pelo menos 2 letras na busca do topo.' : `${total} resultado${total === 1 ? '' : 's'} para “${esc(q)}”`}</p></div>
    ${r.channels.length ? `<section class="sec"><h2>Canais</h2><div class="grid">${r.channels.map(chCard).join('')}</div></section>` : ''}
    ${r.programs.length ? `<section class="sec"><h2>Programas</h2><div class="grid">${r.programs.map(progCard).join('')}</div></section>` : ''}
    ${r.episodes.length ? `<section class="sec"><h2>Episódios, matérias e capítulos</h2><div class="grid">${r.episodes.map(e => epCard(e, now)).join('')}</div></section>` : ''}
    ${q.length >= 2 && !total ? empty('Nada encontrado', 'Tente outra palavra, como chuva, gol, oceano ou quiz.') : ''}</div>`;
}
function viewAbout() {
  view.innerHTML = `<div class="wrap narrow"><div class="page-h"><span class="chip acc">Beta não oficial · v${VP.VERSION}</span><h1>${esc(VP.CODENAME)}</h1>
    <p class="lead">O VisionPlay é uma plataforma de streaming com canais de TV feitos por inteligência artificial, 24 horas por dia. O VisionStudio é onde cada pessoa cria o seu canal.</p></div>
    <section class="sec"><h2>O que já funciona nesta versão</h2><ul class="ticks-list">
      <li>VisionPlay: início, ao vivo, canais com chat, programas, episódios, Gostei, Salvar, Seguir, notificações e busca.</li>
      <li>VisionStudio: canal obrigatório antes do primeiro conteúdo, programas em seis formatos, grade de 24 horas e fila da IA, que gera cada episódio 2 horas antes.</li>
      <li>Planos Free, Plus, Pro e Studio com créditos, janela de uso de 5 a 10 horas, emergência semanal e regras antifraude. Pagamentos desligados.</li>
      <li>VisionEngine (no GitHub): VAE e DiT de vídeo em PyTorch, kernels Triton, extensão C++/CUDA, SafeTensors e FFmpeg, tudo escrito do zero.</li></ul></section>
    <section class="sec"><h2>Próximas versões</h2><ol class="steps">
      <li><b>v0.6.0</b> Primeiro treino real do VAE e do DiT numa GPU NVIDIA, e voz da IA.</li>
      <li><b>v0.7.0</b> Servidor com contas, antifraude de verdade e envio de referências.</li>
      <li><b>v0.8.0</b> Worker 24 horas gerando vídeo de verdade para os canais.</li>
      <li><b>v1.0.0</b> Lançamento, com pagamentos ligados.</li></ol></section>
    <section class="sec"><h2>Avisos</h2><p>Projeto independente, sem vínculo com YouTube, Globoplay ou outras plataformas. Os canais, times, marcas e pessoas da demonstração são fictícios. As referências usadas para treinar a IA precisam ser próprias, licenciadas ou livres.</p>
      <p><a class="btn" href="${esc(VP.REPO)}" target="_blank" rel="noopener">Código no GitHub</a></p></section></div>`;
}
function viewNotFound() { view.innerHTML = `<div class="wrap">${empty('Página não encontrada', 'O endereço pode ter mudado ou o conteúdo saiu da grade.', '<a class="btn pri" href="#inicio">Ir para o início</a>')}</div>`; }

/* ================= VisionStudio ================= */
const STUDIO_NAV = [['studio', 'Painel', 'grid'], ['studio-canal', 'Meu canal', 'cam'], ['studio-programas', 'Programas', 'film'], ['studio-grade', 'Grade 24h', 'clock'], ['studio-ia', 'Cérebro da IA', 'spark'], ['studio-planos', 'Planos e créditos', 'coin']];
function myChannel() {
  if (!S.channels.length) return null;
  return S.channels.find(c => c.id === UI.cur) || S.channels[0];
}
function shell(active, body) {
  const ch = myChannel();
  view.innerHTML = `<div class="wrap studio"><nav class="side" aria-label="VisionStudio">
      ${STUDIO_NAV.map(([h, l, i]) => `<a href="#${h}" class="${h === active ? 'on' : ''}">${ico(i)}${l}</a>`).join('')}
      ${S.channels.length > 1 ? `<label class="lbl side-sel" for="cur-ch">Canal</label><select id="cur-ch">${S.channels.map(c => `<option value="${esc(c.id)}"${ch && c.id === ch.id ? ' selected' : ''}>${esc(c.name)}</option>`).join('')}</select>` : ''}
    </nav><div class="s-body">${body}</div></div>`;
  const sel = $('#cur-ch');
  if (sel) sel.onchange = () => { UI.cur = sel.value; render(); };
}
function gate(active, what) {
  shell(active, `<section class="gate"><div class="gate-art"><div class="th"><canvas data-th="ch:none"></canvas></div></div><div>
    <h1>Crie seu canal para começar</h1><p class="lead">No VisionStudio todo conteúdo pertence a um canal. ${esc(what)}</p>
    <ol class="steps"><li>Dê nome, cor e personalidade ao canal.</li><li>Escreva as instruções e adicione referências para a IA.</li><li>Crie os programas. A IA monta a grade de 24 horas sozinha.</li></ol>
    <a class="btn pri" href="#studio-canal">${ico('plus')}Criar meu canal</a></div></section>`);
}
function creditsPanel(compact) {
  Cr.refresh();
  const p = Cr.plan(), cap = Cr.cap(), pct = Cr.winPct(), wr = Cr.winReset(), now = Date.now();
  return `<div class="panel credits"><div class="sec-h"><h2>Créditos</h2><a class="chip acc" href="#studio-planos">Plano ${esc(p.name)}</a></div>
    <p class="big">${num(S.cr.balance)}<small> de ${num(p.credits)}</small></p><p class="c-s">por ${p.period === 'month' ? 'mês' : 'semana'} · renova ${esc(rel(Cr.nextRenew(), now))} (${esc(fmtDay(dateKey(new Date(Cr.nextRenew()))))})</p>
    <div class="m-row"><span>Janela de uso (${p.window} h)</span><b>${pct}%</b></div><div class="meter${pct >= 100 ? ' full' : pct >= 80 ? ' hot' : ''}"><i style="width:${pct}%"></i></div>
    <p class="c-s">${num(S.cr.win.used)} de ${num(cap)} créditos nesta janela · ${wr ? `renova às ${hm(wr)}` : 'a janela começa no próximo uso'}</p>
    <div class="m-row"><span>Emergência desta semana</span><b>${num(Cr.emLeft())} de ${num(p.emergency)}</b></div>
    ${compact ? '' : `<label class="pill sw"><input type="checkbox" id="auto-em" ${S.autoEmerg ? 'checked' : ''}><span>Usar emergência automaticamente quando faltar</span></label>`}
    ${S.frozen ? '<p class="err">Créditos congelados: o registro de uso foi alterado fora do app.</p>' : ''}</div>`;
}
function viewStudio() {
  const ch = myChannel();
  if (!ch) return gate('studio', 'Crie o seu primeiro canal e a IA começa a montar a programação 24 horas.');
  const now = Date.now(), dk = dateKey(new Date(now));
  const progs = S.programs.filter(p => p.channelId === ch.id);
  const queue = B.episodesBetween(now - HOUR, now + VP.LEAD_MIN * 60000 + 6 * HOUR, p => p.channelId === ch.id).filter(e => e.airEnd > now).slice(0, 8);
  const slots = B.daySlots(ch, dk), mins = { ok: 0, rep: 0, other: 0 };
  for (const s of slots) { const m = s.end - s.start; if (s.kind === 'programa') { if (VP.data.genOk(s.epId) || now < s.startMs - VP.LEAD_MIN * 60000) mins.ok += m; else mins.rep += m; } else if (s.kind === 'reprise') mins.rep += m; else mins.other += m; }
  shell('studio', `<div class="page-h"><div class="ch-line">${avatar(ch, 'lg')}<span><h1>${esc(ch.name)}</h1><span class="c-s">@${esc(ch.handle)} · ${progs.length} programas e spots</span></span></div>
      <div class="row-acts"><a class="btn pri" href="#studio-programas">${ico('plus')}Novo programa</a><button class="btn" data-act="quick-promo">${ico('bolt')}Gerar chamada agora (2 créditos)</button><a class="btn" href="#canal-${esc(ch.id)}">${ico('live')}Ver canal ao vivo</a></div></div>
    <div class="cols">
      <div class="panel"><h2>No ar agora</h2><div id="st-player" class="mini"></div><p class="c-s" id="st-now"></p></div>
      ${creditsPanel(true)}
      <div class="panel"><h2>Hoje na grade</h2><div class="cov"><i class="c-ok" style="width:${(mins.ok / 14.4).toFixed(1)}%"></i><i class="c-rep" style="width:${(mins.rep / 14.4).toFixed(1)}%"></i><i class="c-oth" style="width:${(mins.other / 14.4).toFixed(1)}%"></i></div>
        <ul class="legend"><li><i class="c-ok"></i>Inédito ${fmtMin(mins.ok)}</li><li><i class="c-rep"></i>Reprise ${fmtMin(mins.rep)}</li><li><i class="c-oth"></i>Vitrine e intervalos ${fmtMin(mins.other)}</li></ul>
        <a class="btn" href="#studio-grade">Abrir a grade 24h</a></div>
    </div>
    <section class="sec"><div class="sec-h"><h2>Fila da IA</h2><span class="hint">Cada episódio é gerado 2 horas antes de ir ao ar</span></div>
      ${queue.length ? `<div class="grade">${queue.map(e => { const st = epStatus(e, now); return `<div class="slot"><span class="s-time">${hm(e.airStart)}</span><span class="s-main"><a href="#programa-${esc(e.program.id)}">${esc(e.program.name)}</a> · ${esc(e.title)}<br><span class="c-s">${esc(st.label)} · custa ${VP.cost(e.dur, e.program.res)} créditos</span></span>${stChip(st, e, now)}</div>`; }).join('')}</div>`
        : empty('Fila vazia', progs.length ? 'Nenhum episódio nas próximas horas.' : 'Crie um programa e a IA coloca os episódios na fila.', '<a class="btn pri" href="#studio-programas">Criar programa</a>')}</section>`);
  const pl = new Player($('#st-player'), { live: ch, onSlot: p => { const el = $('#st-now'); if (el && p.slot) el.textContent = (p.tl.note ? p.tl.note + ' · ' : '') + slotTitle(p.slot) + ` · até ${hm(p.slot.endMs)}`; } });
  onCleanup(() => pl.destroy());
}

/* ---------- canal: criar e editar ---------- */
function refsList(refs) {
  if (!refs.length) return '<p class="c-s">Nenhuma referência ainda. Adicione vídeos, imagens ou roteiros que mostrem o estilo que você quer.</p>';
  return `<ul class="refs">${refs.map((r, i) => `<li><span><b>${esc(r.title)}</b><span class="c-s">${esc(FMT[r.cat] ? FMT[r.cat].label : r.cat)} · ${esc(r.kind)} · ${esc(r.license)}</span>${r.url ? `<span class="c-s url">${esc(r.url)}</span>` : ''}</span>
    <button class="ib" type="button" data-act="ref-del" data-i="${i}" aria-label="Remover referência ${esc(r.title)}">${ico('trash')}</button></li>`).join('')}</ul>`;
}
function refsForm() {
  return `<div class="ref-form"><div class="cols tight">
    <div class="field"><label for="rf-title">Título da referência</label><input id="rf-title" data-keep type="text" maxlength="80" placeholder="Ex.: Abertura do nosso jornal de 2025"></div>
    <div class="field"><label for="rf-cat">Categoria</label><select id="rf-cat" data-keep>${VP.FORMAT_ORDER.map(f => `<option value="${f}">${FMT[f].plural}</option>`).join('')}</select></div>
    <div class="field"><label for="rf-kind">Tipo</label><select id="rf-kind" data-keep>${VP.REF_KINDS.map(k => `<option>${esc(k)}</option>`).join('')}</select></div>
    <div class="field"><label for="rf-license">Licença</label><select id="rf-license" data-keep><option value="">Escolha a licença</option>${VP.LICENSES.map(k => `<option>${esc(k)}</option>`).join('')}</select></div>
    <div class="field"><label for="rf-url">Link (opcional)</label><input id="rf-url" data-keep type="url" maxlength="200" placeholder="https://"></div></div>
    <p class="hint">Só entra no treino o que é seu, licenciado ou livre. Programação de emissoras sem licença é recusada.</p>
    <p class="err" id="rf-err" role="alert"></p><button class="btn" type="button" data-act="ref-add">${ico('plus')}Adicionar referência</button></div>`;
}
function readRef() {
  const title = $('#rf-title').value.trim(), url = $('#rf-url').value.trim(), license = $('#rf-license').value;
  const err = m => { $('#rf-err').textContent = m; return null; };
  if (title.length < 3) return err('Dê um título com pelo menos 3 letras.');
  if (!license) return err('Escolha a licença. Sem licença a referência não pode treinar a IA.');
  if (url && !/^https:\/\/[^\s]+$/i.test(url)) return err('O link precisa começar com https://');
  $('#rf-err').textContent = '';
  $('#rf-title').value = ''; $('#rf-url').value = '';
  return { title, cat: $('#rf-cat').value, kind: $('#rf-kind').value, license, url, ts: Date.now() };
}
function viewStudioChannel() {
  const ch = UI.newMode ? null : myChannel(), editing = !!ch;
  const plan = Cr.plan(), canNew = S.channels.length < plan.channels;
  const c = ch || { name: '', handle: '', desc: '', color: VP.SWATCHES[0], initials: '', presenter: '', tone: VP.TONES[0], pace: VP.PACES[1], audience: VP.AUDIENCES[0], instructions: '', refs: [] };
  if (!editing) UI.refs = UI.refs || [];
  const refs = editing ? ch.refs : UI.refs;
  shell('studio-canal', `<div class="page-h"><h1>${editing ? 'Meu canal' : 'Criar canal'}</h1><p>${editing ? 'Ajuste a identidade e a personalidade da IA. As mudanças valem para os próximos episódios.' : 'Primeiro passo do VisionStudio. Depois disso você cria os programas.'}</p>
    ${editing && canNew ? '<button class="btn" data-act="new-channel">' + ico('plus') + 'Criar outro canal</button>' : ''}${UI.newMode ? '<button class="btn" data-act="cancel-new">Voltar ao meu canal</button>' : ''}</div>
    <form class="form" id="ch-form" novalidate>
      <fieldset class="panel"><legend>Identidade</legend><div class="cols tight">
        <div class="field"><label for="cf-name">Nome do canal</label><input id="cf-name" data-keep type="text" maxlength="40" required value="${esc(c.name)}" placeholder="Ex.: Canal Horizonte Azul"></div>
        <div class="field"><label for="cf-handle">Endereço (@)</label><input id="cf-handle" data-keep type="text" maxlength="20" value="${esc(c.handle)}" placeholder="horizonteazul"><span class="hint">Letras minúsculas, números e _</span></div>
        <div class="field"><label for="cf-initials">Sigla do logo</label><input id="cf-initials" data-keep type="text" maxlength="3" value="${esc(c.initials)}" placeholder="HA"></div></div>
        <div class="field"><label for="cf-desc">Descrição</label><textarea id="cf-desc" data-keep maxlength="200" placeholder="Do que o canal fala e para quem">${esc(c.desc)}</textarea></div>
        <div class="field"><span class="lbl">Cor do canal</span><div class="swatches">${VP.SWATCHES.map((s, i) => `<label class="sw-c"><input type="radio" name="cf-color" id="cf-color-${i}" data-keep value="${s}"${s === c.color ? ' checked' : ''}><span style="--c:${s}" title="${s}"></span></label>`).join('')}
          <label class="sw-custom" for="cf-color-x">Outra<input type="color" id="cf-color-x" data-keep value="${esc(safeColor(c.color))}"></label></div></div>
        <div class="preview-ch" id="ch-prev"></div></fieldset>
      <fieldset class="panel"><legend>Personalidade da IA</legend><div class="cols tight">
        <div class="field"><label for="cf-presenter">Apresentador virtual</label><input id="cf-presenter" data-keep type="text" maxlength="40" value="${esc(c.presenter)}" placeholder="Ex.: Lara Prates (IA)"></div>
        <div class="field"><label for="cf-tone">Tom</label><select id="cf-tone" data-keep>${VP.TONES.map(t => `<option${t === c.tone ? ' selected' : ''}>${esc(t)}</option>`).join('')}</select></div>
        <div class="field"><label for="cf-pace">Ritmo</label><select id="cf-pace" data-keep>${VP.PACES.map(t => `<option${t === c.pace ? ' selected' : ''}>${esc(t)}</option>`).join('')}</select></div>
        <div class="field"><label for="cf-aud">Público</label><select id="cf-aud" data-keep>${VP.AUDIENCES.map(t => `<option${t === c.audience ? ' selected' : ''}>${esc(t)}</option>`).join('')}</select></div></div>
        <div class="field"><label for="cf-instr">Instruções do canal para a IA</label><textarea id="cf-instr" data-keep maxlength="1200" placeholder="Ex.: Notícias da região serrana. Linguagem simples. Nada de política partidária. Sempre fechar com a previsão do tempo.">${esc(c.instructions)}</textarea>
          <span class="hint">A IA segue estas regras em todos os programas, 24 horas por dia.</span></div></fieldset>
      <fieldset class="panel"><legend>Referências para a IA</legend><div id="refs-box">${refsList(refs)}</div>${refsForm()}</fieldset>
      <p class="err" id="cf-err" role="alert"></p>
      <div class="row-acts"><button class="btn pri" type="submit">${editing ? 'Salvar alterações' : 'Criar canal'}</button>${editing ? `<button class="btn" type="button" data-act="del-channel">${ico('trash')}Excluir canal</button>` : ''}</div>
    </form>`);
  const form = $('#ch-form');
  const color = () => { const r = $('input[name="cf-color"]:checked', form); return safeColor(UI.customColor || (r ? r.value : c.color)); };
  const prev = () => {
    const name = $('#cf-name').value.trim() || 'Nome do canal', ini = ($('#cf-initials').value.trim() || name.split(/\s+/).map(w => w[0]).join('').slice(0, 2)).toUpperCase();
    $('#ch-prev').innerHTML = `${avatar({ color: color(), initials: ini }, 'lg')}<span><b>${esc(name)}</b><span class="c-s">@${esc($('#cf-handle').value.trim() || 'endereco')}</span></span>`;
  };
  UI.customColor = null;
  form.addEventListener('input', e => { if (e.target.id === 'cf-color-x') { UI.customColor = e.target.value; $$('input[name="cf-color"]', form).forEach(r => { r.checked = false; }); } else if (e.target.name === 'cf-color') UI.customColor = null; prev(); });
  prev();
  form.onsubmit = e => {
    e.preventDefault();
    const err = m => { $('#cf-err').textContent = m; return false; };
    const name = $('#cf-name').value.trim(), handle = $('#cf-handle').value.trim().toLowerCase().replace(/^@/, '');
    if (name.length < 3) return err('O nome do canal precisa de pelo menos 3 letras.');
    if (!/^[a-z0-9_]{3,20}$/.test(handle)) return err('O endereço precisa ter de 3 a 20 letras minúsculas, números ou _.');
    if (VP.data.channels().some(x => x.handle === handle && (!ch || x.id !== ch.id))) return err('Esse endereço já existe. Escolha outro.');
    if (!editing && !canNew) return err(`Seu plano ${plan.name} permite ${plan.channels} ${plan.channels === 1 ? 'canal' : 'canais'}. Veja os planos no Studio.`);
    const data = { name, handle, desc: $('#cf-desc').value.trim(), color: color(), initials: ($('#cf-initials').value.trim() || name.split(/\s+/).map(w => w[0]).join('').slice(0, 2)).toUpperCase().slice(0, 3),
      presenter: $('#cf-presenter').value.trim() || 'IA do canal', tone: $('#cf-tone').value, pace: $('#cf-pace').value, audience: $('#cf-aud').value, instructions: $('#cf-instr').value.trim() };
    if (editing) { Object.assign(ch, data); toast('Canal atualizado.'); }
    else {
      const nc = Object.assign({ id: uid('c'), createdAt: Date.now(), followers: 0, refs: UI.refs.slice() }, data);
      S.channels.push(nc); UI.cur = nc.id; UI.refs = []; UI.newMode = false;
      notify(`Canal ${nc.name} criado. Agora crie o primeiro programa.`, '#studio-programas');
      toast('Canal criado.');
    }
    changed(); save();
    location.hash = editing ? '#studio' : '#studio-programas';
    return true;
  };
}

/* ---------- programas ---------- */
const maxMinutes = (plan, res) => Math.min(240, Math.floor(VP.windowCap(plan) / (6 * (VP.RES[res] || 1))));
function costPreview(fmt, dur, res, days, secs, perday) {
  const plan = Cr.plan(), per = plan.period === 'month' ? 'mês' : 'semana';
  if (!FMT[fmt].slot) return `<b>${VP.cost(secs || 30, res)} créditos</b> para gerar o spot uma vez. Depois ele entra nos intervalos ${perday || 1}× por dia sem custo extra.`;
  const ep = VP.cost(dur * 60, res), cap = VP.windowCap(plan), use = plan.period === 'month' ? ep * days * 4.3 : ep * days;
  let msg = `<b>${num(ep)} créditos por episódio</b> · cerca de ${num(Math.round(use))} por ${per}. `;
  if (ep > cap) msg += `<span class="err">Passa do teto da janela do plano ${esc(plan.name)} (${cap} créditos): aqui cada episódio pode ter até ${maxMinutes(plan, res)} min em ${esc(res)}.</span>`;
  else if (use > plan.credits) msg += `O plano ${esc(plan.name)} cobre ${Math.floor(plan.credits / ep)} episódio(s) inédito(s) por ${per}. Nos outros dias a grade passa reprises.`;
  else msg += `Cabe no plano ${esc(plan.name)}.`;
  return msg;
}
function programForm(p) {
  const ch = myChannel(), plan = Cr.plan();
  const f = p ? p.format : UI.fmt;
  const v = Object.assign({ name: '', desc: '', days: [1, 2, 3, 4, 5], start: '20:00', dur: Math.max(5, Math.min(FMT[f].def, maxMinutes(plan, '480p'))), res: '480p', topics: '', instructions: '', theme: 'land', secs: 30, perday: 6, brand: '', line: '', color: '#123f63', shape: 'cup', target: '' }, p || {});
  const slotProgs = S.programs.filter(x => x.channelId === ch.id && isSlot(x));
  return `<form class="form panel" id="pf" novalidate><h2>${p ? 'Editar programa' : 'Novo programa'}</h2>
    <div class="field"><span class="lbl">Formato</span><div class="fmt-grid">${VP.FORMAT_ORDER.map(k => `<label class="fmt"><input type="radio" name="pf-format" id="pf-f-${k}" data-keep value="${k}"${k === f ? ' checked' : ''}${p ? ' disabled' : ''}><span style="--dot:${FMT[k].color}"><b><i class="dot"></i>${FMT[k].label}</b><small>${esc(FMT[k].hint)}</small></span></label>`).join('')}</div></div>
    <div class="cols tight"><div class="field"><label for="pf-name">Nome</label><input id="pf-name" data-keep type="text" maxlength="60" value="${esc(v.name)}" placeholder="${FMT[f].slot ? 'Ex.: Jornal da Serra' : 'Ex.: Comercial da padaria'}"></div>
      <div class="field"><label for="pf-res">Resolução</label><select id="pf-res" data-keep>${Object.keys(VP.RES).map(r => `<option value="${r}"${r === v.res ? ' selected' : ''}${VP.RES[r] > VP.RES[plan.maxRes] ? ' disabled' : ''}>${r}${VP.RES[r] > 1 ? ` (custa ${VP.RES[r]}×)` : ''}${VP.RES[r] > VP.RES[plan.maxRes] ? ' · plano Plus ou maior' : ''}</option>`).join('')}</select></div></div>
    <div class="field"><label for="pf-desc">Descrição</label><textarea id="pf-desc" data-keep maxlength="300" placeholder="O que o público vai ver">${esc(v.desc)}</textarea></div>
    <div class="slot-only"${FMT[f].slot ? '' : ' hidden'}>
      <div class="field"><span class="lbl">Dias</span><div class="pills">${[1, 2, 3, 4, 5, 6, 0].map(d => `<label class="pill"><input type="checkbox" id="pf-d-${d}" data-keep value="${d}"${v.days.includes(d) ? ' checked' : ''}><span>${WEEK[d]}</span></label>`).join('')}</div></div>
      <div class="cols tight"><div class="field"><label for="pf-start">Começa às</label><input id="pf-start" data-keep type="time" value="${esc(v.start)}" step="300"></div>
        <div class="field"><label for="pf-dur">Duração (minutos)</label><input id="pf-dur" data-keep type="number" min="5" max="240" step="1" value="${v.dur}"><span class="hint">No plano ${esc(plan.name)}: até ${maxMinutes(plan, '480p')} min em 480p${plan.maxRes === '720p' ? ` ou ${maxMinutes(plan, '720p')} min em 720p` : ''}.</span></div>
        <div class="field doc-only"${f === 'documentario' ? '' : ' hidden'}><label for="pf-theme">Tema visual</label><select id="pf-theme" data-keep>${Object.entries(VP.DOC_THEMES).map(([k, l]) => `<option value="${k}"${k === v.theme ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select></div></div>
      <div class="field"><label for="pf-topics">Temas e quadros</label><input id="pf-topics" data-keep type="text" maxlength="200" value="${esc(v.topics)}" placeholder="Ex.: trânsito, clima, economia, esporte local"><span class="hint">A IA prioriza estes temas no espelho de cada episódio.</span></div></div>
    <div class="spot-only"${FMT[f].slot ? ' hidden' : ''}><div class="cols tight">
      <div class="field"><label for="pf-secs">Duração do spot</label><select id="pf-secs" data-keep>${[15, 20, 30, 60].map(s => `<option value="${s}"${s === +v.secs ? ' selected' : ''}>${s} segundos</option>`).join('')}</select></div>
      <div class="field"><label for="pf-perday">Vezes por dia nos intervalos</label><input id="pf-perday" data-keep type="number" min="1" max="24" value="${v.perday}"></div>
      <div class="field ad-only"${f === 'comercial' ? '' : ' hidden'}><label for="pf-brand">Marca anunciada</label><input id="pf-brand" data-keep type="text" maxlength="30" value="${esc(v.brand)}" placeholder="Ex.: Padaria Pão Quente"></div>
      <div class="field ad-only"${f === 'comercial' ? '' : ' hidden'}><label for="pf-line">Frase do comercial</label><input id="pf-line" data-keep type="text" maxlength="40" value="${esc(v.line)}" placeholder="Ex.: Pão saindo a toda hora"></div>
      <div class="field ad-only"${f === 'comercial' ? '' : ' hidden'}><label for="pf-shape">Produto em cena</label><select id="pf-shape" data-keep>${Object.entries(VP.SHAPES).map(([k, l]) => `<option value="${k}"${k === v.shape ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select></div>
      <div class="field ad-only"${f === 'comercial' ? '' : ' hidden'}><label for="pf-color">Cor da marca</label><input id="pf-color" data-keep type="color" value="${esc(safeColor(v.color))}"></div>
      <div class="field promo-only"${f === 'chamada' ? '' : ' hidden'}><label for="pf-target">Programa divulgado</label><select id="pf-target" data-keep>${slotProgs.length ? slotProgs.map(x => `<option value="${esc(x.id)}"${x.id === v.target ? ' selected' : ''}>${esc(x.name)}</option>`).join('') : '<option value="">Crie um programa antes</option>'}</select></div></div></div>
    <div class="field"><label for="pf-instr">Instruções específicas para a IA</label><textarea id="pf-instr" data-keep maxlength="800" placeholder="Ex.: Abrir sempre com o trânsito. Entrevista no segundo bloco.">${esc(v.instructions)}</textarea></div>
    <p class="cost" id="pf-cost" aria-live="polite"></p><p class="err" id="pf-err" role="alert"></p>
    <div class="row-acts"><button class="btn pri" type="submit">${p ? 'Salvar programa' : FMT[f].slot ? 'Criar programa' : 'Gerar spot'}</button>${p ? '<button class="btn" type="button" data-act="cancel-edit">Cancelar</button>' : ''}</div></form>`;
}
function viewStudioPrograms() {
  const ch = myChannel();
  if (!ch) return gate('studio-programas', 'Para criar programas, comerciais e chamadas, crie o canal primeiro.');
  const progs = S.programs.filter(p => p.channelId === ch.id), plan = Cr.plan();
  const editing = UI.edit && progs.find(p => p.id === UI.edit);
  shell('studio-programas', `<div class="page-h"><h1>Programas de ${esc(ch.name)}</h1><p>${progs.length} de ${plan.programs} no plano ${esc(plan.name)}. Programas entram na grade; comerciais e chamadas entram nos intervalos.</p></div>
    ${progs.length ? `<div class="plist">${progs.map(p => `<div class="prow">${fmtChip(p.format)}<span class="pr-main"><b>${esc(p.name)}</b><span class="c-s">${isSlot(p) ? `${p.days.map(d => WEEK[d]).join(', ')} · ${esc(p.start)} · ${fmtMin(p.dur)} · ${esc(p.res)} · ${num(VP.cost(p.dur * 60, p.res))} créditos por episódio` : `${p.secs} s · ${p.perday}× por dia · ${esc(p.res)}`}</span></span>
      <span class="row-acts">${isSlot(p) ? `<a class="btn" href="#programa-${esc(p.id)}">Ver</a>` : ''}<button class="ib" data-act="edit-prog" data-id="${esc(p.id)}" aria-label="Editar ${esc(p.name)}">${ico('edit')}</button><button class="ib" data-act="del-prog" data-id="${esc(p.id)}" aria-label="Excluir ${esc(p.name)}">${ico('trash')}</button></span></div>`).join('')}</div>`
      : '<p class="lead">Nenhum programa ainda. Comece por um telejornal curto: 10 minutos em 480p custam 60 créditos.</p>'}
    ${programForm(editing || null)}`);
  bindProgramForm(ch, editing || null);
}
function bindProgramForm(ch, p) {
  const form = $('#pf');
  if (!form) return;
  const fmt = () => (p ? p.format : ($('input[name="pf-format"]:checked', form) || {}).value || 'telejornal');
  const days = () => $$('.pills input:checked', form).map(i => +i.value).sort();
  const upd = () => {
    const f = fmt(), slot = FMT[f].slot;
    $('.slot-only', form).hidden = !slot; $('.spot-only', form).hidden = slot;
    $$('.ad-only', form).forEach(el => { el.hidden = f !== 'comercial'; }); $$('.promo-only', form).forEach(el => { el.hidden = f !== 'chamada'; });
    $$('.doc-only', form).forEach(el => { el.hidden = f !== 'documentario'; });
    $('button[type="submit"]', form).textContent = p ? 'Salvar programa' : slot ? 'Criar programa' : 'Gerar spot';
    $('#pf-cost').innerHTML = costPreview(f, +$('#pf-dur').value || 0, $('#pf-res').value, days().length, +$('#pf-secs').value, +$('#pf-perday').value);
  };
  form.addEventListener('input', upd); form.addEventListener('change', upd);
  $$('input[name="pf-format"]', form).forEach(r => r.addEventListener('change', () => {
    UI.fmt = r.value;
    const d = $('#pf-dur'); if (!p && FMT[r.value].slot) d.value = Math.max(5, Math.min(FMT[r.value].def, maxMinutes(Cr.plan(), $('#pf-res').value)));
  }));
  upd();
  form.onsubmit = e => {
    e.preventDefault();
    const err = m => { $('#pf-err').textContent = m; return false; };
    const f = fmt(), slot = FMT[f].slot, plan = Cr.plan();
    const name = $('#pf-name').value.trim(), res = $('#pf-res').value;
    if (name.length < 3) return err('Dê um nome com pelo menos 3 letras.');
    if (VP.RES[res] > VP.RES[plan.maxRes]) return err(`O plano ${plan.name} gera até ${plan.maxRes}.`);
    const mineCount = S.programs.filter(x => x.channelId === ch.id).length;
    if (!p && mineCount >= plan.programs) return err(`Seu plano ${plan.name} permite ${plan.programs} programas e spots por canal.`);
    const base = { name, desc: $('#pf-desc').value.trim(), res, instructions: $('#pf-instr').value.trim() };
    if (slot) {
      const ds = days(), start = $('#pf-start').value, dur = Math.round(+$('#pf-dur').value);
      if (!ds.length) return err('Escolha pelo menos um dia.');
      if (!/^\d\d:\d\d$/.test(start)) return err('Informe o horário de início.');
      if (!(dur >= 5 && dur <= 240)) return err('A duração vai de 5 a 240 minutos.');
      const s0 = hmToMin(start), s1 = s0 + dur;
      if (s1 > 1440) return err('O programa precisa terminar até meia-noite.');
      const clash = S.programs.find(x => x.channelId === ch.id && isSlot(x) && (!p || x.id !== p.id) && x.days.some(d => ds.includes(d)) && hmToMin(x.start) < s1 && s0 < hmToMin(x.start) + x.dur);
      if (clash) return err(`Choca com ${clash.name} (${clash.start}, ${fmtMin(clash.dur)}). Mude o horário ou os dias.`);
      if (VP.cost(dur * 60, res) > VP.windowCap(plan)) return err(`Cada episódio custaria ${VP.cost(dur * 60, res)} créditos, acima do teto da janela (${VP.windowCap(plan)}). Diminua a duração ou suba de plano.`);
      Object.assign(base, { days: ds, start, dur, topics: $('#pf-topics').value.trim(), theme: f === 'documentario' ? $('#pf-theme').value : '' });
    } else {
      const secs = +$('#pf-secs').value, perday = clamp(Math.round(+$('#pf-perday').value || 1), 1, 24);
      Object.assign(base, { secs, perday });
      if (f === 'comercial') Object.assign(base, { brand: $('#pf-brand').value.trim() || name, line: $('#pf-line').value.trim(), shape: $('#pf-shape').value, color: safeColor($('#pf-color').value) });
      else { const target = $('#pf-target').value; if (!target) return err('Crie um programa antes: a chamada divulga um programa do canal.'); base.target = target; }
    }
    if (p) { Object.assign(p, base); p.v = (p.v || 0) + 1; toast('Programa atualizado. Vale para os próximos episódios.'); UI.edit = null; }
    else {
      const np = Object.assign({ id: uid('p'), channelId: ch.id, format: f, createdAt: Date.now() }, base);
      if (!slot) {
        const cost = VP.cost(base.secs, res), r = Cr.spend(cost, `Spot gerado: ${name}`);
        if (!r.ok) return err(`${reasonText(r.reason)} Este spot custa ${cost} créditos.`);
        notify(`A IA gerou o spot ${name}. Ele já entra nos intervalos de ${ch.name}.`, '#canal-' + ch.id);
      } else notify(`Programa ${name} criado. A IA gera cada episódio 2 horas antes de ir ao ar.`, '#programa-' + np.id);
      S.programs.push(np);
      toast(slot ? 'Programa criado.' : 'Spot gerado.');
    }
    changed(); tickGen(); save(); render();
    return true;
  };
}

/* ---------- grade 24h ---------- */
function viewStudioGrid() {
  const ch = myChannel();
  if (!ch) return gate('studio-grade', 'A grade de 24 horas nasce junto com o canal.');
  const now = Date.now(), dk = dateKey(addDays(new Date(now), UI.day));
  const slots = B.daySlots(ch, dk);
  const tot = { prog: 0, rep: 0, nocred: 0, other: 0 };
  let need = 0;
  for (const s of slots) {
    const m = s.end - s.start;
    if (s.kind === 'programa') {
      const ep = B.episodeById(s.epId), st = ep && epStatus(ep, now);
      if (st && (st.k === 'nocred' || st.k === 'missed')) tot.nocred += m; else tot.prog += m;
      if (ep && !S.gen[ep.id]) need += VP.cost(ep.dur, ep.program.res);
    } else if (s.kind === 'reprise') tot.rep += m; else tot.other += m;
  }
  const pc = m => (m / 14.4).toFixed(1);
  shell('studio-grade', `<div class="page-h"><h1>Grade 24h</h1><p>A IA preenche o dia inteiro: programas inéditos nos horários marcados, reprises do que já foi gerado, intervalos com comerciais e chamadas e a vitrine do canal.</p></div>
    <div class="row-acts seg" role="group" aria-label="Dia">${[-1, 0, 1].map(d => `<button class="btn ${UI.day === d ? 'on' : ''}" data-act="day" data-d="${d}">${esc(dayLabel(dateKey(addDays(new Date(now), d)), now))}</button>`).join('')}</div>
    <div class="panel"><div class="cov big-cov"><i class="c-ok" style="width:${pc(tot.prog)}%"></i><i class="c-bad" style="width:${pc(tot.nocred)}%"></i><i class="c-rep" style="width:${pc(tot.rep)}%"></i><i class="c-oth" style="width:${pc(tot.other)}%"></i></div>
      <ul class="legend"><li><i class="c-ok"></i>Inédito ${fmtMin(tot.prog)}</li><li><i class="c-bad"></i>Sem créditos ${fmtMin(tot.nocred)}</li><li><i class="c-rep"></i>Reprise ${fmtMin(tot.rep)}</li><li><i class="c-oth"></i>Vitrine e intervalos ${fmtMin(tot.other)}</li></ul>
      <p class="c-s">${need ? `Os episódios ainda não gerados deste dia custam ${num(need)} créditos. Você tem ${num(S.cr.balance)}.` : 'Todos os episódios deste dia já foram processados pela IA.'}</p></div>
    <div class="grade" id="grade-list">${gradeRows(ch, dk, now, true)}</div>`);
  const rows = slots.map(s => ({ 'Início': minToHM(s.start), 'Fim': minToHM(s.end % 1440), 'Tipo': s.kind, 'Título': slotTitle(s) }));
  const onExport = e => { try { e.detail.setRows('#grade-list', rows); } catch (x) { /* ok */ } };
  addEventListener('claude:export', onExport);
  onCleanup(() => removeEventListener('claude:export', onExport));
}

/* ---------- cérebro da IA ---------- */
function channelPackage(ch) {
  const progs = S.programs.filter(p => p.channelId === ch.id);
  return {
    schema: 'visionplay.channel/1', app_version: VP.VERSION, exported_at: new Date().toISOString(), plan: S.plan, lead_time_min: VP.LEAD_MIN,
    timezone: (() => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || ''; } catch (e) { return ''; } })(),
    channel: { id: ch.id, name: ch.name, handle: ch.handle, description: ch.desc || '', color: ch.color, initials: ch.initials, presenter: ch.presenter || '', tone: ch.tone || '',
      pace: ch.pace || '', audience: ch.audience || '', instructions: ch.instructions || '',
      references: (ch.refs || []).map(r => ({ title: r.title, category: r.cat, kind: r.kind, license: r.license, url: r.url || '' })) },
    programs: progs.filter(isSlot).map(p => ({ id: p.id, name: p.name, format: p.format, description: p.desc || '', days: p.days, start: p.start, duration_min: p.dur, resolution: p.res,
      topics: p.topics || '', instructions: p.instructions || '', theme: p.theme || '', rev: p.v || 0, created_at: p.createdAt || 0 })),
    spots: progs.filter(p => !isSlot(p)).map(p => ({ id: p.id, name: p.name, format: p.format, seconds: p.secs, per_day: p.perday, resolution: p.res,
      brand: p.brand || '', line: p.line || '', color: p.color || '', shape: p.shape || '', target: p.target || '', created_at: p.createdAt || 0 })),
  };
}
function viewStudioAI() {
  const ch = myChannel();
  if (!ch) return gate('studio-ia', 'O cérebro da IA aprende com as instruções e referências de cada canal.');
  const counts = {};
  for (const r of ch.refs) counts[r.cat] = (counts[r.cat] || 0) + 1;
  const total = ch.refs.length, slug = ch.handle || 'canal';
  const steps = [
    ['Instruções do canal', !!ch.instructions, 'Regras que a IA segue em todos os programas.'],
    ['Referências com licença', total >= 3, `${total} de pelo menos 3 para começar. Para treinar bem, dezenas por categoria.`],
    ['Exportar o pacote do canal', false, 'Baixe o arquivo JSON e coloque na pasta do VisionEngine.'],
    ['Treinar o VAE e o DiT na sua GPU', false, 'Primeiro com dados de demonstração, depois com as suas referências.'],
    ['Ajuste fino do canal (LoRA)', false, 'Ensina o estilo do seu canal sem treinar tudo de novo. Dá para repetir toda semana.'],
    ['Worker 24 horas', false, 'Gera cada episódio 2 horas antes e publica em HLS para o VisionPlay.'],
  ];
  const cmds = [
    '# 1. Conferir a máquina e o pacote do canal',
    'python -m visionengine gpu',
    `python -m visionengine validate canal-${slug}.json`,
    `python -m visionengine schedule canal-${slug}.json`,
    `python -m visionengine credits --plan ${S.plan} --simulate canal-${slug}.json`,
    'python -m visionengine smoke',
    '# 2. Treinar o VAE e o DiT (a config sai do comando gpu)',
    'python -m visionengine train-vae --config configs/train/vae_gpu8gb.yaml',
    'python -m visionengine train-dit --config configs/train/dit_gpu8gb.yaml',
    '# 3. Ajuste fino do canal (LoRA) e worker 24 horas',
    `python -m visionengine train-dit --config configs/train/dit_gpu8gb.yaml --channel canal-${slug}.json`,
    `python -m visionengine worker canal-${slug}.json --dry-run --once`,
    `python -m visionengine worker canal-${slug}.json --model runs/canal-${slug}`,
  ].join('\n');
  shell('studio-ia', `<div class="page-h"><h1>Cérebro da IA</h1><p>Personalização, instruções e referências de ${esc(ch.name)}. É daqui que sai o material para treinar o VisionEngine.</p></div>
    <div class="cols">
      <div class="panel"><h2>Personalidade</h2><dl class="kv"><dt>Apresentador</dt><dd>${esc(ch.presenter)}</dd><dt>Tom</dt><dd>${esc(ch.tone)}</dd><dt>Ritmo</dt><dd>${esc(ch.pace)}</dd><dt>Público</dt><dd>${esc(ch.audience)}</dd></dl><a class="btn" href="#studio-canal">${ico('edit')}Editar</a></div>
      <div class="panel"><h2>Instruções do canal</h2><div class="field"><label class="sr" for="ai-instr">Instruções</label><textarea id="ai-instr" data-keep maxlength="1200">${esc(ch.instructions || '')}</textarea></div><button class="btn pri" data-act="save-instr">Salvar instruções</button></div>
    </div>
    <section class="sec"><div class="sec-h"><h2>Referências por categoria</h2><span class="hint">${total} no total</span></div>
      <div class="bars">${VP.FORMAT_ORDER.map(f => { const n = counts[f] || 0; return `<div class="bar-row"><span>${FMT[f].plural}</span><div class="meter"><i style="width:${Math.min(100, n / 50 * 100).toFixed(1)}%;background:${FMT[f].color}"></i></div><b>${n} de 50</b></div>`; }).join('')}</div>
      <p class="c-s">50 referências por categoria é uma meta inicial. Quanto mais exemplos bons e legendados, melhor a IA fica.</p>
      <div class="panel"><div id="refs-box">${refsList(ch.refs)}</div>${refsForm()}</div></section>
    <section class="sec"><h2>Caminho do treino</h2><ol class="steps check">${steps.map(([t, done, d]) => `<li class="${done ? 'done' : ''}"><b>${esc(t)}</b><span class="c-s">${esc(d)}</span></li>`).join('')}</ol></section>
    <section class="sec"><h2>Pacote do canal para o VisionEngine</h2><p>O arquivo segue o formato <code>visionplay.channel/1</code>, o mesmo que o motor valida.</p>
      <div class="row-acts"><button class="btn pri" data-act="export">${ico('download')}Baixar canal-${esc(slug)}.json</button><button class="btn" data-act="copy-json">${ico('copy')}Copiar JSON</button></div>
      <div class="code"><div class="code-h"><span>Comandos no seu computador</span><button class="btn" data-act="copy-cmds">${ico('copy')}Copiar</button></div><pre><code>${esc(cmds)}</code></pre></div></section>`);
  UI.cmds = cmds;
}

/* ---------- planos e créditos ---------- */
function viewStudioPlans() {
  Cr.refresh();
  const cur = S.plan, now = Date.now(), ok = verifyLedger();
  const costs = [['Chamada de 20 s', 20], ['Comercial de 30 s', 30], ['Matéria de 2 min', 120], ['Telejornal de 10 min', 600], ['Telejornal de 30 min', 1800], ['Documentário de 45 min', 2700]];
  const coolLeft = Math.max(0, S.simAt + 5 * 60000 - now);
  shell('studio-planos', `<div class="page-h"><h1>Planos e créditos</h1><p>1 crédito gera 10 segundos de vídeo em 480p. Em 720p custa o dobro. A janela de uso limita quanto dá para gastar de uma vez e renova a cada 5 a 10 horas.</p></div>
    <div class="notice">${ico('shield')}<span><b>Pagamentos desligados no Beta.</b> Os valores abaixo são a proposta para o lançamento. Para testar os limites, use “Simular este plano”: nada é cobrado.</span></div>
    <div class="plans">${VP.PLAN_ORDER.map(id => { const p = VP.PLANS[id], isCur = id === cur; return `<div class="plan${isCur ? ' cur' : ''}"><div class="sec-h"><h2>${esc(p.name)}</h2>${isCur ? '<span class="chip acc">Seu plano</span>' : ''}</div>
      <p class="price">${brl(p.price)}${p.price ? '<small>/mês</small>' : ''}</p>
      <ul><li><b>${num(p.credits)}</b> créditos por ${p.period === 'month' ? 'mês' : 'semana'}</li><li>Janela de uso de <b>${p.window} h</b>, até ${p.windowPct}% dos créditos (${num(VP.windowCap(p))})</li>
        <li>Emergência: <b>${num(p.emergency)}</b> créditos por semana</li><li>${p.channels} ${p.channels === 1 ? 'canal' : 'canais'} · ${p.programs} programas por canal</li><li>Até ${p.maxRes}</li></ul>
      <button class="btn" disabled title="Pagamentos desligados no Beta">Assinar (desligado no Beta)</button>
      ${isCur ? '' : `<button class="btn pri" data-act="sim-plan" data-id="${id}"${coolLeft ? ' disabled' : ''}>Simular este plano</button>`}</div>`; }).join('')}</div>
    ${coolLeft ? `<p class="c-s">Antifraude: a próxima troca de plano libera às ${hm(S.simAt + 5 * 60000)}.</p>` : ''}
    <div class="cols">${creditsPanel(false)}
      <div class="panel"><h2>Quanto custa</h2><table class="stack"><thead><tr><th>Conteúdo</th><th>480p</th><th>720p</th></tr></thead><tbody>${costs.map(([l, s]) => `<tr><td>${l}</td><td>${num(VP.cost(s, '480p'))}</td><td>${num(VP.cost(s, '720p'))}</td></tr>`).join('')}</tbody></table>
        <p class="c-s">Um canal de 24 horas mistura inéditos, reprises, intervalos e vitrine. Os créditos pagam só o que é inédito.</p></div></div>
    <section class="sec"><div class="sec-h"><h2>Regras antifraude</h2></div><div class="rules">${VP.FRAUD_RULES.map(([t, d]) => `<div class="rule">${ico('shield')}<span><b>${esc(t)}</b><span class="c-s">${esc(d)}</span></span></div>`).join('')}</div>
      <div class="panel verify"><h3>Verificação deste aparelho</h3><dl class="kv"><dt>Impressão do aparelho</dt><dd><code id="dev-hash">calculando…</code></dd><dt>Contas Free aqui</dt><dd>1 de 1 permitida</dd>
        <dt>Registro de créditos</dt><dd>${ok && !S.frozen ? `<span class="chip ok">Íntegro</span> ${S.ledger.length} movimentos encadeados` : '<span class="chip bad">Alterado</span> créditos congelados'}</dd></dl>
        ${S.frozen ? '<button class="btn" data-act="restore">Restaurar registro (saldo zerado até a renovação)</button>' : ''}
        <p class="c-s">Num site sem servidor essas regras são uma demonstração. A proteção de verdade roda no servidor, com o módulo de créditos do VisionEngine.</p></div></section>
    <section class="sec"><h2>Registro de créditos</h2><div class="scroll"><table class="ledger"><thead><tr><th>Quando</th><th>Movimento</th><th>Créditos</th><th>Saldo</th><th>Hash</th></tr></thead><tbody>
      ${S.ledger.slice(-25).reverse().map(e => `<tr><td>${esc(dayLabel(dateKey(new Date(e.ts)), now))} ${hm(e.ts)}</td><td>${esc(e.note)}</td><td class="${e.amount < 0 ? 'neg' : 'pos'}">${e.amount > 0 ? '+' : ''}${num(e.amount)}</td><td>${num(e.bal)}</td><td><code>${esc(e.hash.slice(0, 10))}</code></td></tr>`).join('')}</tbody></table></div></section>`);
  const devStr = [navigator.userAgent, screen.width + 'x' + screen.height, Intl.DateTimeFormat().resolvedOptions().timeZone, navigator.language, S.deviceId].join('|');
  const el = $('#dev-hash'); if (el) el.textContent = sha256(devStr).slice(0, 16);
  const ae = $('#auto-em'); if (ae) ae.onchange = () => { S.autoEmerg = ae.checked; save(); toast(ae.checked ? 'Emergência automática ligada.' : 'Emergência automática desligada.'); };
}

/* ================= cabeçalho, notificações e ações ================= */
function updateHeader(h) {
  const studio = h.startsWith('studio');
  $('#logo-name').textContent = studio ? 'VisionStudio' : 'VisionPlay';
  document.body.classList.toggle('in-studio', studio);
  $$('[data-nav]').forEach(a => a.classList.toggle('on', a.dataset.nav === h));
  const sb = $('#studio-btn');
  if (sb.dataset.mode !== String(studio)) {
    sb.dataset.mode = String(studio);
    sb.href = studio ? '#inicio' : '#studio';
    $('.sb-i', sb).innerHTML = ico(studio ? 'play' : 'cam');
    $('.lbl-t', sb).textContent = studio ? 'VisionPlay' : 'VisionStudio';
    sb.setAttribute('aria-label', studio ? 'Voltar ao VisionPlay' : 'Abrir o VisionStudio');
  }
  const pc = $('#planchip'); pc.textContent = `${Cr.plan().name} · ${num(S.cr.balance)} créditos`;
  updateBell();
}
function updateBell() {
  const n = S.notifs.filter(x => !x.read).length, b = $('#bell-n');
  if (!b) return;
  b.hidden = !n; b.textContent = n > 9 ? '9+' : String(n);
  $('#bell').setAttribute('aria-label', n ? `Notificações, ${n} novas` : 'Notificações');
  if (!$('#np').hidden) drawNotifs();
}
function drawNotifs() {
  const now = Date.now();
  $('#np-list').innerHTML = S.notifs.length ? S.notifs.slice(0, 30).map(n => `<li class="${n.read ? '' : 'new'}"><a href="${esc(n.href || '#inicio')}" data-act="notif" data-id="${esc(n.id)}"><span>${esc(n.text)}</span><small>${esc(rel(n.ts, now))}</small></a></li>`).join('')
    : '<li class="np-empty">Nada por enquanto. Siga canais para receber avisos.</li>';
}
function toggleNotifs(open) {
  const np = $('#np'), show = open !== undefined ? open : np.hidden;
  np.hidden = !show; $('#bell').setAttribute('aria-expanded', String(show));
  if (show) drawNotifs();
}
function toggleIn(list, id) { const i = list.indexOf(id); if (i >= 0) list.splice(i, 1); else list.push(id); return i < 0; }
document.addEventListener('click', async e => {
  const np = $('#np');
  if (!np.hidden && !e.target.closest('#np') && !e.target.closest('#bell')) toggleNotifs(false);
  const a = e.target.closest('[data-act]');
  if (!a) return;
  const act = a.dataset.act, id = a.dataset.id;
  if (act === 'skip') { view.focus(); return; }
  if (act === 'follow') {
    const on = toggleIn(S.follows, id), ch = VP.data.channel(id);
    if (on && ch) notify(`Você agora segue ${ch.name}. Vamos avisar quando entrar ao vivo e quando houver episódio novo.`, '#canal-' + id);
    save(); toast(on ? 'Seguindo o canal.' : 'Você deixou de seguir.');
    $$(`[data-act="follow"][data-id="${CSS.escape(id)}"]`).forEach(b => { b.classList.toggle('on', on); b.classList.toggle('pri', !on); b.innerHTML = on ? ico('check') + 'Seguindo' : ico('plus') + (b.closest('.chcard') ? 'Seguir' : 'Seguir canal'); });
  } else if (act === 'like' || act === 'save') {
    const on = toggleIn(act === 'like' ? S.likes : S.saves, id);
    save(); toast(act === 'like' ? (on ? 'Você marcou Gostei.' : 'Gostei removido.') : (on ? 'Salvo para ver depois.' : 'Removido dos salvos.'));
    a.classList.toggle('on', on);
    if (act === 'save') a.innerHTML = ico('save') + (on ? 'Salvo' : 'Salvar');
    else if (a.textContent.includes('·')) { const n = parseInt(a.textContent.split('·')[1].replace(/\D/g, ''), 10) + (on ? 1 : -1); a.innerHTML = `${ico('like')}Gostei · ${num(n)}`; }
  } else if (act === 'remind') {
    if (!S.reminders.includes(id)) { S.reminders.push(id); save(); }
    a.innerHTML = ico('bell') + 'Lembrete ativado'; toast('Vamos avisar quando começar.');
  } else if (act === 'share') copy(location.href, 'Link copiado.');
  else if (act === 'seek') { if (UI.player) UI.player.seekTo(+a.dataset.t); }
  else if (act === 'rail') { const r = a.parentElement.querySelector('.rail'); r.scrollBy({ left: +a.dataset.dir * r.clientWidth * 0.85, behavior: REDUCED ? 'auto' : 'smooth' }); }
  else if (act === 'notif') { const n = S.notifs.find(x => x.id === id); if (n) { n.read = 1; save(); } toggleNotifs(false); }
  else if (act === 'read-all') { S.notifs.forEach(n => { n.read = 1; }); save(); updateBell(); }
  else if (act === 'quick-promo') quickPromo();
  else if (act === 'day') { UI.day = +a.dataset.d; render(); }
  else if (act === 'edit-prog') { UI.edit = id; render(); $('#pf') && $('#pf').scrollIntoView({ behavior: REDUCED ? 'auto' : 'smooth' }); }
  else if (act === 'cancel-edit') { UI.edit = null; render(); }
  else if (act === 'del-prog') {
    const p = S.programs.find(x => x.id === id);
    if (p && await ask('Excluir programa?', `${p.name} sai da grade a partir de agora. Episódios já exibidos deixam de aparecer.`, 'Excluir')) {
      S.programs = S.programs.filter(x => x.id !== id && x.target !== id); changed(); save(); render(); toast('Programa excluído.');
    }
  } else if (act === 'del-channel') {
    const ch = myChannel();
    if (ch && await ask('Excluir canal?', `${ch.name} e todos os programas dele serão apagados deste navegador. Créditos já usados não voltam.`, 'Excluir canal')) {
      S.channels = S.channels.filter(c => c.id !== ch.id); S.programs = S.programs.filter(p => p.channelId !== ch.id); S.follows = S.follows.filter(x => x !== ch.id);
      UI.cur = null; changed(); save(); location.hash = '#studio'; toast('Canal excluído.');
    }
  } else if (act === 'new-channel') {
    if (S.channels.length >= Cr.plan().channels) { toast(`Seu plano permite ${Cr.plan().channels} ${Cr.plan().channels === 1 ? 'canal' : 'canais'}.`); return; }
    UI.newMode = true; UI.refs = []; render(); window.scrollTo(0, 0);
  } else if (act === 'cancel-new') { UI.newMode = false; UI.refs = []; render();
  } else if (act === 'ref-add') {
    const r = readRef();
    if (!r) return;
    const ch = UI.newMode ? null : myChannel(), list = ch ? ch.refs : UI.refs;
    list.push(r); if (ch) { changed(); save(); }
    $('#refs-box').innerHTML = refsList(list); toast('Referência adicionada.');
  } else if (act === 'ref-del') {
    const ch = UI.newMode ? null : myChannel(), list = ch ? ch.refs : UI.refs;
    list.splice(+a.dataset.i, 1); if (ch) { changed(); save(); }
    $('#refs-box').innerHTML = refsList(list);
  } else if (act === 'save-instr') {
    const ch = myChannel(); ch.instructions = $('#ai-instr').value.trim(); changed(); save(); toast('Instruções salvas. Valem para os próximos episódios.');
  } else if (act === 'export') { const ch = myChannel(); download(`canal-${ch.handle || 'canal'}.json`, JSON.stringify(channelPackage(ch), null, 2)); }
  else if (act === 'copy-json') copy(JSON.stringify(channelPackage(myChannel()), null, 2), 'JSON do canal copiado.');
  else if (act === 'copy-cmds') copy(UI.cmds || '', 'Comandos copiados.');
  else if (act === 'sim-plan') simulatePlan(id);
  else if (act === 'restore') {
    if (await ask('Restaurar o registro?', 'O registro de créditos começa de novo e o saldo fica zerado até a próxima renovação. É assim que a plataforma trata alterações fora do app.', 'Restaurar')) {
      S.ledger = []; S.cr.balance = 0; S.frozen = false; ledger('restore', 0, 'Registro restaurado após verificação: saldo zerado até a renovação'); save(); render();
    }
  }
});
function quickPromo() {
  const ch = myChannel();
  if (!ch) return;
  const progs = S.programs.filter(p => p.channelId === ch.id && isSlot(p));
  if (!progs.length) { toast('Crie um programa primeiro: a chamada divulga um programa do canal.'); location.hash = '#studio-programas'; return; }
  if (S.programs.filter(x => x.channelId === ch.id).length >= Cr.plan().programs) { toast(`Seu plano permite ${Cr.plan().programs} programas e spots por canal.`); return; }
  const target = progs[Math.floor(Math.random() * progs.length)], cost = VP.cost(20, '480p');
  const r = Cr.spend(cost, `Chamada gerada: ${target.name}`);
  if (!r.ok) { toast(reasonText(r.reason)); render(); return; }
  S.programs.push({ id: uid('p'), channelId: ch.id, name: `Chamada: ${target.name}`, format: 'chamada', target: target.id, secs: 20, perday: 6, res: '480p', desc: '', instructions: '', createdAt: Date.now() });
  notify(`A IA gerou uma chamada para ${target.name}. Ela já aparece nos intervalos.`, '#canal-' + ch.id);
  changed(); save(); render(); toast(r.emergency ? 'Chamada gerada com crédito de emergência.' : 'Chamada gerada: 2 créditos.');
}
function simulatePlan(id) {
  const now = Date.now();
  if (now - S.simAt < 5 * 60000) { toast(`Antifraude: a próxima troca libera às ${hm(S.simAt + 5 * 60000)}.`); return; }
  if (S.frozen) { toast('Créditos congelados: restaure o registro antes.'); return; }
  const p = VP.PLANS[id];
  S.plan = id; S.simAt = now;
  S.cr = { balance: p.credits, periodStart: now, win: { start: 0, used: 0 }, em: { week: weekKey(now), used: 0 } };
  ledger('sim', p.credits, `Simulação Beta: plano ${p.name}, sem cobrança`);
  notify(`Simulação ativada: plano ${p.name} com ${num(p.credits)} créditos. Nenhuma cobrança foi feita.`, '#studio-planos');
  save(); render(); toast(`Plano ${p.name} simulado.`);
}

/* busca e notificações do topo */
$('#search-form').addEventListener('submit', e => { e.preventDefault(); UI.q = $('#q').value; if (location.hash === '#busca') render(); else location.hash = '#busca'; });
$('#q').addEventListener('input', () => { UI.q = $('#q').value; if (location.hash === '#busca') { clearTimeout(UI.qt); UI.qt = setTimeout(render, 250); } });
$('#s-open').addEventListener('click', () => { $('#top').classList.add('s-on'); $('#q').focus(); });
$('#s-close').addEventListener('click', () => { $('#top').classList.remove('s-on'); });
$('#bell').addEventListener('click', () => toggleNotifs());
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('#np').hidden) { toggleNotifs(false); $('#bell').focus(); }
  const r = e.target.closest && e.target.closest('.rail');
  if (r && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) { e.preventDefault(); r.scrollBy({ left: (e.key === 'ArrowRight' ? 1 : -1) * r.clientWidth * 0.85, behavior: REDUCED ? 'auto' : 'smooth' }); }
});
window.addEventListener('hashchange', () => { UI.newMode = false; render(); window.scrollTo(0, 0); view.focus({ preventScroll: true }); });

const ROUTES = [
  [/^inicio$/, viewHome], [/^ao-vivo$/, viewLive], [/^categoria-([a-z]+)$/, viewCategory], [/^canal-([\w-]+)$/, viewChannel],
  [/^programa-([\w-]+)$/, viewProgram], [/^assistir-([\w-]+)$/, viewWatch], [/^seguindo$/, viewFollowing], [/^salvos$/, viewSaved],
  [/^busca$/, viewSearch], [/^sobre$/, viewAbout], [/^studio$/, viewStudio], [/^studio-canal$/, viewStudioChannel],
  [/^studio-programas$/, viewStudioPrograms], [/^studio-grade$/, viewStudioGrid], [/^studio-ia$/, viewStudioAI], [/^studio-planos$/, viewStudioPlans],
];

/* ================= início ================= */
function tick() {
  const a = Cr.refresh(), b = tickGen();
  tickNotifs();
  if (a || b) save();
  updateHeader(location.hash.slice(1) || 'inicio');
}
function start(data) {
  data = data || {};
  if (data.ui && typeof data.ui === 'object') { UI.q = String(data.ui.q || ''); UI.day = clamp(+data.ui.day || 0, -1, 1); UI.fmt = FMT[data.ui.fmt] ? data.ui.fmt : 'telejornal'; UI.cur = data.ui.cur || null; UI.edit = data.ui.edit || null; }
  if (data.d && typeof data.d === 'object') pendingDrafts = data.d;
  if (data.ui && data.ui.newMode) UI.newMode = true;
  if (typeof data.h === 'string' && /^#[a-z0-9-]+$/.test(data.h) && !location.hash) { try { history.replaceState(null, '', data.h); } catch (e) { /* segue no início */ } }
  if (UI.q) $('#q').value = UI.q;
  Cr.init();
  if (!verifyLedger() && !S.frozen) { S.frozen = true; notify('O registro de créditos foi alterado fora do app. Os créditos ficaram congelados.', '#studio-planos'); }
  if (!S.notifs.length) notify(`Bem-vindo ao VisionPlay Beta v${VP.VERSION}, ${VP.CODENAME}. Explore os canais ou crie o seu no VisionStudio.`, '#studio');
  Cr.refresh(); tickGen(); tickNotifs();
  render();
  setInterval(tick, 30000);
  DB.init(); Room.init(); Dl.get();
  document.addEventListener('visibilitychange', () => { if (!document.hidden) tick(); });
}
const hot = window.claude && window.claude.hot;
if (hot && typeof hot.snapshot === 'function') {
  hot.snapshot(() => {
    const d = {};
    for (const el of $$('#view [data-keep]')) if (el.id) d[el.id] = (el.type === 'checkbox' || el.type === 'radio') ? el.checked : el.value;
    return { h: location.hash, d, ui: { q: UI.q, day: UI.day, fmt: UI.fmt, cur: UI.cur, edit: UI.edit, newMode: !!UI.newMode } };
  });
}
if (hot && typeof hot.ready === 'function') hot.ready(start); else start(hot && hot.data ? hot.data : {});
})();
