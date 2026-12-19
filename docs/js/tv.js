/* VisionPlay Beta — "TV procedural".
   Enquanto o modelo de vídeo do VisionEngine não é treinado, cada segmento
   do espelho vira uma cena desenhada no <canvas>: estúdio de telejornal, VT
   de rua, mapa do tempo, campo de futebol, documentário, auditório,
   comerciais, chamadas e vinhetas. Luz sempre vindo da esquerda. */
(() => {
'use strict';
const VP = window.VP;
const { rng, pick, clamp, lerp, mix, shade, rgba, inkFor } = VP.u;
const TV = VP.TV = {};
const FH = "'Barlow Condensed','Arial Narrow',sans-serif", FB = "'Barlow',system-ui,sans-serif";
const TAU = Math.PI * 2;

/* ---------- auxiliares de desenho ---------- */
const font = (ctx, px, w = 700, fam = FH) => { ctx.font = `${w} ${Math.max(6, Math.round(px))}px ${fam}`; };
function rr(ctx, x, y, w, h, r) {
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath(); ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
const vg = (ctx, y0, y1, a, b) => { const g = ctx.createLinearGradient(0, y0, 0, y1); g.addColorStop(0, a); g.addColorStop(1, b); return g; };
const hgr = (ctx, x0, x1, a, b) => { const g = ctx.createLinearGradient(x0, 0, x1, 0); g.addColorStop(0, a); g.addColorStop(1, b); return g; };
function txt(ctx, s, x, y, px, color, o = {}) {
  const w = o.w || 700, fam = o.fam || FH;
  font(ctx, px, w, fam);
  if (o.maxW) { const m = ctx.measureText(s).width; if (m > o.maxW) font(ctx, px * o.maxW / m, w, fam); }
  ctx.textAlign = o.align || 'left'; ctx.textBaseline = o.base || 'alphabetic'; ctx.fillStyle = color;
  ctx.fillText(s, x, y);
}
function wrap(ctx, s, maxW) {
  const out = []; let line = '';
  for (const wd of String(s).split(' ')) {
    const t = line ? line + ' ' + wd : wd;
    if (ctx.measureText(t).width > maxW && line) { out.push(line); line = wd; } else line = t;
  }
  if (line) out.push(line);
  return out;
}
const ease = t => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
const SKINS = ['#c98d6b', '#8d5a3b', '#e2b294', '#6b4129', '#b07a55', '#f0c8a8'];
const HAIRS = ['#2a1a14', '#111111', '#6b3e1f', '#3b2a20', '#9a6a3a', '#1c1c24'];
const SUITS = ['#1d2b3d', '#3a1f2b', '#203a33', '#2f2f3a', '#41302a', '#14324a'];
function looks(seed) { const r = rng('look' + seed); return { skin: pick(r, SKINS), hair: pick(r, HAIRS), suit: pick(r, SUITS), long: r() < 0.5 }; }

function person(ctx, x, baseY, h, t, o) {
  const br = Math.sin(t * 1.4 + (o.phase || 0)) * h * 0.006;
  const headR = h * 0.17, neckY = baseY - h * 0.52 + br;
  if (o.long) { // cabelo longo atrás dos ombros
    ctx.fillStyle = o.hair; rr(ctx, x - headR * 1.0, neckY - h * 0.3, headR * 2, h * 0.42, headR * 0.6); ctx.fill();
  }
  ctx.fillStyle = o.suit;
  ctx.beginPath(); ctx.moveTo(x - h * 0.44, baseY);
  ctx.quadraticCurveTo(x - h * 0.42, neckY + h * 0.07, x - h * 0.12, neckY); ctx.lineTo(x + h * 0.12, neckY);
  ctx.quadraticCurveTo(x + h * 0.42, neckY + h * 0.07, x + h * 0.44, baseY); ctx.closePath(); ctx.fill();
  ctx.fillStyle = rgba('#000000', 0.18); // lado da sombra (luz da esquerda)
  ctx.beginPath(); ctx.moveTo(x + h * 0.06, neckY + h * 0.02); ctx.quadraticCurveTo(x + h * 0.42, neckY + h * 0.07, x + h * 0.44, baseY); ctx.lineTo(x + h * 0.1, baseY); ctx.closePath(); ctx.fill();
  ctx.fillStyle = o.shirt || '#e9eef2';
  ctx.beginPath(); ctx.moveTo(x - h * 0.08, neckY); ctx.lineTo(x, neckY + h * 0.17); ctx.lineTo(x + h * 0.08, neckY); ctx.closePath(); ctx.fill();
  ctx.fillStyle = shade(o.skin, -0.15); ctx.fillRect(x - h * 0.05, neckY - h * 0.08, h * 0.1, h * 0.1);
  const hy = neckY - h * 0.07 - headR * 0.9;
  ctx.fillStyle = o.skin; ctx.beginPath(); ctx.ellipse(x, hy, headR * 0.86, headR, 0, 0, TAU); ctx.fill();
  ctx.save(); ctx.beginPath(); ctx.ellipse(x, hy, headR * 0.86, headR, 0, 0, TAU); ctx.clip();
  ctx.fillStyle = rgba('#000000', 0.17); ctx.fillRect(x + headR * 0.28, hy - headR, headR, headR * 2); ctx.restore();
  ctx.fillStyle = o.hair; ctx.beginPath(); ctx.ellipse(x, hy - headR * 0.33, headR * 0.93, headR * 0.74, 0, Math.PI, TAU); ctx.fill();
  ctx.strokeStyle = rgba('#ffffff', 0.2); ctx.lineWidth = Math.max(1, h * 0.012);
  ctx.beginPath(); ctx.moveTo(x - h * 0.42, baseY - h * 0.06); ctx.quadraticCurveTo(x - h * 0.4, neckY + h * 0.09, x - h * 0.14, neckY + h * 0.01); ctx.stroke();
}
function silhouette(ctx, x, y, s, color) { // pessoa simples (plateia, rua)
  ctx.fillStyle = color;
  ctx.beginPath(); ctx.arc(x, y - s * 0.78, s * 0.17, 0, TAU); ctx.fill();
  rr(ctx, x - s * 0.22, y - s * 0.6, s * 0.44, s * 0.6, s * 0.16); ctx.fill();
}
function lowerThird(ctx, W, H, t, title, sub, c, delay = 0.6) {
  const k = ease((t - delay) / 0.5);
  if (k <= 0) return;
  const x = W * 0.05, y = H * 0.74, w = W * 0.9 * k, h1 = H * 0.095, h2 = H * 0.06;
  ctx.fillStyle = rgba('#ffffff', 0.96); ctx.fillRect(x, y, w, h1);
  ctx.fillStyle = rgba('#04151a', 0.92); ctx.fillRect(x, y + h1, w * 0.72, h2);
  ctx.fillStyle = c; ctx.fillRect(x, y, H * 0.016, h1 + h2);
  if (k < 0.7) return;
  ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h1 + h2); ctx.clip();
  txt(ctx, title, x + H * 0.04, y + h1 * 0.7, h1 * 0.6, '#071a22', { w: 800, maxW: W * 0.84 });
  if (sub) txt(ctx, sub, x + H * 0.04, y + h1 + h2 * 0.7, h2 * 0.6, '#ffffff', { w: 600, fam: FB, maxW: W * 0.62 });
  ctx.restore();
}
function tag(ctx, x, y, label, bg, fg, H) {
  font(ctx, H * 0.04, 700);
  const w = ctx.measureText(label).width + H * 0.04;
  ctx.fillStyle = bg; rr(ctx, x, y, w, H * 0.06, H * 0.012); ctx.fill();
  txt(ctx, label, x + H * 0.02, y + H * 0.045, H * 0.04, fg, { w: 700 });
  return w;
}

/* ---------- fundos ---------- */
function skyline(ctx, x, y, w, h, t, seed, night) {
  const r = rng('sky' + seed);
  ctx.fillStyle = night ? vg(ctx, y, y + h, '#0a1430', '#24365e') : vg(ctx, y, y + h, '#1e4a73', '#f2a874');
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = night ? rgba('#f4f1de', 0.9) : rgba('#ffe1ad', 0.95);
  ctx.beginPath(); ctx.arc(x + w * 0.72, y + h * (night ? 0.25 : 0.6), h * (night ? 0.07 : 0.12), 0, TAU); ctx.fill();
  const pan = Math.sin(t * 0.08) * w * 0.03;
  for (let L = 0; L < 3; L++) {
    const col = night ? mix('#050a18', '#1d2c4d', (2 - L) * 0.35) : mix('#0b1a2a', '#55708e', (2 - L) * 0.4);
    const base = y + h * (0.62 + L * 0.15);
    let bx = x - w * 0.06 + pan * (L + 1) * 0.5;
    while (bx < x + w) {
      const bw = w * (0.045 + r() * 0.07), bh = h * (0.18 + r() * 0.36) * (1 - L * 0.12);
      ctx.fillStyle = col; ctx.fillRect(bx, base - bh, bw, bh + h);
      if (L === 2) {
        ctx.fillStyle = rgba('#ffe7a8', night ? 0.75 : 0.45);
        for (let wy = base - bh + h * 0.035; wy < base - h * 0.02; wy += h * 0.055)
          for (let wx = bx + bw * 0.14; wx < bx + bw * 0.82; wx += bw * 0.26) if (r() < 0.55) ctx.fillRect(wx, wy, bw * 0.11, h * 0.022);
      }
      bx += bw + w * 0.006;
    }
  }
}
function studio(ctx, W, H, t, f, o = {}) {
  const c = f.tl.ch.color || '#4aa8ff';
  ctx.fillStyle = vg(ctx, 0, H, mix(c, '#06121c', 0.74), '#03080d'); ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 7; i++) {
    ctx.fillStyle = rgba(c, 0.06 + 0.03 * Math.sin(t * 0.7 + i));
    ctx.fillRect(W * (0.04 + i * 0.14), 0, W * 0.035, H * 0.68);
  }
  const vx = W * 0.5, vy = H * 0.1, vw = W * 0.44, vh = H * 0.5;
  ctx.save(); rr(ctx, vx, vy, vw, vh, H * 0.02); ctx.clip();
  if (o.wall) o.wall(ctx, vx, vy, vw, vh); else skyline(ctx, vx, vy, vw, vh, t, f.tl.ch.id, o.night);
  ctx.restore();
  ctx.strokeStyle = rgba('#ffffff', 0.16); ctx.lineWidth = Math.max(1, H * 0.004); rr(ctx, vx, vy, vw, vh, H * 0.02); ctx.stroke();
  ctx.fillStyle = vg(ctx, H * 0.66, H, mix(c, '#0a1a24', 0.86), '#02060a'); ctx.fillRect(0, H * 0.66, W, H * 0.34);
  ctx.fillStyle = rgba(c, 0.12); ctx.beginPath(); ctx.ellipse(W * 0.5, H * 0.86, W * 0.42, H * 0.08, 0, 0, TAU); ctx.fill();
  if (!o.noAnchor) person(ctx, W * (o.ax || 0.32), H * 0.73, H * 0.38, t, looks(f.tl.ch.id));
  // bancada
  const top = H * 0.68, x0 = W * 0.1, x1 = W * 0.9;
  ctx.fillStyle = vg(ctx, top, H * 0.96, '#1c2c38', '#0a131a');
  ctx.beginPath(); ctx.moveTo(x0, top); ctx.quadraticCurveTo(W / 2, top - H * 0.035, x1, top);
  ctx.lineTo(x1 - W * 0.03, H * 0.96); ctx.lineTo(x0 + W * 0.03, H * 0.96); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = rgba('#ffffff', 0.35); ctx.lineWidth = Math.max(1, H * 0.006);
  ctx.beginPath(); ctx.moveTo(x0, top); ctx.quadraticCurveTo(W / 2, top - H * 0.035, x1, top); ctx.stroke();
  ctx.fillStyle = c; ctx.fillRect(W * 0.2, H * 0.8, W * 0.6, H * 0.016);
}

/* ---------- telejornal ---------- */
function street(ctx, W, H, t, s, f) {
  const v = s.variant || 'city', rain = v === 'rain', r = rng('st' + s.title);
  ctx.fillStyle = rain ? vg(ctx, 0, H * 0.62, '#465564', '#8796a3') : vg(ctx, 0, H * 0.62, '#78b9e6', '#d8eefb');
  ctx.fillRect(0, 0, W, H * 0.62);
  if (!rain) { ctx.fillStyle = rgba('#ffffff', 0.85); for (let i = 0; i < 3; i++) { const cx = ((i * 0.37 + t * 0.006) % 1.2) * W; ctx.beginPath(); ctx.ellipse(cx, H * (0.12 + i * 0.06), W * 0.07, H * 0.03, 0, 0, TAU); ctx.fill(); } }
  for (let L = 0; L < 2; L++) {
    let bx = -W * 0.02;
    const base = H * (0.62 - L * 0.02), col = L ? mix('#2c3e50', '#9fb3c4', rain ? 0.2 : 0.35) : mix('#5d7287', '#c9d6e2', rain ? 0.25 : 0.5);
    while (bx < W) {
      const bw = W * (0.06 + r() * 0.08), bh = H * (0.18 + r() * 0.28) * (L ? 1 : 1.25);
      ctx.fillStyle = L ? col : rgba(col, 0.8); ctx.fillRect(bx, base - bh, bw, bh);
      if (L) { ctx.fillStyle = rgba('#e8f3ff', 0.35); for (let wy = base - bh + H * 0.03; wy < base - H * 0.03; wy += H * 0.05) for (let wx = bx + bw * 0.12; wx < bx + bw * 0.85; wx += bw * 0.24) ctx.fillRect(wx, wy, bw * 0.12, H * 0.025); }
      bx += bw + W * 0.01;
    }
  }
  ctx.fillStyle = '#8c9298'; ctx.fillRect(0, H * 0.62, W, H * 0.05);
  ctx.fillStyle = rain ? '#2f353b' : '#41474d'; ctx.fillRect(0, H * 0.67, W, H * 0.33);
  ctx.fillStyle = rgba('#ffffff', 0.75);
  for (let i = 0; i < 8; i++) { const x = ((i / 8 + t * 0.05) % 1) * W * 1.1 - W * 0.05; ctx.fillRect(x, H * 0.82, W * 0.06, H * 0.012); }
  const cars = v === 'traffic' ? 6 : 3;
  for (let i = 0; i < cars; i++) {
    const lane = i % 2, dir = lane ? -1 : 1, sp = 0.05 + (i % 3) * 0.02;
    const x = (((i * 0.29 + dir * t * sp) % 1.3) + 1.3) % 1.3 * W - W * 0.15;
    const y = lane ? H * 0.73 : H * 0.88, cw = (v === 'traffic' && i === 0) ? W * 0.26 : W * 0.13, chh = H * 0.075;
    const col = ['#d64545', '#e9e9e9', '#2f6fd6', '#f2c230', '#3a3a3a', '#2e9d5b'][i % 6];
    ctx.fillStyle = rgba('#000000', 0.3); ctx.beginPath(); ctx.ellipse(x + cw / 2, y + chh * 0.95, cw * 0.55, chh * 0.18, 0, 0, TAU); ctx.fill();
    ctx.fillStyle = col; rr(ctx, x, y - chh * 0.15, cw, chh, chh * 0.25); ctx.fill();
    ctx.fillStyle = rgba('#bfe3ff', 0.8); rr(ctx, x + cw * 0.18, y - chh * 0.55, cw * 0.6, chh * 0.48, chh * 0.2); ctx.fill();
    ctx.fillStyle = '#111'; ctx.beginPath(); ctx.arc(x + cw * 0.22, y + chh * 0.85, chh * 0.2, 0, TAU); ctx.arc(x + cw * 0.78, y + chh * 0.85, chh * 0.2, 0, TAU); ctx.fill();
  }
  for (let i = 0; i < 5; i++) { const x = (((i * 0.21 + t * 0.015) % 1.1)) * W; silhouette(ctx, x, H * 0.665, H * 0.12, rgba('#1b2530', 0.85)); }
  if (rain) {
    ctx.strokeStyle = rgba('#dfefff', 0.45); ctx.lineWidth = Math.max(1, H * 0.003); ctx.beginPath();
    for (let i = 0; i < 90; i++) { const x = (r() * W + t * 40) % W, y = ((r() * H) + t * H * 1.6) % H; ctx.moveTo(x, y); ctx.lineTo(x - W * 0.006, y + H * 0.04); }
    ctx.stroke();
  }
}
function market(ctx, W, H, t, s) {
  const r = rng('mk' + s.title);
  ctx.fillStyle = vg(ctx, 0, H, '#f6d7a7', '#e7b77a'); ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#8f6a45'; ctx.fillRect(0, H * 0.72, W, H * 0.28);
  for (let i = 0; i < 4; i++) {
    const x = W * (0.02 + i * 0.25), w = W * 0.22, col = ['#d64545', '#2e9d5b', '#2f6fd6', '#f2a541'][i];
    ctx.fillStyle = '#6b4a2e'; ctx.fillRect(x + w * 0.05, H * 0.3, w * 0.04, H * 0.45); ctx.fillRect(x + w * 0.91, H * 0.3, w * 0.04, H * 0.45);
    for (let k = 0; k < 6; k++) { ctx.fillStyle = k % 2 ? '#fff6e5' : col; ctx.fillRect(x + (w / 6) * k, H * 0.22, w / 6, H * 0.1); }
    ctx.fillStyle = rgba('#000000', 0.12); ctx.fillRect(x, H * 0.32, w, H * 0.02);
    ctx.fillStyle = '#a77b4f'; ctx.fillRect(x, H * 0.58, w, H * 0.16);
    for (let k = 0; k < 14; k++) { ctx.fillStyle = pick(r, ['#e74c3c', '#f39c12', '#27ae60', '#f1c40f', '#c0392b']); ctx.beginPath(); ctx.arc(x + w * (0.08 + (k % 7) * 0.13), H * (0.57 - Math.floor(k / 7) * 0.04), H * 0.022, 0, TAU); ctx.fill(); }
  }
  for (let i = 0; i < 6; i++) { const x = (((i * 0.19 + t * (i % 2 ? 0.02 : -0.015)) % 1.1) + 1.1) % 1.1 * W; silhouette(ctx, x, H * 0.95, H * 0.3, rgba(['#2b2b38', '#3a2b2b', '#24323a'][i % 3], 0.92)); }
}
function interior(ctx, W, H, t, s) {
  const v = s.variant, school = v === 'school', health = v === 'health';
  ctx.fillStyle = vg(ctx, 0, H, health ? '#e9f2f4' : school ? '#f4ead7' : '#1b2735', health ? '#c7d9de' : school ? '#d8c7a6' : '#0c131b');
  ctx.fillRect(0, 0, W, H);
  if (health) {
    ctx.fillStyle = '#b9ccd2'; ctx.beginPath(); ctx.moveTo(0, H); ctx.lineTo(W * 0.38, H * 0.55); ctx.lineTo(W * 0.62, H * 0.55); ctx.lineTo(W, H); ctx.fill();
    for (let i = 0; i < 4; i++) { const y = H * (0.08 + i * 0.05), w = W * (0.3 - i * 0.05); ctx.fillStyle = rgba('#ffffff', 0.9); ctx.fillRect(W / 2 - w / 2, y, w, H * 0.02); }
    ctx.fillStyle = '#2f9d8f'; const cx = W * 0.8, cy = H * 0.3, a = H * 0.08; ctx.fillRect(cx - a * 0.3, cy - a, a * 0.6, a * 2); ctx.fillRect(cx - a, cy - a * 0.3, a * 2, a * 0.6);
    silhouette(ctx, W * 0.45 + Math.sin(t * 0.3) * W * 0.05, H * 0.92, H * 0.42, '#3e6f86');
    return;
  }
  if (school) {
    ctx.fillStyle = '#2d4a3a'; rr(ctx, W * 0.2, H * 0.12, W * 0.6, H * 0.34, H * 0.02); ctx.fill();
    ctx.strokeStyle = rgba('#ffffff', 0.8); ctx.lineWidth = H * 0.006; ctx.beginPath();
    ctx.moveTo(W * 0.27, H * 0.3); ctx.bezierCurveTo(W * 0.35, H * 0.18, W * 0.45, H * 0.38, W * 0.55, H * 0.22); ctx.stroke();
    txt(ctx, 'E = m·c²', W * 0.6, H * 0.34, H * 0.06, rgba('#ffffff', 0.85), { w: 600, fam: FB });
    for (let i = 0; i < 6; i++) { const x = W * (0.12 + (i % 3) * 0.3), y = H * (0.68 + Math.floor(i / 3) * 0.18);
      ctx.fillStyle = '#a87b52'; ctx.fillRect(x, y, W * 0.18, H * 0.04); silhouette(ctx, x + W * 0.09, y + H * 0.01, H * 0.2, '#304858'); }
    ctx.fillStyle = '#9aa4ad'; rr(ctx, W * 0.46, H * 0.5 + Math.sin(t * 2) * H * 0.01, W * 0.08, H * 0.1, H * 0.02); ctx.fill(); // robô
    ctx.fillStyle = '#ffd23f'; ctx.beginPath(); ctx.arc(W * 0.48, H * 0.54, H * 0.01, 0, TAU); ctx.arc(W * 0.52, H * 0.54, H * 0.01, 0, TAU); ctx.fill();
    return;
  }
  for (let i = 0; i < 3; i++) { // tecnologia: telas com gráficos
    const x = W * (0.08 + i * 0.3), y = H * 0.14, w = W * 0.25, h = H * 0.3;
    ctx.fillStyle = '#0b1622'; rr(ctx, x, y, w, h, H * 0.015); ctx.fill();
    ctx.strokeStyle = ['#4aa8ff', '#3ddc84', '#ffd23f'][i]; ctx.lineWidth = H * 0.008; ctx.beginPath();
    for (let k = 0; k <= 20; k++) { const px = x + w * 0.06 + (w * 0.88) * k / 20, py = y + h * (0.7 - 0.4 * (0.5 + 0.5 * Math.sin(k * 0.6 + t * (0.8 + i * 0.3)))); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
    ctx.stroke();
  }
  ctx.fillStyle = '#26384a'; ctx.fillRect(0, H * 0.7, W, H * 0.3);
  for (let i = 0; i < 5; i++) silhouette(ctx, W * (0.1 + i * 0.2) + Math.sin(t * 0.5 + i) * W * 0.01, H * 0.98, H * 0.34, rgba('#0c141d', 0.95));
}
function weatherWall(ctx, x, y, w, h) {
  ctx.fillStyle = vg(ctx, y, y + h, '#3d8fd1', '#bfe3fa'); ctx.fillRect(x, y, w, h);
  ctx.fillStyle = '#ffe17a'; ctx.beginPath(); ctx.arc(x + w * 0.3, y + h * 0.4, h * 0.16, 0, TAU); ctx.fill();
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.ellipse(x + w * 0.62, y + h * 0.5, w * 0.16, h * 0.12, 0, 0, TAU); ctx.ellipse(x + w * 0.74, y + h * 0.45, w * 0.12, h * 0.14, 0, 0, TAU); ctx.fill();
}
function materia(ctx, W, H, t, s, f) {
  const v = s.variant || 'city';
  if (v === 'market') market(ctx, W, H, t, s);
  else if (v === 'tech' || v === 'school' || v === 'health') interior(ctx, W, H, t, s);
  else if (v === 'culture') stage(ctx, W, H, t, f, 'musical', '#c9853a');
  else if (v === 'nature') land(ctx, W, H, t, 1, f, true);
  else if (v === 'weather') { street(ctx, W, H, t, Object.assign({}, s, { variant: 'city' }), f); weatherWall(ctx, W * 0.7, H * 0.06, W * 0.25, H * 0.22); }
  else street(ctx, W, H, t, s, f);
  tag(ctx, W * 0.05, H * 0.06, 'VT', rgba('#04151a', 0.8), '#ffffff', H);
  lowerThird(ctx, W, H, t, s.title, s.reporter ? `Reportagem: ${s.reporter} (IA)` : '', f.tl.ch.color);
}
function escalada(ctx, W, H, t, s, f) {
  studio(ctx, W, H, t, f, { noAnchor: true });
  ctx.fillStyle = rgba('#02070b', 0.6); ctx.fillRect(0, 0, W, H);
  const heads = s.heads && s.heads.length ? s.heads : [s.title];
  const per = s.dur / heads.length, i = Math.min(heads.length - 1, Math.floor(t / per)), lt = t - i * per;
  const k = ease(lt / 0.6), c = f.tl.ch.color;
  ctx.fillStyle = c; ctx.fillRect(W * 0.07, H * 0.3, W * 0.012, H * 0.38);
  txt(ctx, `Manchete ${i + 1} de ${heads.length}`, W * 0.11 - (1 - k) * W * 0.05, H * 0.36, H * 0.055, c, { w: 700 });
  font(ctx, H * 0.09, 800);
  wrap(ctx, heads[i], W * 0.78).slice(0, 3).forEach((ln, j) => txt(ctx, ln, W * 0.11 - (1 - k) * W * 0.08, H * 0.48 + j * H * 0.105, H * 0.09, '#ffffff', { w: 800 }));
}
function nota(ctx, W, H, t, s, f) {
  studio(ctx, W, H, t, f, {
    wall: (c2, x, y, w, h) => {
      c2.fillStyle = vg(c2, y, y + h, shade(f.tl.ch.color, -0.35), shade(f.tl.ch.color, -0.65)); c2.fillRect(x, y, w, h);
      c2.strokeStyle = '#ffffff'; c2.lineWidth = h * 0.03; c2.beginPath(); c2.arc(x + w / 2, y + h * 0.42, h * 0.18, 0, TAU); c2.stroke();
      txt(c2, 'i', x + w / 2, y + h * 0.5, h * 0.22, '#ffffff', { align: 'center', w: 800 });
      txt(c2, 'Serviço', x + w / 2, y + h * 0.86, h * 0.12, '#ffffff', { align: 'center', w: 700 });
    },
  });
  lowerThird(ctx, W, H, t, s.title, f.tl.ch.presenter || '', f.tl.ch.color);
}
function entrevistaNews(ctx, W, H, t, s, f) {
  studio(ctx, W, H, t, f, {
    ax: 0.26,
    wall: (c2, x, y, w, h) => {
      skyline(c2, x, y, w, h, t, 'guest' + s.title, false);
      c2.fillStyle = rgba('#000000', 0.15); c2.fillRect(x, y, w, h);
      person(c2, x + w * 0.5, y + h * 1.02, h * 0.82, t + 2, Object.assign(looks(s.guest || s.title), { phase: 1 }));
    },
  });
  tag(ctx, W * 0.52, H * 0.12, 'Ao vivo de casa', rgba('#04151a', 0.8), '#ffffff', H);
  lowerThird(ctx, W, H, t, s.guest || s.title, 'Entrevista', f.tl.ch.color);
}
function tempo(ctx, W, H, t, s, f) {
  ctx.fillStyle = vg(ctx, 0, H, '#0d5a86', '#05263e'); ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#3f8a57';
  ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(W * 0.62, 0);
  for (let y = 0; y <= H; y += H / 24) ctx.lineTo(W * (0.6 + 0.07 * Math.sin(y / H * 7.3) + 0.03 * Math.sin(y / H * 17)), y);
  ctx.lineTo(0, H); ctx.closePath(); ctx.fill();
  ctx.fillStyle = rgba('#000000', 0.14); ctx.fillRect(0, 0, W * 0.04, H);
  const cities = s.cities || [['Porto Claro', 27, 'sol']], pos = [[0.18, 0.3], [0.42, 0.24], [0.3, 0.6], [0.5, 0.72]];
  cities.forEach(([name, temp, w], i) => {
    const [px, py] = pos[i % 4], x = W * px, y = H * py, a = ease((t - i * 0.5) / 0.6);
    if (a <= 0) return;
    ctx.globalAlpha = a;
    if (w === 'sol') { ctx.fillStyle = '#ffd23f'; ctx.beginPath(); ctx.arc(x, y, H * 0.045, 0, TAU); ctx.fill(); ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = H * 0.008; ctx.beginPath(); for (let k = 0; k < 8; k++) { const an = k / 8 * TAU + t * 0.4; ctx.moveTo(x + Math.cos(an) * H * 0.06, y + Math.sin(an) * H * 0.06); ctx.lineTo(x + Math.cos(an) * H * 0.08, y + Math.sin(an) * H * 0.08); } ctx.stroke(); }
    else { ctx.fillStyle = '#f2f6f9'; ctx.beginPath(); ctx.ellipse(x - H * 0.03, y, H * 0.045, H * 0.03, 0, 0, TAU); ctx.ellipse(x + H * 0.02, y - H * 0.015, H * 0.05, H * 0.04, 0, 0, TAU); ctx.fill();
      if (w === 'chuva') { ctx.strokeStyle = '#7cd4ff'; ctx.lineWidth = H * 0.008; ctx.beginPath(); for (let k = 0; k < 4; k++) { const dx = x - H * 0.05 + k * H * 0.03, dy = y + H * 0.04 + ((t * 0.8 + k * 0.3) % 1) * H * 0.04; ctx.moveTo(dx, dy); ctx.lineTo(dx - H * 0.008, dy + H * 0.025); } ctx.stroke(); } }
    txt(ctx, `${temp}°`, x + H * 0.08, y + H * 0.02, H * 0.08, '#ffffff', { w: 800 });
    txt(ctx, name, x - H * 0.05, y + H * 0.1, H * 0.045, '#ffffff', { w: 700 });
    ctx.globalAlpha = 1;
  });
  ctx.fillStyle = rgba('#04151a', 0.85); rr(ctx, W * 0.66, H * 0.08, W * 0.3, H * 0.16, H * 0.02); ctx.fill();
  txt(ctx, 'Previsão do tempo', W * 0.68, H * 0.15, H * 0.055, '#ffffff', { w: 800 });
  txt(ctx, 'Amanhã', W * 0.68, H * 0.21, H * 0.04, f.tl.ch.color, { w: 700 });
}
function encerramentoNews(ctx, W, H, t, s, f) {
  studio(ctx, W, H, t, f, { ax: 0.5 });
  lowerThird(ctx, W, H, t, 'Até a próxima edição', `Apresentação: ${f.tl.ch.presenter || 'IA do canal'}`, f.tl.ch.color, 0.3);
}

/* ---------- esportes ---------- */
function pitchXY(W, H, u, v, top) { const y = top + (H - top) * Math.pow(v, 1.5), k = (y - top) / (H - top); return [lerp(lerp(W * 0.12, -W * 0.15, k), lerp(W * 0.88, W * 1.15, k), u), y, lerp(0.35, 1.2, v)]; }
function field(ctx, W, H, t, f, m) {
  const top = H * 0.3;
  ctx.fillStyle = vg(ctx, 0, top, '#0b1b2b', '#1a3550'); ctx.fillRect(0, 0, W, top);
  const r = rng('crowd' + f.tl.ch.id), cols = ['#c94f4f', '#e8e8e8', '#4f7fc9', '#f2c230', '#2b2b2b', '#3ddc84'];
  for (let row = 0; row < 5; row++) {
    const y = H * (0.07 + row * 0.045);
    for (let x = 0; x < W; x += W * 0.013) { ctx.fillStyle = cols[Math.floor(r() * cols.length)]; ctx.fillRect(x + (row % 2) * W * 0.006, y + Math.sin(t * 3 + x * 0.05) * H * 0.003, W * 0.007, H * 0.016); }
  }
  const N = 10;
  for (let i = 0; i < N; i++) {
    const [ax, ay] = pitchXY(W, H, 0, i / N, top), [bx] = pitchXY(W, H, 1, i / N, top), [cx, cy] = pitchXY(W, H, 0, (i + 1) / N, top), [dx] = pitchXY(W, H, 1, (i + 1) / N, top);
    ctx.fillStyle = i % 2 ? '#2f8f3c' : '#2a8236';
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, ay); ctx.lineTo(dx, cy); ctx.lineTo(cx, cy); ctx.closePath(); ctx.fill();
  }
  ctx.strokeStyle = rgba('#ffffff', 0.7); ctx.lineWidth = Math.max(1, H * 0.004);
  const P = (u, v) => pitchXY(W, H, u, v, top);
  ctx.beginPath(); let p = P(0.04, 0.05); ctx.moveTo(p[0], p[1]); p = P(0.96, 0.05); ctx.lineTo(p[0], p[1]); p = P(0.96, 0.98); ctx.lineTo(p[0], p[1]); p = P(0.04, 0.98); ctx.lineTo(p[0], p[1]); ctx.closePath(); ctx.stroke();
  const mid = P(0.5, 0.42); ctx.beginPath(); ctx.ellipse(mid[0], mid[1], W * 0.11, H * 0.05, 0, 0, TAU); ctx.stroke();
  ctx.beginPath(); p = P(0.04, 0.42); ctx.moveTo(p[0], p[1]); p = P(0.96, 0.42); ctx.lineTo(p[0], p[1]); ctx.stroke();
  const teams = m ? [m.a[2], m.b[2]] : ['#d0453a', '#2f74e0'];
  const players = [];
  for (let k = 0; k < 14; k++) {
    const side = k % 2, ph = k * 1.7;
    players.push({ u: 0.15 + (k % 7) * 0.12 + 0.05 * Math.sin(t * 0.6 + ph), v: 0.15 + ((k * 0.37) % 0.75) + 0.05 * Math.cos(t * 0.5 + ph), c: teams[side] });
  }
  players.sort((a, b) => a.v - b.v);
  for (const pl of players) {
    const [x, y, s] = P(pl.u, clamp(pl.v, 0.05, 0.98)), hh = H * 0.07 * s;
    ctx.fillStyle = rgba('#000000', 0.25); ctx.beginPath(); ctx.ellipse(x, y, hh * 0.35, hh * 0.1, 0, 0, TAU); ctx.fill();
    ctx.fillStyle = pl.c; rr(ctx, x - hh * 0.18, y - hh * 0.8, hh * 0.36, hh * 0.55, hh * 0.1); ctx.fill();
    ctx.fillStyle = '#1b1b1b'; ctx.fillRect(x - hh * 0.15, y - hh * 0.27, hh * 0.3, hh * 0.25);
    ctx.fillStyle = '#c98d6b'; ctx.beginPath(); ctx.arc(x, y - hh * 0.92, hh * 0.13, 0, TAU); ctx.fill();
  }
  const [bx, by, bs] = P(0.5 + 0.32 * Math.sin(t * 0.7), 0.5 + 0.3 * Math.sin(t * 0.45 + 1));
  ctx.fillStyle = rgba('#000000', 0.3); ctx.beginPath(); ctx.ellipse(bx, by, H * 0.012 * bs, H * 0.005 * bs, 0, 0, TAU); ctx.fill();
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(bx, by - H * 0.025 * bs, H * 0.012 * bs, 0, TAU); ctx.fill();
}
function scoreboard(ctx, W, H, m, minute, label) {
  const x = W * 0.04, y = H * 0.05, h = H * 0.08, w = W * 0.4;
  ctx.fillStyle = rgba('#04151a', 0.9); rr(ctx, x, y, w, h, h * 0.2); ctx.fill();
  const ga = m.ev.filter(e => e.side === 0 && e.min <= minute).length, gb = m.ev.filter(e => e.side === 1 && e.min <= minute).length;
  ctx.fillStyle = m.a[2]; ctx.fillRect(x + h * 0.2, y + h * 0.2, h * 0.12, h * 0.6);
  txt(ctx, m.a[1], x + h * 0.45, y + h * 0.7, h * 0.55, '#ffffff', { w: 800 });
  txt(ctx, `${ga}  x  ${gb}`, x + w * 0.42, y + h * 0.7, h * 0.6, '#ffd23f', { w: 800, align: 'center' });
  txt(ctx, m.b[1], x + w * 0.72, y + h * 0.7, h * 0.55, '#ffffff', { w: 800, align: 'right' });
  ctx.fillStyle = m.b[2]; ctx.fillRect(x + w * 0.74, y + h * 0.2, h * 0.12, h * 0.6);
  txt(ctx, label || `${Math.floor(minute)}'`, x + w - h * 0.25, y + h * 0.68, h * 0.45, '#ffffff', { w: 700, align: 'right' });
  return [ga, gb];
}
function golFlash(ctx, W, H, t, team) {
  const k = Math.sin(clamp(t, 0, 1) * Math.PI);
  ctx.fillStyle = rgba('#ffd23f', 0.85 * k); ctx.fillRect(0, H * 0.4, W, H * 0.2);
  txt(ctx, `GOL do ${team}!`, W / 2, H * 0.53, H * 0.13 * (0.8 + 0.2 * k), rgba('#04151a', k), { align: 'center', w: 800, maxW: W * 0.9 });
}
function jogo(ctx, W, H, t, s, f) {
  const m = s.match; field(ctx, W, H, t, f, m);
  if (s.half === -1) { // melhores momentos: um gol a cada trecho
    const evs = m.ev.length ? m.ev : [{ min: 10, side: 0 }];
    const per = s.dur / evs.length, i = Math.min(evs.length - 1, Math.floor(t / per)), e = evs[i];
    scoreboard(ctx, W, H, m, e.min, `${e.min}'`);
    tag(ctx, W * 0.04, H * 0.15, 'Replay', '#ffd23f', '#04151a', H);
    const lt = t - i * per; if (lt > 2 && lt < 4.5) golFlash(ctx, W, H, (lt - 2) / 2.5, (e.side ? m.b : m.a)[0]);
    return;
  }
  const minute = (s.half ? 45 : 0) + clamp(t / s.dur, 0, 1) * 45;
  scoreboard(ctx, W, H, m, minute);
  for (const e of m.ev) {
    const em = s.half ? e.min - 45 : e.min, et = (em / 45) * s.dur;
    if ((s.half ? e.min >= 45 : e.min < 45) && t >= et && t < et + 4) golFlash(ctx, W, H, (t - et) / 4, (e.side ? m.b : m.a)[0]);
  }
}
function destaques(ctx, W, H, t, s, f) {
  const ms = s.matches && s.matches.length ? s.matches : [];
  if (!ms.length) return bumper(ctx, W, H, t, s, f);
  const per = s.dur / ms.length, i = Math.min(ms.length - 1, Math.floor(t / per)), m = ms[i], lt = t - i * per;
  field(ctx, W, H, t, f, m); scoreboard(ctx, W, H, m, 90, 'Fim');
  const evs = m.ev; if (evs.length) { const k = Math.floor(lt / (per / evs.length)); const e = evs[Math.min(k, evs.length - 1)], et = lt - k * (per / evs.length); if (et < 3) golFlash(ctx, W, H, et / 3, (e.side ? m.b : m.a)[0]); }
  lowerThird(ctx, W, H, lt, `${m.a[0]} ${m.ga} x ${m.gb} ${m.b[0]}`, s.title, f.tl.ch.color, 0.4);
}
function analise(ctx, W, H, t, s, f) {
  ctx.fillStyle = '#1f5a34'; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = rgba('#ffffff', 0.6); ctx.lineWidth = H * 0.006;
  ctx.strokeRect(W * 0.06, H * 0.08, W * 0.88, H * 0.84); ctx.beginPath(); ctx.moveTo(W / 2, H * 0.08); ctx.lineTo(W / 2, H * 0.92); ctx.stroke();
  ctx.beginPath(); ctx.arc(W / 2, H / 2, H * 0.14, 0, TAU); ctx.stroke(); ctx.strokeRect(W * 0.06, H * 0.3, W * 0.12, H * 0.4); ctx.strokeRect(W * 0.82, H * 0.3, W * 0.12, H * 0.4);
  const r = rng('tat' + s.title);
  for (let i = 0; i < 6; i++) { const x = W * (0.2 + r() * 0.25), y = H * (0.2 + r() * 0.6); ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = H * 0.01; ctx.beginPath(); ctx.moveTo(x - H * 0.025, y - H * 0.025); ctx.lineTo(x + H * 0.025, y + H * 0.025); ctx.moveTo(x + H * 0.025, y - H * 0.025); ctx.lineTo(x - H * 0.025, y + H * 0.025); ctx.stroke(); }
  for (let i = 0; i < 6; i++) { const x = W * (0.55 + r() * 0.25), y = H * (0.2 + r() * 0.6); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = H * 0.008; ctx.beginPath(); ctx.arc(x, y, H * 0.028, 0, TAU); ctx.stroke(); }
  ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = H * 0.01; ctx.setLineDash([H * 0.03, H * 0.02]);
  const prog = (t % 6) / 6; ctx.beginPath(); ctx.moveTo(W * 0.3, H * 0.7); ctx.quadraticCurveTo(W * 0.45, H * 0.2, W * (0.3 + 0.45 * prog), H * (0.7 - 0.35 * Math.sin(prog * Math.PI))); ctx.stroke(); ctx.setLineDash([]);
  lowerThird(ctx, W, H, t, 'Análise tática', `Comentários: ${f.tl.ch.presenter || 'IA do canal'}`, f.tl.ch.color);
}
function tabela(ctx, W, H, t, s, f) {
  field(ctx, W, H, t, f, null); ctx.fillStyle = rgba('#02070b', 0.7); ctx.fillRect(0, 0, W, H);
  const rows = s.table || [], x = W * 0.18, w = W * 0.64, y0 = H * 0.12, rh = H * 0.09;
  ctx.fillStyle = rgba('#04151a', 0.95); rr(ctx, x, y0, w, rh * (rows.length + 1.3), H * 0.02); ctx.fill();
  txt(ctx, 'Classificação', x + H * 0.04, y0 + rh * 0.75, rh * 0.6, '#ffd23f', { w: 800 });
  txt(ctx, 'J', x + w * 0.72, y0 + rh * 0.75, rh * 0.42, '#9db9bc', { w: 700, align: 'center' });
  txt(ctx, 'SG', x + w * 0.83, y0 + rh * 0.75, rh * 0.42, '#9db9bc', { w: 700, align: 'center' });
  txt(ctx, 'Pts', x + w * 0.94, y0 + rh * 0.75, rh * 0.42, '#9db9bc', { w: 700, align: 'center' });
  rows.forEach((row, i) => {
    const a = ease((t - i * 0.25) / 0.4); if (a <= 0) return;
    const y = y0 + rh * (1.3 + i); ctx.globalAlpha = a;
    txt(ctx, `${i + 1}`, x + H * 0.05, y + rh * 0.62, rh * 0.5, '#ffffff', { w: 800, align: 'center' });
    ctx.fillStyle = row.t[2]; ctx.fillRect(x + H * 0.1, y + rh * 0.22, rh * 0.18, rh * 0.5);
    txt(ctx, row.t[0], x + H * 0.16, y + rh * 0.62, rh * 0.5, '#ffffff', { w: 700, maxW: w * 0.5 });
    txt(ctx, `${row.j}`, x + w * 0.72, y + rh * 0.62, rh * 0.48, '#ffffff', { w: 600, align: 'center' });
    txt(ctx, `${row.sg > 0 ? '+' : ''}${row.sg}`, x + w * 0.83, y + rh * 0.62, rh * 0.48, '#ffffff', { w: 600, align: 'center' });
    txt(ctx, `${row.pts}`, x + w * 0.94, y + rh * 0.62, rh * 0.52, '#ffd23f', { w: 800, align: 'center' });
    ctx.globalAlpha = 1;
  });
}
function entrevistaSport(ctx, W, H, t, s, f) {
  const c = f.tl.ch.color || '#3ddc84';
  ctx.fillStyle = '#f2f4f5'; ctx.fillRect(0, 0, W, H);
  for (let y = 0; y < 6; y++) for (let x = 0; x < 8; x++) {
    const px = W * (x / 7) + (y % 2) * W * 0.07, py = H * (0.06 + y * 0.16);
    txt(ctx, f.tl.ch.initials || 'VP', px, py, H * 0.07, (x + y) % 2 ? c : '#9aa5ab', { w: 800, align: 'center' });
  }
  person(ctx, W * 0.5, H * 1.02, H * 0.72, t, Object.assign(looks(s.guest || s.title), { suit: shade(c, -0.55), shirt: c }));
  ctx.fillStyle = '#222'; rr(ctx, W * 0.6, H * 0.6, W * 0.03, H * 0.18, H * 0.01); ctx.fill();
  ctx.fillStyle = c; ctx.beginPath(); ctx.arc(W * 0.615, H * 0.58, H * 0.04, 0, TAU); ctx.fill();
  lowerThird(ctx, W, H, t, s.guest || 'Entrevista', s.title, c);
}

/* ---------- documentário ---------- */
const SKIES = [['#f3a77f', '#fbe2c4', '#fff3d2'], ['#64aee6', '#d3ebfb', '#fff8e0'], ['#352654', '#ef8a5c', '#ffd7a3'], ['#0a1533', '#2b3b69', '#eef0ff']];
function land(ctx, W, H, t, idx, f, noTitle) {
  const [s0, s1, sun] = SKIES[idx % 4], night = idx % 4 === 3;
  ctx.fillStyle = vg(ctx, 0, H * 0.7, s0, s1); ctx.fillRect(0, 0, W, H);
  const sx = W * (0.68 + 0.04 * Math.sin(t * 0.02)), sy = H * (night ? 0.2 : 0.34);
  const g = ctx.createRadialGradient(sx, sy, 0, sx, sy, H * 0.3); g.addColorStop(0, rgba(sun, 0.5)); g.addColorStop(1, rgba(sun, 0)); ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = sun; ctx.beginPath(); ctx.arc(sx, sy, H * 0.06, 0, TAU); ctx.fill();
  for (let L = 0; L < 4; L++) {
    const depth = L / 3, col = mix(mix(s1, '#6d7f8c', 0.35), night ? '#06101c' : '#1f3b2c', 0.25 + depth * 0.7);
    const base = H * (0.5 + L * 0.1), amp = H * (0.12 - L * 0.015), off = t * (2 + L * 5);
    ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(0, H);
    for (let x = 0; x <= W; x += W / 60) {
      const u = (x + off) / W;
      ctx.lineTo(x, base - amp * (0.55 + 0.3 * Math.sin(u * (3 + L) + L * 2) + 0.15 * Math.sin(u * (11 + L * 3) + L)));
    }
    ctx.lineTo(W, H); ctx.closePath(); ctx.fill();
  }
  ctx.fillStyle = vg(ctx, H * 0.78, H, mix(s1, '#4aa8ff', 0.5), mix(s0, '#1d4e6b', 0.6));
  ctx.beginPath(); ctx.moveTo(0, H * 0.9);
  ctx.bezierCurveTo(W * 0.3, H * 0.78, W * 0.6, H * 0.98, W, H * 0.84); ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = rgba('#ffffff', 0.35); ctx.lineWidth = Math.max(1, H * 0.004); ctx.beginPath();
  for (let i = 0; i < 9; i++) { const x = ((i / 9 + t * 0.01) % 1) * W, y = H * (0.9 + 0.03 * Math.sin(i)); ctx.moveTo(x, y); ctx.lineTo(x + W * 0.04, y); }
  ctx.stroke();
  const treeCol = night ? '#020509' : '#14261b';
  for (let i = 0; i < 7; i++) {
    const x = ((((i * 0.17) - t * 0.012) % 1.2) + 1.2) % 1.2 * W - W * 0.1, y = H * (0.86 + (i % 3) * 0.04), s = H * (0.16 + (i % 2) * 0.06);
    ctx.fillStyle = treeCol; ctx.fillRect(x - s * 0.04, y - s * 0.5, s * 0.08, s * 0.5);
    ctx.beginPath(); ctx.arc(x, y - s * 0.62, s * 0.26, 0, TAU); ctx.arc(x - s * 0.16, y - s * 0.48, s * 0.2, 0, TAU); ctx.arc(x + s * 0.16, y - s * 0.48, s * 0.2, 0, TAU); ctx.fill();
  }
  if (!night) {
    ctx.strokeStyle = rgba('#1b1b1b', 0.6); ctx.lineWidth = Math.max(1, H * 0.004); ctx.beginPath();
    for (let i = 0; i < 4; i++) { const x = ((i * 0.13 + t * 0.03) % 1.2) * W, y = H * (0.2 + i * 0.03) + Math.sin(t * 2 + i) * H * 0.01, s = H * 0.02; ctx.moveTo(x - s, y - s * 0.4); ctx.quadraticCurveTo(x - s * 0.5, y - s * 0.7, x, y); ctx.quadraticCurveTo(x + s * 0.5, y - s * 0.7, x + s, y - s * 0.4); }
    ctx.stroke();
  }
}
function ocean(ctx, W, H, t, idx) {
  ctx.fillStyle = vg(ctx, 0, H, '#1381a8', '#03182a'); ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 5; i++) {
    const x = W * (0.1 + i * 0.22) + Math.sin(t * 0.2 + i) * W * 0.02;
    ctx.fillStyle = rgba('#bdefff', 0.07); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + W * 0.06, 0); ctx.lineTo(x + W * 0.16, H); ctx.lineTo(x + W * 0.02, H); ctx.closePath(); ctx.fill();
  }
  ctx.fillStyle = '#c9a56b'; ctx.beginPath(); ctx.moveTo(0, H * 0.86);
  for (let x = 0; x <= W; x += W / 30) ctx.lineTo(x, H * (0.86 + 0.02 * Math.sin(x / W * 9))); ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath(); ctx.fill();
  const r = rng('coral' + idx);
  for (let i = 0; i < 9; i++) {
    const x = W * (0.04 + i * 0.12 + r() * 0.04), y = H * 0.88, s = H * (0.08 + r() * 0.1), c = pick(r, ['#ff7a6b', '#ffb347', '#ff6fb5', '#9b6bff', '#f25f5c']);
    ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, y - s * 0.6, s * 0.35, 0, TAU); ctx.arc(x - s * 0.3, y - s * 0.3, s * 0.28, 0, TAU); ctx.arc(x + s * 0.3, y - s * 0.35, s * 0.3, 0, TAU); ctx.fill();
    ctx.fillStyle = rgba('#ffffff', 0.18); ctx.beginPath(); ctx.arc(x - s * 0.15, y - s * 0.72, s * 0.12, 0, TAU); ctx.fill();
  }
  if (idx % 3 === 2) { // gigante do mar atravessando
    const x = ((t * 0.02) % 1.4) * W - W * 0.2, y = H * 0.4;
    ctx.fillStyle = '#20384f'; ctx.beginPath(); ctx.ellipse(x, y, W * 0.18, H * 0.08, 0, 0, TAU); ctx.fill();
    ctx.beginPath(); ctx.moveTo(x - W * 0.17, y); ctx.lineTo(x - W * 0.26, y - H * 0.07); ctx.lineTo(x - W * 0.25, y + H * 0.06); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#c7d3dc'; ctx.beginPath(); ctx.ellipse(x + W * 0.02, y + H * 0.04, W * 0.12, H * 0.03, 0, 0, Math.PI); ctx.fill();
  }
  for (let sc = 0; sc < 3; sc++) {
    const c = ['#ffd23f', '#7cd4ff', '#ff9e5c'][sc];
    for (let i = 0; i < 9; i++) {
      const x = ((((i * 0.03 + sc * 0.31) + t * (0.03 + sc * 0.01)) % 1.2) - 0.1) * W, y = H * (0.25 + sc * 0.18) + Math.sin(t * 1.5 + i) * H * 0.02 + (i % 3) * H * 0.03, s = H * 0.022;
      ctx.fillStyle = c; ctx.beginPath(); ctx.ellipse(x, y, s * 1.4, s * 0.7, 0, 0, TAU); ctx.fill();
      ctx.beginPath(); ctx.moveTo(x - s * 1.2, y); ctx.lineTo(x - s * 2.1, y - s * 0.7); ctx.lineTo(x - s * 2.1, y + s * 0.7); ctx.closePath(); ctx.fill();
    }
  }
  ctx.strokeStyle = rgba('#e0f7ff', 0.5); ctx.lineWidth = Math.max(1, H * 0.003);
  for (let i = 0; i < 14; i++) { const x = W * ((i * 0.071) % 1), y = H - ((t * 0.08 + i * 0.13) % 1) * H; ctx.beginPath(); ctx.arc(x + Math.sin(t + i) * W * 0.01, y, H * 0.008, 0, TAU); ctx.stroke(); }
}
function cityDoc(ctx, W, H, t, idx, seed) {
  skyline(ctx, 0, 0, W, H, t, 'doc' + seed + idx, idx % 2 === 0);
  const y = H * 0.74;
  ctx.fillStyle = '#1a2230'; ctx.fillRect(0, y, W, H * 0.04);
  for (let i = 0; i < 8; i++) ctx.fillRect(W * (i / 7) - W * 0.01, y, W * 0.02, H * 0.26);
  const x = ((t * 0.06) % 1.6) * W - W * 0.6;
  for (let k = 0; k < 4; k++) {
    ctx.fillStyle = '#d9dee5'; rr(ctx, x + k * W * 0.13, y - H * 0.07, W * 0.125, H * 0.065, H * 0.01); ctx.fill();
    ctx.fillStyle = '#ffd23f'; ctx.fillRect(x + k * W * 0.13, y - H * 0.025, W * 0.125, H * 0.008);
    ctx.fillStyle = '#25384d'; for (let j = 0; j < 4; j++) ctx.fillRect(x + k * W * 0.13 + W * (0.01 + j * 0.029), y - H * 0.06, W * 0.02, H * 0.025);
  }
}
function docScene(ctx, W, H, t, theme, idx, f) {
  if (theme === 'ocean') ocean(ctx, W, H, t, idx);
  else if (theme === 'city') cityDoc(ctx, W, H, t, idx, f.tl.ch.id);
  else land(ctx, W, H, t, idx, f);
}
function capitulo(ctx, W, H, t, s, f) {
  docScene(ctx, W, H, t, s.theme, s.idx || 0, f);
  const a = t < 6 ? Math.min(ease(t / 0.8), ease((6 - t) / 0.8)) : 0;
  if (a > 0) {
    ctx.fillStyle = vg(ctx, H * 0.45, H, rgba('#000000', 0), rgba('#000000', 0.65 * a)); ctx.fillRect(0, H * 0.45, W, H * 0.55);
    ctx.globalAlpha = a;
    txt(ctx, s.chapter || '', W * 0.07, H * 0.74, H * 0.05, '#ffd23f', { w: 700, maxW: W * 0.8 });
    txt(ctx, s.title, W * 0.07, H * 0.86, H * 0.1, '#ffffff', { w: 800, maxW: W * 0.86 });
    ctx.globalAlpha = 1;
  }
}
function creditos(ctx, W, H, t, s, f) {
  docScene(ctx, W, H, t * 0.3, s.theme, 3, f);
  ctx.fillStyle = rgba('#03080c', 0.72); ctx.fillRect(0, 0, W, H);
  const lines = [['Roteiro e imagens', 'VisionEngine (IA)'], ['Narração', f.tl.ch.presenter || 'IA do canal'], ['Canal', f.tl.ch.name || ''], ['Produzido no', 'VisionPlay Beta v' + VP.VERSION]];
  const y0 = H * 1.05 - (t / Math.max(8, s.dur)) * H * 1.4;
  lines.forEach(([a, b], i) => { const y = y0 + i * H * 0.22; txt(ctx, a, W / 2, y, H * 0.045, '#9db9bc', { w: 600, align: 'center', fam: FB }); txt(ctx, b, W / 2, y + H * 0.075, H * 0.07, '#ffffff', { w: 800, align: 'center', maxW: W * 0.8 }); });
}

/* ---------- entretenimento ---------- */
function stage(ctx, W, H, t, f, variant, warm) {
  const c = warm || f.tl.ch.color || '#ff7ac0';
  ctx.fillStyle = vg(ctx, 0, H, mix(c, '#12051a', 0.78), '#07020b'); ctx.fillRect(0, 0, W, H);
  for (let y = 0; y < 5; y++) for (let x = 0; x < 12; x++) {
    const a = 0.2 + 0.25 * (0.5 + 0.5 * Math.sin(t * 2 + x * 0.7 + y * 1.3));
    ctx.fillStyle = rgba(c, a); rr(ctx, W * (0.2 + x * 0.05), H * (0.08 + y * 0.075), W * 0.04, H * 0.06, H * 0.01); ctx.fill();
  }
  for (let i = 0; i < 6; i++) {
    ctx.fillStyle = i % 2 ? mix(c, '#3a0a1f', 0.55) : mix(c, '#5c1230', 0.4);
    ctx.fillRect(i * W * 0.028, 0, W * 0.03, H * 0.8); ctx.fillRect(W - (i + 1) * W * 0.028, 0, W * 0.03, H * 0.8);
  }
  ctx.fillStyle = vg(ctx, H * 0.62, H, mix(c, '#1a0a14', 0.7), '#050205'); ctx.fillRect(0, H * 0.62, W, H * 0.38);
  ctx.fillStyle = rgba('#ffffff', 0.06); ctx.beginPath(); ctx.ellipse(W / 2, H * 0.74, W * 0.32, H * 0.06, 0, 0, TAU); ctx.fill();
  for (let i = 0; i < 3; i++) {
    const x = W * (0.25 + i * 0.25), ang = Math.sin(t * 0.6 + i * 2) * 0.35, fx = x + Math.sin(ang) * H * 0.9;
    const g = ctx.createLinearGradient(x, 0, fx, H * 0.8); g.addColorStop(0, rgba('#fff6d6', 0.32)); g.addColorStop(1, rgba('#fff6d6', 0));
    ctx.fillStyle = g; ctx.beginPath(); ctx.moveTo(x - W * 0.01, 0); ctx.lineTo(x + W * 0.01, 0); ctx.lineTo(fx + W * 0.08, H * 0.8); ctx.lineTo(fx - W * 0.08, H * 0.8); ctx.closePath(); ctx.fill();
  }
  const host = looks(f.tl.ch.id + 'host');
  if (variant === 'quiz') {
    for (let i = 0; i < 3; i++) { const x = W * (0.25 + i * 0.25); ctx.fillStyle = shade(c, -0.3); rr(ctx, x - W * 0.07, H * 0.6, W * 0.14, H * 0.2, H * 0.015); ctx.fill(); ctx.fillStyle = ['#ffd23f', '#7cd4ff', '#ff7ac0'][i]; ctx.beginPath(); ctx.arc(x, H * 0.6, H * 0.03, Math.PI, TAU); ctx.fill(); person(ctx, x, H * 0.62, H * 0.24, t + i, looks('q' + i)); }
    ctx.fillStyle = rgba('#04151a', 0.9); rr(ctx, W * 0.24, H * 0.06, W * 0.52, H * 0.14, H * 0.02); ctx.fill();
    txt(ctx, `Pergunta ${1 + Math.floor(t / 20) % 10} de 10`, W / 2, H * 0.15, H * 0.06, '#ffffff', { w: 800, align: 'center' });
    ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = H * 0.012; ctx.beginPath(); ctx.arc(W * 0.8, H * 0.13, H * 0.045, -Math.PI / 2, -Math.PI / 2 + TAU * (1 - (t % 20) / 20)); ctx.stroke();
  } else if (variant === 'cozinha') {
    ctx.fillStyle = '#e9e1d4'; ctx.fillRect(W * 0.15, H * 0.62, W * 0.7, H * 0.06); ctx.fillStyle = '#7a5a3a'; ctx.fillRect(W * 0.17, H * 0.68, W * 0.66, H * 0.2);
    person(ctx, W * 0.5, H * 0.63, H * 0.34, t, host);
    ctx.fillStyle = '#3a3f45'; rr(ctx, W * 0.62, H * 0.53, W * 0.1, H * 0.09, H * 0.01); ctx.fill();
    ctx.strokeStyle = rgba('#ffffff', 0.5); ctx.lineWidth = H * 0.006; ctx.beginPath(); for (let i = 0; i < 3; i++) { const x = W * (0.64 + i * 0.03), y = H * 0.5 - ((t * 0.3 + i * 0.3) % 1) * H * 0.12; ctx.moveTo(x, y + H * 0.05); ctx.quadraticCurveTo(x - W * 0.01, y + H * 0.025, x, y); } ctx.stroke();
    ctx.fillStyle = '#c0392b'; ctx.beginPath(); ctx.arc(W * 0.3, H * 0.6, H * 0.025, 0, TAU); ctx.fill(); ctx.fillStyle = '#27ae60'; ctx.beginPath(); ctx.arc(W * 0.34, H * 0.605, H * 0.02, 0, TAU); ctx.fill();
  } else if (variant === 'sofa') {
    ctx.fillStyle = shade(c, -0.25); rr(ctx, W * 0.22, H * 0.55, W * 0.56, H * 0.2, H * 0.04); ctx.fill(); ctx.fillStyle = shade(c, -0.1); rr(ctx, W * 0.24, H * 0.5, W * 0.52, H * 0.1, H * 0.04); ctx.fill();
    person(ctx, W * 0.38, H * 0.66, H * 0.3, t, host); person(ctx, W * 0.62, H * 0.66, H * 0.3, t + 1, looks(f.tl.ch.id + 'guest'));
  } else {
    person(ctx, W * 0.5, H * 0.72, H * 0.4, t, host);
    if (variant === 'musical') {
      ctx.fillStyle = rgba('#ffd23f', 0.9);
      for (let i = 0; i < 5; i++) { const x = W * (0.15 + i * 0.17) + Math.sin(t + i) * W * 0.02, y = H * 0.55 - ((t * 0.15 + i * 0.2) % 1) * H * 0.4; ctx.beginPath(); ctx.ellipse(x, y, H * 0.018, H * 0.013, -0.4, 0, TAU); ctx.fill(); ctx.fillRect(x + H * 0.013, y - H * 0.06, H * 0.006, H * 0.06); }
    }
    if (variant === 'plateia') {
      const r = rng('conf'); for (let i = 0; i < 40; i++) { ctx.fillStyle = pick(r, ['#ffd23f', '#7cd4ff', '#ff7ac0', '#3ddc84', '#ffffff']); const x = r() * W, y = ((r() + t * 0.12) % 1) * H * 0.7; ctx.fillRect(x, y, H * 0.012, H * 0.006); }
    }
  }
  for (let i = 0; i < 16; i++) { const x = W * (i / 15), y = H * 1.0 + Math.sin(t * 3 + i) * H * 0.008; ctx.fillStyle = '#050208'; ctx.beginPath(); ctx.arc(x, y - H * 0.1, H * 0.05, 0, TAU); ctx.fill(); ctx.fillRect(x - H * 0.06, y - H * 0.06, H * 0.12, H * 0.1); }
}
function quadro(ctx, W, H, t, s, f) { stage(ctx, W, H, t, f, s.variant); lowerThird(ctx, W, H, t, s.title, f.tl.ch.presenter || '', f.tl.ch.color); }

/* ---------- comerciais, chamadas, vinhetas ---------- */
function product(ctx, x, y, s, shape, col, ink, t) {
  ctx.save(); ctx.translate(x, y + Math.sin(t * 2) * s * 0.04); ctx.rotate(Math.sin(t * 1.3) * 0.08);
  ctx.fillStyle = rgba('#000000', 0.22); ctx.beginPath(); ctx.ellipse(s * 0.05, s * 0.62, s * 0.45, s * 0.07, 0, 0, TAU); ctx.fill();
  const light = shade(col, 0.55), dark = shade(col, -0.35);
  if (shape === 'can') {
    ctx.fillStyle = hgr(ctx, -s * 0.3, s * 0.3, light, dark); rr(ctx, -s * 0.28, -s * 0.5, s * 0.56, s * 1.05, s * 0.08); ctx.fill();
    ctx.fillStyle = '#d9dde1'; ctx.beginPath(); ctx.ellipse(0, -s * 0.5, s * 0.28, s * 0.07, 0, 0, TAU); ctx.fill();
    ctx.fillStyle = ink; ctx.fillRect(-s * 0.28, -s * 0.05, s * 0.56, s * 0.18);
    ctx.fillStyle = rgba('#ffffff', 0.35); ctx.fillRect(-s * 0.2, -s * 0.45, s * 0.06, s * 0.9);
  } else if (shape === 'cup') {
    ctx.fillStyle = '#f4efe6'; ctx.beginPath(); ctx.moveTo(-s * 0.32, -s * 0.3); ctx.lineTo(s * 0.32, -s * 0.3); ctx.lineTo(s * 0.24, s * 0.45); ctx.lineTo(-s * 0.24, s * 0.45); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#f4efe6'; ctx.lineWidth = s * 0.07; ctx.beginPath(); ctx.arc(s * 0.36, s * 0.02, s * 0.14, -1.2, 1.2); ctx.stroke();
    ctx.fillStyle = shade(col, -0.2); ctx.beginPath(); ctx.ellipse(0, -s * 0.3, s * 0.32, s * 0.07, 0, 0, TAU); ctx.fill();
    ctx.fillStyle = col; ctx.fillRect(-s * 0.27, s * 0.0, s * 0.54, s * 0.12);
    ctx.strokeStyle = rgba('#ffffff', 0.6); ctx.lineWidth = s * 0.03; ctx.beginPath();
    for (let i = 0; i < 3; i++) { const x = -s * 0.12 + i * s * 0.12, yy = -s * 0.42 - ((t * 0.4 + i * 0.33) % 1) * s * 0.3; ctx.moveTo(x, yy + s * 0.12); ctx.quadraticCurveTo(x - s * 0.05, yy + s * 0.06, x, yy); }
    ctx.stroke();
  } else if (shape === 'shoe') {
    ctx.fillStyle = '#f5f5f5'; ctx.beginPath(); ctx.moveTo(-s * 0.55, s * 0.3); ctx.lineTo(s * 0.6, s * 0.3); ctx.quadraticCurveTo(s * 0.66, s * 0.42, s * 0.55, s * 0.45); ctx.lineTo(-s * 0.55, s * 0.45); ctx.closePath(); ctx.fill();
    ctx.fillStyle = hgr(ctx, -s * 0.5, s * 0.6, light, col); ctx.beginPath(); ctx.moveTo(-s * 0.52, s * 0.3); ctx.quadraticCurveTo(-s * 0.55, -s * 0.15, -s * 0.25, -s * 0.2); ctx.quadraticCurveTo(0, s * 0.0, s * 0.25, s * 0.02); ctx.quadraticCurveTo(s * 0.6, s * 0.1, s * 0.6, s * 0.3); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = ink; ctx.lineWidth = s * 0.03; ctx.beginPath(); for (let i = 0; i < 4; i++) { ctx.moveTo(-s * 0.2 + i * s * 0.09, -s * 0.12 + i * s * 0.04); ctx.lineTo(-s * 0.12 + i * s * 0.09, -s * 0.02 + i * s * 0.04); } ctx.stroke();
  } else if (shape === 'box') {
    ctx.fillStyle = '#e8d3ad'; ctx.fillRect(-s * 0.5, -s * 0.05, s, s * 0.45);
    ctx.fillStyle = '#d6bd91'; ctx.beginPath(); ctx.moveTo(-s * 0.5, -s * 0.05); ctx.lineTo(s * 0.5, -s * 0.05); ctx.lineTo(s * 0.35, -s * 0.55); ctx.lineTo(-s * 0.35, -s * 0.55); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#f2b544'; ctx.beginPath(); ctx.moveTo(-s * 0.3, s * 0.05); ctx.lineTo(s * 0.3, s * 0.05); ctx.lineTo(0, s * 0.32); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#c0392b'; ctx.beginPath(); ctx.arc(-s * 0.08, s * 0.12, s * 0.04, 0, TAU); ctx.arc(s * 0.1, s * 0.11, s * 0.035, 0, TAU); ctx.fill();
  } else if (shape === 'glasses') {
    ctx.strokeStyle = ink; ctx.lineWidth = s * 0.07; ctx.fillStyle = rgba('#bfe3ff', 0.4);
    rr(ctx, -s * 0.55, -s * 0.18, s * 0.45, s * 0.34, s * 0.12); ctx.fill(); ctx.stroke(); rr(ctx, s * 0.1, -s * 0.18, s * 0.45, s * 0.34, s * 0.12); ctx.fill(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(-s * 0.1, -s * 0.05); ctx.quadraticCurveTo(0, -s * 0.14, s * 0.1, -s * 0.05); ctx.stroke();
  } else if (shape === 'card') {
    ctx.fillStyle = hgr(ctx, -s * 0.6, s * 0.6, light, dark); rr(ctx, -s * 0.6, -s * 0.38, s * 1.2, s * 0.76, s * 0.08); ctx.fill();
    ctx.fillStyle = '#e8c35a'; rr(ctx, -s * 0.45, -s * 0.15, s * 0.22, s * 0.17, s * 0.03); ctx.fill();
    ctx.fillStyle = ink; for (let i = 0; i < 4; i++) ctx.fillRect(-s * 0.45 + i * s * 0.26, s * 0.15, s * 0.2, s * 0.05);
  } else if (shape === 'bag') {
    ctx.fillStyle = '#d9b98c'; ctx.beginPath(); ctx.moveTo(-s * 0.4, -s * 0.2); ctx.lineTo(s * 0.4, -s * 0.2); ctx.lineTo(s * 0.34, s * 0.5); ctx.lineTo(-s * 0.34, s * 0.5); ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#27ae60'; ctx.beginPath(); ctx.arc(-s * 0.15, -s * 0.25, s * 0.13, 0, TAU); ctx.fill(); ctx.fillStyle = '#e74c3c'; ctx.beginPath(); ctx.arc(s * 0.12, -s * 0.24, s * 0.12, 0, TAU); ctx.fill();
    ctx.fillStyle = col; ctx.fillRect(-s * 0.36, s * 0.05, s * 0.72, s * 0.14);
  } else { // fone de ouvido
    ctx.strokeStyle = shade(col, 0.2); ctx.lineWidth = s * 0.09; ctx.beginPath(); ctx.arc(0, 0, s * 0.42, Math.PI * 1.05, Math.PI * 1.95); ctx.stroke();
    ctx.fillStyle = hgr(ctx, -s * 0.5, s * 0.5, light, dark); rr(ctx, -s * 0.55, -s * 0.05, s * 0.22, s * 0.38, s * 0.08); ctx.fill(); rr(ctx, s * 0.33, -s * 0.05, s * 0.22, s * 0.38, s * 0.08); ctx.fill();
  }
  ctx.restore();
}
function adSpot(ctx, W, H, t, sp, f) {
  const col = sp.color || '#203040', ink = sp.ink || inkFor(col);
  ctx.fillStyle = col; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = rgba(shade(col, 0.25), 0.5); ctx.beginPath(); ctx.moveTo(W * 0.45, 0); ctx.lineTo(W, 0); ctx.lineTo(W, H); ctx.lineTo(W * 0.3, H); ctx.closePath(); ctx.fill();
  const k = ease(t / 0.6);
  product(ctx, W * 0.7, H * 0.5, H * 0.5 * (0.8 + 0.2 * k), sp.shape, mix(col, '#ffffff', 0.15), ink, t);
  txt(ctx, sp.brand || 'Anunciante', W * 0.07 - (1 - k) * W * 0.05, H * 0.5, H * 0.12, ink, { w: 800, maxW: W * 0.48 });
  if (sp.line) txt(ctx, sp.line, W * 0.07, H * 0.6, H * 0.055, ink, { w: 600, fam: FB, maxW: W * 0.45 });
  tag(ctx, W * 0.05, H * 0.06, sp.mine ? 'Comercial do canal' : 'Comercial', rgba('#000000', 0.35), '#ffffff', H);
}
function promoSpot(ctx, W, H, t, sp, f) {
  const c = sp.color || f.tl.ch.color || '#4aa8ff';
  ctx.fillStyle = shade(c, -0.7); ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 5; i++) {
    const x = ((i * 0.28 + t * 0.12) % 1.4) * W - W * 0.3;
    ctx.fillStyle = i % 2 ? rgba(c, 0.85) : rgba(shade(c, 0.35), 0.5);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + W * 0.08, 0); ctx.lineTo(x - W * 0.12, H); ctx.lineTo(x - W * 0.2, H); ctx.closePath(); ctx.fill();
  }
  ctx.fillStyle = rgba('#000000', 0.45); ctx.fillRect(0, H * 0.3, W, H * 0.42);
  const k = ease(t / 0.5);
  txt(ctx, sp.mine ? 'Chamada do canal' : 'Chamada', W * 0.08, H * 0.4, H * 0.05, c, { w: 700 });
  txt(ctx, sp.program || '', W * 0.08 - (1 - k) * W * 0.1, H * 0.54, H * 0.13, '#ffffff', { w: 800, maxW: W * 0.84 });
  if (sp.when) { font(ctx, H * 0.06, 800); const w = ctx.measureText(sp.when).width + H * 0.06; ctx.fillStyle = c; rr(ctx, W * 0.08, H * 0.6, w, H * 0.09, H * 0.045); ctx.fill(); txt(ctx, sp.when, W * 0.08 + H * 0.03, H * 0.665, H * 0.06, inkFor(c), { w: 800 }); }
  txt(ctx, f.tl.ch.name || '', W * 0.92, H * 0.9, H * 0.05, '#ffffff', { w: 700, align: 'right' });
}
function intervaloScene(ctx, W, H, t, s, f) {
  const spots = s.spots || [];
  let sp = spots[0];
  for (const x of spots) if (x.at <= t) sp = x;
  if (!sp) return sinal(ctx, W, H, t, s, f);
  const lt = t - (sp.at || 0);
  if (sp.kind === 'promo') promoSpot(ctx, W, H, lt, sp, f); else adSpot(ctx, W, H, lt, sp, f);
  ctx.fillStyle = rgba('#ffffff', 0.25); ctx.fillRect(0, H - H * 0.012, W, H * 0.012);
  ctx.fillStyle = '#ffffff'; ctx.fillRect(0, H - H * 0.012, W * clamp(lt / (sp.dur || 30), 0, 1), H * 0.012);
}
function bumper(ctx, W, H, t, s, f) {
  const c = f.tl.ch.color || '#4aa8ff', cx = W / 2, cy = H * 0.46;
  ctx.fillStyle = vg(ctx, 0, H, shade(c, -0.55), shade(c, -0.82)); ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 5; i++) { const p = (t * 0.45 + i / 5) % 1; ctx.strokeStyle = rgba(c, (1 - p) * 0.5); ctx.lineWidth = H * 0.012; ctx.beginPath(); ctx.arc(cx, cy, H * 0.14 + p * H * 0.6, 0, TAU); ctx.stroke(); }
  const k = ease(t / 0.8), sz = H * 0.26 * (0.75 + 0.25 * k);
  ctx.fillStyle = c; rr(ctx, cx - sz / 2, cy - sz / 2, sz, sz, sz * 0.22); ctx.fill();
  ctx.fillStyle = rgba('#ffffff', 0.25); rr(ctx, cx - sz / 2, cy - sz / 2, sz * 0.5, sz, sz * 0.22); ctx.fill();
  txt(ctx, f.tl.ch.initials || 'VP', cx, cy, sz * 0.4, inkFor(c), { align: 'center', base: 'middle', w: 800, maxW: sz * 0.85 });
  txt(ctx, f.tl.ch.name || 'VisionPlay', cx, cy + sz / 2 + H * 0.1, H * 0.075, '#ffffff', { align: 'center', base: 'middle', w: 800, maxW: W * 0.8 });
}
function sinal(ctx, W, H, t, s, f) {
  const c = f.tl.ch.color || '#4aa8ff', cols = [shade(c, 0.6), shade(c, 0.3), c, mix(c, '#ffd23f', 0.5), mix(c, '#ff7ac0', 0.5), shade(c, -0.3), shade(c, -0.6)];
  cols.forEach((col, i) => { ctx.fillStyle = col; ctx.fillRect((W / 7) * i, 0, W / 7 + 1, H); });
  ctx.fillStyle = rgba('#04151a', 0.9); rr(ctx, W * 0.15, H * 0.32, W * 0.7, H * 0.36, H * 0.03); ctx.fill();
  txt(ctx, f.tl.ch.name || 'Canal', W / 2, H * 0.46, H * 0.09, '#ffffff', { align: 'center', w: 800, maxW: W * 0.62 });
  txt(ctx, s.title || 'Programação em montagem', W / 2, H * 0.56, H * 0.05, '#ffd23f', { align: 'center', w: 700, maxW: W * 0.62 });
  txt(ctx, f.tl.note || 'A IA prepara os próximos programas', W / 2, H * 0.63, H * 0.04, '#cfe3e5', { align: 'center', w: 500, fam: FB, maxW: W * 0.62 });
}

/* ---------- despacho e sobreposições ---------- */
const BY_FORMAT = {
  entrevista: { telejornal: entrevistaNews, esportes: entrevistaSport, _: entrevistaNews },
  encerramento: { telejornal: encerramentoNews, esportes: bumper, entretenimento: (c, W, H, t, s, f) => quadro(c, W, H, t, Object.assign({}, s, { variant: 'plateia' }), f), _: encerramentoNews },
};
const SCENES = { vinheta: bumper, escalada, materia, nota, tempo, destaques, jogo, analise, tabela, capitulo, creditos, quadro, intervalo: intervaloScene, sinal };
function ticker(ctx, W, H, t, f) {
  const items = (f.tl.ep && f.tl.ep.parts ? f.tl.ep.parts.filter(s => s.type === 'materia').map(s => s.title) : []).concat([`Você assiste ${f.tl.ch.name}`]);
  const h = H * 0.06, y = H - h;
  ctx.fillStyle = rgba('#04151a', 0.92); ctx.fillRect(0, y, W, h);
  ctx.fillStyle = f.tl.ch.color; ctx.fillRect(0, y, W * 0.12, h);
  txt(ctx, 'Agora', W * 0.06, y + h * 0.7, h * 0.55, inkFor(f.tl.ch.color), { w: 800, align: 'center' });
  ctx.save(); ctx.beginPath(); ctx.rect(W * 0.12, y, W * 0.88, h); ctx.clip();
  font(ctx, h * 0.55, 600, FB);
  const line = items.join('   •   ') + '   •   ', lw = ctx.measureText(line).width || 1;
  const off = (t * W * 0.06) % lw;
  for (let x = W * 0.13 - off; x < W; x += lw) txt(ctx, line, x, y + h * 0.7, h * 0.55, '#ffffff', { w: 600, fam: FB });
  ctx.restore();
}
function overlay(ctx, W, H, f) {
  const ch = f.tl.ch, bs = H * 0.07, c = ch.color || '#4aa8ff';
  ctx.globalAlpha = 0.88; ctx.fillStyle = c; rr(ctx, W - bs * 1.9 - H * 0.035, H * 0.045, bs * 1.9, bs, bs * 0.25); ctx.fill();
  txt(ctx, ch.initials || 'VP', W - bs * 0.95 - H * 0.035, H * 0.045 + bs * 0.56, bs * 0.55, inkFor(c), { align: 'center', base: 'middle', w: 800, maxW: bs * 1.6 }); ctx.globalAlpha = 1;
  let x = W - bs * 1.9 - H * 0.06;
  if (f.live) {
    const d = new Date(f.now || Date.now()), clock = `${VP.u.pad2(d.getHours())}:${VP.u.pad2(d.getMinutes())}`;
    font(ctx, H * 0.04, 700); x -= ctx.measureText(clock).width + H * 0.04 + H * 0.01;
    tag(ctx, x, H * 0.05, clock, rgba('#04151a', 0.8), '#ffffff', H);
    font(ctx, H * 0.04, 700); x -= ctx.measureText('AO VIVO').width + H * 0.04 + H * 0.01;
    tag(ctx, x, H * 0.05, 'AO VIVO', '#ff4d6d', '#ffffff', H);
  }
  if (f.tl.reprise) { font(ctx, H * 0.04, 700); x -= ctx.measureText('REPRISE').width + H * 0.05; tag(ctx, x, H * 0.05, 'REPRISE', '#ffd23f', '#04151a', H); }
}
TV.draw = (ctx, W, H, f) => {
  const seg = f.seg || { type: 'sinal', title: '' };
  const fmt = f.tl.ep ? f.tl.ep.program.format : VP.brain.genreOf(f.tl.ch);
  const table = BY_FORMAT[seg.type];
  const fn = table ? (table[fmt] || table._) : (SCENES[seg.type] || sinal);
  ctx.save();
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.globalAlpha = 1; ctx.setLineDash([]);
  try { fn(ctx, W, H, f.segT, seg, f); } catch (e) { sinal(ctx, W, H, f.segT, { title: seg.title }, f); }
  if (f.live && fmt === 'telejornal' && !['intervalo', 'vinheta', 'sinal', 'tempo'].includes(seg.type)) ticker(ctx, W, H, f.t, f);
  if (seg.type !== 'intervalo') overlay(ctx, W, H, f);
  ctx.restore();
};
TV.still = (canvas, tl, seg, segT, opts = {}) => {
  const w = canvas.clientWidth || 320, h = canvas.clientHeight || Math.round(w * 9 / 16), dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  TV.draw(ctx, w, h, { tl, seg, segT, t: segT, live: !!opts.live, now: Date.now() });
};
})();
