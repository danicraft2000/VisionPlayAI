/* VisionPlay Beta — núcleo: utilitários, constantes (planos, formatos, custos),
   ícones e os canais de demonstração. Tudo escrito do zero, sem bibliotecas. */
(() => {
'use strict';
const VP = window.VP = window.VP || {};
VP.VERSION = '0.5.0';
VP.CODENAME = 'Início da História';
VP.REPO = 'https://github.com/danicraft2000/VisionPlayAI';

/* ---------- utilitários ---------- */
const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ESC[c]);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;

function hashStr(s) { // FNV-1a 32 bits
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}
function rng(seed) { // mulberry32: aleatório determinístico a partir de uma semente
  let a = (typeof seed === 'number' ? seed : hashStr(String(seed))) >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (r, arr) => arr[Math.floor(r() * arr.length) % arr.length];
function shuffle(r, arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
const uid = p => `${p}-${Math.random().toString(36).slice(2, 7)}${(Date.now() % 46656).toString(36)}`;

/* SHA-256 escrito do zero (usado no registro de créditos encadeado). */
const SHA_K = [], SHA_H = [];
{
  const frac = x => ((x - Math.floor(x)) * 4294967296) >>> 0;
  let n = 2;
  while (SHA_K.length < 64) {
    let prime = true;
    for (let d = 2; d * d <= n; d++) if (n % d === 0) { prime = false; break; }
    if (prime) { if (SHA_H.length < 8) SHA_H.push(frac(Math.sqrt(n))); SHA_K.push(frac(Math.cbrt(n))); }
    n++;
  }
}
const ror = (x, n) => (x >>> n) | (x << (32 - n));
function sha256(str) {
  const bytes = new TextEncoder().encode(String(str));
  const len = bytes.length, total = ((len + 9 + 63) >> 6) << 6;
  const m = new Uint8Array(total); m.set(bytes); m[len] = 0x80;
  const dv = new DataView(m.buffer);
  dv.setUint32(total - 8, Math.floor(len / 0x20000000)); dv.setUint32(total - 4, (len * 8) >>> 0);
  const h = SHA_H.slice(), w = new Uint32Array(64);
  for (let i = 0; i < total; i += 64) {
    for (let t = 0; t < 16; t++) w[t] = dv.getUint32(i + t * 4);
    for (let t = 16; t < 64; t++) {
      const a = w[t - 15], b = w[t - 2];
      w[t] = (w[t - 16] + (ror(a, 7) ^ ror(a, 18) ^ (a >>> 3)) + w[t - 7] + (ror(b, 17) ^ ror(b, 19) ^ (b >>> 10))) >>> 0;
    }
    let [A, B, C, D, E, F, G, H] = h;
    for (let t = 0; t < 64; t++) {
      const t1 = (H + (ror(E, 6) ^ ror(E, 11) ^ ror(E, 25)) + ((E & F) ^ (~E & G)) + SHA_K[t] + w[t]) >>> 0;
      const t2 = ((ror(A, 2) ^ ror(A, 13) ^ ror(A, 22)) + ((A & B) ^ (A & C) ^ (B & C))) >>> 0;
      H = G; G = F; F = E; E = (D + t1) >>> 0; D = C; C = B; B = A; A = (t1 + t2) >>> 0;
    }
    h[0] = (h[0] + A) >>> 0; h[1] = (h[1] + B) >>> 0; h[2] = (h[2] + C) >>> 0; h[3] = (h[3] + D) >>> 0;
    h[4] = (h[4] + E) >>> 0; h[5] = (h[5] + F) >>> 0; h[6] = (h[6] + G) >>> 0; h[7] = (h[7] + H) >>> 0;
  }
  return h.map(x => x.toString(16).padStart(8, '0')).join('');
}

/* ---------- datas e horários (sempre no horário local) ---------- */
const pad2 = n => String(n).padStart(2, '0');
const dateKey = d => `${d.getFullYear()}${pad2(d.getMonth() + 1)}${pad2(d.getDate())}`;
const keyToDate = k => new Date(+k.slice(0, 4), +k.slice(4, 6) - 1, +k.slice(6, 8));
const addDays = (d, n) => { const x = new Date(d); x.setDate(x.getDate() + n); return x; };
const weekdayOf = k => keyToDate(k).getDay();
const hmToMin = s => { const [h, m] = String(s).split(':').map(Number); return (h || 0) * 60 + (m || 0); };
const minToHM = m => `${pad2(Math.floor(m / 60) % 24)}:${pad2(Math.floor(m % 60))}`;
const hm = ms => { const d = new Date(ms); return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`; };
const WEEK = ['Dom', 'Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb'];
const WEEK_FULL = ['domingo', 'segunda', 'terça', 'quarta', 'quinta', 'sexta', 'sábado'];
const MONTHS = ['jan', 'fev', 'mar', 'abr', 'mai', 'jun', 'jul', 'ago', 'set', 'out', 'nov', 'dez'];
function fmtDay(k) { const d = keyToDate(k); return `${pad2(d.getDate())}/${pad2(d.getMonth() + 1)}`; }
function dayLabel(k, now = Date.now()) {
  const today = dateKey(new Date(now));
  if (k === today) return 'Hoje';
  if (k === dateKey(addDays(new Date(now), -1))) return 'Ontem';
  if (k === dateKey(addDays(new Date(now), 1))) return 'Amanhã';
  const d = keyToDate(k);
  return `${WEEK[d.getDay()]}, ${d.getDate()} ${MONTHS[d.getMonth()]}`;
}
function rel(ts, now = Date.now()) { // "há 2 h", "em 1 h 20", "agora"
  const d = Math.round((ts - now) / 60000), a = Math.abs(d);
  if (a < 1) return 'agora';
  let s;
  if (a < 60) s = `${a} min`;
  else if (a < 1440) { const h = Math.floor(a / 60), m = a % 60; s = m && h < 10 ? `${h} h ${pad2(m)}` : `${h} h`; }
  else { const dd = Math.round(a / 1440); s = dd === 1 ? '1 dia' : `${dd} dias`; }
  return d < 0 ? `há ${s}` : `em ${s}`;
}
function fmtDur(sec) {
  sec = Math.max(0, Math.floor(sec));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}:${pad2(m)}:${pad2(s)}` : `${m}:${pad2(s)}`;
}
const fmtMin = min => min >= 60 ? `${Math.floor(min / 60)} h${min % 60 ? ' ' + pad2(min % 60) : ''}` : `${min} min`;
const brl = v => v === 0 ? 'Grátis' : 'R$ ' + v.toFixed(2).replace('.', ',');
const num = n => Math.round(n).toLocaleString('pt-BR');
function weekKey(ms) { // segunda-feira da semana, como chave
  const d = new Date(ms); const wd = (d.getDay() + 6) % 7;
  return dateKey(addDays(new Date(d.getFullYear(), d.getMonth(), d.getDate()), -wd));
}

/* ---------- cores ---------- */
function hexToRgb(hex) {
  let h = String(hex).replace('#', '');
  if (h.length === 3) h = h.split('').map(c => c + c).join('');
  const n = parseInt(h, 16) || 0;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const rgbToHex = (r, g, b) => '#' + [r, g, b].map(v => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0')).join('');
function mix(a, b, t) { const A = hexToRgb(a), B = hexToRgb(b); return rgbToHex(lerp(A[0], B[0], t), lerp(A[1], B[1], t), lerp(A[2], B[2], t)); }
const shade = (hex, t) => t >= 0 ? mix(hex, '#ffffff', t) : mix(hex, '#000000', -t);
function lum(hex) {
  const c = hexToRgb(hex).map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
const inkFor = hex => lum(hex) > 0.3 ? '#06141a' : '#ffffff';
const rgba = (hex, a) => { const [r, g, b] = hexToRgb(hex); return `rgba(${r},${g},${b},${a})`; };

VP.u = { esc, clamp, lerp, hashStr, rng, pick, shuffle, uid, sha256, pad2, dateKey, keyToDate, addDays, weekdayOf,
  hmToMin, minToHM, hm, WEEK, WEEK_FULL, MONTHS, fmtDay, dayLabel, rel, fmtDur, fmtMin, brl, num, weekKey,
  hexToRgb, rgbToHex, mix, shade, lum, inkFor, rgba };

/* ---------- regras do produto (espelham configs/plans.yaml do VisionEngine) ---------- */
VP.LEAD_MIN = 120; // a IA gera cada episódio 2 horas antes de ir ao ar

VP.PLANS = {
  free:   { id: 'free',   name: 'Free',   price: 0,     credits: 60,   period: 'month', window: 10, windowPct: 50, emergency: 5,   channels: 1,  programs: 3,   maxRes: '480p' },
  plus:   { id: 'plus',   name: 'Plus',   price: 24.9,  credits: 400,  period: 'week',  window: 8,  windowPct: 30, emergency: 40,  channels: 1,  programs: 10,  maxRes: '720p' },
  pro:    { id: 'pro',    name: 'Pro',    price: 59.9,  credits: 1200, period: 'week',  window: 6,  windowPct: 25, emergency: 120, channels: 3,  programs: 30,  maxRes: '720p' },
  studio: { id: 'studio', name: 'Studio', price: 199.9, credits: 4000, period: 'week',  window: 5,  windowPct: 20, emergency: 400, channels: 10, programs: 100, maxRes: '720p' },
};
VP.PLAN_ORDER = ['free', 'plus', 'pro', 'studio'];
VP.RES = { '480p': 1, '720p': 2 };            // multiplicador de custo
VP.cost = (seconds, res = '480p') => Math.ceil(seconds / 10) * (VP.RES[res] || 1); // 1 crédito = 10 s em 480p
VP.windowCap = plan => Math.ceil(plan.credits * plan.windowPct / 100);

VP.FORMATS = {
  telejornal:     { label: 'Telejornal',     plural: 'Telejornais',    slot: true,  def: 30, color: '#4aa8ff', parts: 'Matérias',  hint: 'Escalada, matérias, entrevista, previsão do tempo e encerramento.' },
  esportes:       { label: 'Esportes',       plural: 'Esportes',       slot: true,  def: 45, color: '#3ddc84', parts: 'Blocos',    hint: 'Gols da rodada, jogo, análise tática, entrevista e tabela.' },
  documentario:   { label: 'Documentário',   plural: 'Documentários',  slot: true,  def: 40, color: '#f4a259', parts: 'Partes',    hint: 'Cada episódio é um capítulo da série, dividido em partes.' },
  entretenimento: { label: 'Entretenimento', plural: 'Entretenimento', slot: true,  def: 45, color: '#ff7ac0', parts: 'Quadros',   hint: 'Auditório, música, culinária, quiz e entrevistas.' },
  comercial:      { label: 'Comercial',      plural: 'Comerciais',     slot: false, def: 30, color: '#ffd23f', parts: 'Spot',      hint: 'Spot de 15, 30 ou 60 segundos exibido nos intervalos.' },
  chamada:        { label: 'Chamada',        plural: 'Chamadas',       slot: false, def: 20, color: '#b9a3ff', parts: 'Spot',      hint: 'Divulga um programa do canal nos intervalos: dia e horário.' },
};
VP.FORMAT_ORDER = ['telejornal', 'esportes', 'documentario', 'entretenimento', 'comercial', 'chamada'];

VP.TONES = ['Sério e direto', 'Leve e descontraído', 'Jovem e acelerado', 'Institucional', 'Narrativo e calmo'];
VP.PACES = ['Calmo', 'Médio', 'Acelerado'];
VP.AUDIENCES = ['Livre para todos', 'Jovem', 'Adulto', 'Famílias'];
VP.LICENSES = ['Própria (eu gravei ou criei)', 'Licenciada (tenho contrato)', 'Creative Commons BY', 'Creative Commons BY-SA', 'CC0 / domínio público'];
VP.REF_KINDS = ['Vídeo', 'Imagem', 'Roteiro', 'Áudio', 'Link de referência'];
VP.SHAPES = { cup: 'Copo de café', can: 'Lata', shoe: 'Tênis', box: 'Caixa de pizza', glasses: 'Óculos', card: 'Cartão', bag: 'Sacola', phones: 'Fone de ouvido' };
VP.DOC_THEMES = { land: 'Natureza e paisagens', ocean: 'Oceanos e rios', city: 'Cidades e ciência' };
VP.SWATCHES = ['#4aa8ff', '#3ddc84', '#f4a259', '#ff7ac0', '#7cd4ff', '#ffd23f', '#b9a3ff', '#ff8a5c', '#5eead4', '#e2e8f0'];

VP.FRAUD_RULES = [
  ['Uma conta Free por pessoa e por dispositivo', 'Criar várias contas para somar créditos grátis bloqueia todas elas.'],
  ['E-mail e telefone verificados', 'E-mails descartáveis são recusados no cadastro.'],
  ['Créditos são pessoais', 'Não podem ser vendidos, transferidos nem somados entre contas.'],
  ['Créditos não acumulam', 'Na renovação o saldo volta ao valor do plano. A emergência vale só dentro da semana.'],
  ['Registro de uso à prova de alteração', 'Cada movimento entra num registro encadeado por SHA-256. Se alguém mexer, os créditos congelam.'],
  ['Teto por janela de uso', 'Mesmo com saldo, cada janela de 5 a 10 horas tem um limite. Isso impede robôs de gastar tudo de uma vez.'],
  ['Troca de plano com intervalo', 'Na simulação do Beta, só dá para trocar de plano a cada 5 minutos.'],
  ['Estorno fraudulento', 'Contestar uma cobrança legítima cancela o plano e bane a conta. Pagamentos estão desligados no Beta.'],
  ['Conta paga não se compartilha', 'Muitos dispositivos ao mesmo tempo bloqueiam a sessão.'],
  ['Cupons de uso único', 'Códigos promocionais valem uma vez por pessoa e são conferidos no servidor.'],
];

/* ---------- ícones (SVG próprio, traço) ---------- */
const C = (cx, cy, r) => `M${cx - r} ${cy}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
const ICONS = {
  play: 'M8 5v14l11-7z', pause: 'M7 5h4v14H7zM13 5h4v14h-4z',
  home: 'M4 11l8-7 8 7v9h-5v-6H9v6H4z',
  live: `${C(12, 12, 2)}M7.8 7.8a6 6 0 0 0 0 8.4M16.2 7.8a6 6 0 0 1 0 8.4M5 5a10 10 0 0 0 0 14M19 5a10 10 0 0 1 0 14`,
  bell: 'M18 16v-5a6 6 0 1 0-12 0v5l-2 2h16zM10 21a2 2 0 0 0 4 0',
  like: 'M7 11v9H4v-9zM7 11l4-7c1.3 0 2.6 1 2.3 2.6L12.6 10H18a2 2 0 0 1 2 2.3l-1.2 6A2 2 0 0 1 16.8 20H7',
  save: 'M6 4h12v17l-6-4-6 4z', plus: 'M12 5v14M5 12h14', check: 'M5 12l5 5L20 7',
  search: `${C(11, 11, 7)}M20 20l-4-4`, full: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5',
  link: 'M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1',
  chat: 'M4 5h16v11H9l-5 4z', spark: 'M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2z',
  grid: 'M4 5h16M4 10h16M4 15h16M4 20h10', film: 'M4 5h16v14H4zM8 5v14M16 5v14M4 9h4M4 15h4M16 9h4M16 15h4',
  coin: `${C(12, 12, 9)}M12 7v10M15 9.5h-4a1.5 1.5 0 0 0 0 3h2a1.5 1.5 0 0 1 0 3H9`,
  user: `${C(12, 8, 4)}M4 21a8 8 0 0 1 16 0`, left: 'M15 6l-6 6 6 6', right: 'M9 6l6 6-6 6',
  x: 'M6 6l12 12M18 6L6 18', edit: 'M4 20h4L19 9l-4-4L4 16z', trash: 'M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13',
  download: 'M12 4v11M7 10l5 5 5-5M5 20h14', copy: 'M8 8h11v12H8zM5 16V4h11',
  shield: 'M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z', cam: 'M3 7h12v10H3zM15 10l6-3v10l-6-3z',
  clock: `${C(12, 12, 9)}M12 7v5l3 2`, back: 'M15 6l-6 6 6 6', bolt: 'M13 3L5 14h6l-1 7 8-11h-6z',
  layers: 'M12 3l9 5-9 5-9-5zM3 13l9 5 9-5', star: 'M12 3l2.8 5.8 6.2.9-4.5 4.4 1 6.2L12 17.3 6.5 20.3l1-6.2L3 9.7l6.2-.9z',
};
const FILLED = new Set(['play', 'pause']);
VP.ico = (n, cls = '') => `<svg class="i${FILLED.has(n) ? ' f' : ''}${cls ? ' ' + cls : ''}" viewBox="0 0 24 24" aria-hidden="true"><path d="${ICONS[n] || ''}"/></svg>`;
VP.LOGO = '<svg viewBox="0 0 40 40" aria-hidden="true"><path d="M2 20C8 9 14 5 20 5s12 4 18 15c-6 11-12 15-18 15S8 31 2 20z" fill="#ffd23f"/><path d="M16 13v14l11.5-7z" fill="#04151a"/></svg>';

/* ---------- canais de demonstração (fictícios) ---------- */
const ALL = [0, 1, 2, 3, 4, 5, 6], WEEKDAYS = [1, 2, 3, 4, 5];
VP.SEED = {
  channels: [
    { id: 'c-pauta', name: 'Pauta 24h', handle: 'pauta24h', color: '#4aa8ff', initials: 'P24', genre: 'telejornal', followers: 18420,
      presenter: 'Clara Nogueira (IA)', tone: 'Sério e direto', pace: 'Médio', audience: 'Livre para todos',
      desc: 'Notícias o dia inteiro, com telejornais escritos e apresentados pela IA.',
      instructions: 'Prioridade para serviço: trânsito, clima e saúde. Linguagem simples, sem sensacionalismo.' },
    { id: 'c-arena', name: 'Arena VP', handle: 'arenavp', color: '#3ddc84', initials: 'AR', genre: 'esportes', followers: 25110,
      presenter: 'Beto Rocha (IA)', tone: 'Jovem e acelerado', pace: 'Acelerado', audience: 'Livre para todos',
      desc: 'Resenhas, gols e análises da liga fictícia do Vale.',
      instructions: 'Narração animada, sempre mostrar a tabela no fim. Respeito a todos os times.' },
    { id: 'c-trilhas', name: 'Trilhas Doc', handle: 'trilhasdoc', color: '#f4a259', initials: 'TD', genre: 'documentario', followers: 9870,
      presenter: 'Ivo Matos (IA)', tone: 'Narrativo e calmo', pace: 'Calmo', audience: 'Famílias',
      desc: 'Documentários em capítulos sobre natureza, oceanos e cidades.',
      instructions: 'Ritmo contemplativo, narração em terceira pessoa, dados sempre com fonte.' },
    { id: 'c-palco', name: 'Palco Mix', handle: 'palcomix', color: '#ff7ac0', initials: 'PM', genre: 'entretenimento', followers: 31200,
      presenter: 'Duda Lins (IA)', tone: 'Leve e descontraído', pace: 'Acelerado', audience: 'Famílias',
      desc: 'Auditório, música, culinária e quiz todos os dias.',
      instructions: 'Humor leve e para toda a família. Quiz com perguntas de conhecimentos gerais.' },
    { id: 'c-porto', name: 'Porto Claro Agora', handle: 'portoclaro', color: '#7cd4ff', initials: 'PC', genre: 'telejornal', followers: 6340,
      presenter: 'Rui Campos (IA)', tone: 'Institucional', pace: 'Médio', audience: 'Livre para todos',
      desc: 'Jornalismo local da cidade fictícia de Porto Claro e região.',
      instructions: 'Foco em bairros, serviços públicos e esporte local.' },
  ],
  programs: [
    { id: 'p-pa-madr', channelId: 'c-pauta', name: 'Pauta Madrugada', format: 'telejornal', days: ALL, start: '01:00', dur: 30, desc: 'Resumo das notícias para quem está acordado.' },
    { id: 'p-pa-manha', channelId: 'c-pauta', name: 'Pauta Manhã', format: 'telejornal', days: ALL, start: '06:00', dur: 90, desc: 'Trânsito, clima e as notícias para começar o dia.' },
    { id: 'p-pa-meio', channelId: 'c-pauta', name: 'Pauta Meio-Dia', format: 'telejornal', days: WEEKDAYS, start: '12:00', dur: 60, desc: 'As notícias da manhã e os serviços da tarde.' },
    { id: 'p-pa-noite', channelId: 'c-pauta', name: 'Pauta Noite', format: 'telejornal', days: ALL, start: '20:00', dur: 60, desc: 'O principal telejornal do canal, com entrevista ao vivo.' },
    { id: 'p-pa-inv', channelId: 'c-pauta', name: 'Pauta Investiga', format: 'documentario', days: [5], start: '22:00', dur: 45, theme: 'city', desc: 'Reportagens longas sobre como a cidade funciona.' },
    { id: 'p-ar-bomdia', channelId: 'c-arena', name: 'Bom Dia Arena', format: 'esportes', days: ALL, start: '08:00', dur: 60, desc: 'As notícias dos clubes logo cedo.' },
    { id: 'p-ar-resenha', channelId: 'c-arena', name: 'Resenha da Rodada', format: 'esportes', days: WEEKDAYS, start: '13:00', dur: 60, desc: 'Debate e análise da rodada da liga.' },
    { id: 'p-ar-aovivo', channelId: 'c-arena', name: 'Arena Ao Vivo', format: 'esportes', days: [0, 3, 6], start: '16:00', dur: 120, desc: 'O jogo da rodada, lance a lance.' },
    { id: 'p-ar-gols', channelId: 'c-arena', name: 'Gols da Noite', format: 'esportes', days: ALL, start: '23:00', dur: 45, desc: 'Todos os gols do dia e a tabela atualizada.' },
    { id: 'p-td-oceanos', channelId: 'c-trilhas', name: 'Oceanos', format: 'documentario', days: ALL, start: '15:00', dur: 45, theme: 'ocean', desc: 'A vida que existe debaixo d\'água.' },
    { id: 'p-td-cidades', channelId: 'c-trilhas', name: 'Cidades por Dentro', format: 'documentario', days: ALL, start: '18:00', dur: 40, theme: 'city', desc: 'O que faz uma cidade funcionar de madrugada.' },
    { id: 'p-td-brasil', channelId: 'c-trilhas', name: 'Brasil Profundo', format: 'documentario', days: ALL, start: '21:00', dur: 50, theme: 'land', desc: 'Rios, serras e quem vive longe das capitais.' },
    { id: 'p-pm-cozinha', channelId: 'c-palco', name: 'Cozinha da Duda', format: 'entretenimento', days: ALL, start: '11:00', dur: 45, desc: 'Receitas rápidas com ingredientes de feira.' },
    { id: 'p-pm-quiz', channelId: 'c-palco', name: 'Quiz Relâmpago', format: 'entretenimento', days: ALL, start: '17:00', dur: 30, desc: 'Perguntas rápidas e prêmios para a plateia.' },
    { id: 'p-pm-aud', channelId: 'c-palco', name: 'Auditório Mix', format: 'entretenimento', days: ALL, start: '19:00', dur: 90, desc: 'Música, desafios e convidados no palco.' },
    { id: 'p-pm-noite', channelId: 'c-palco', name: 'Noite de Palco', format: 'entretenimento', days: [5, 6], start: '22:00', dur: 60, desc: 'Shows e humor no fim de semana.' },
    { id: 'p-pc-1ed', channelId: 'c-porto', name: 'Porto Claro 1ª Edição', format: 'telejornal', days: WEEKDAYS, start: '07:00', dur: 60, desc: 'As notícias dos bairros pela manhã.' },
    { id: 'p-pc-bola', channelId: 'c-porto', name: 'Bola na Rede Local', format: 'esportes', days: ALL, start: '12:30', dur: 30, desc: 'O futebol amador e os clubes da cidade.' },
    { id: 'p-pc-2ed', channelId: 'c-porto', name: 'Porto Claro 2ª Edição', format: 'telejornal', days: ALL, start: '19:00', dur: 45, desc: 'O resumo do dia na cidade.' },
  ],
};
for (const p of VP.SEED.programs) { p.seed = true; p.res = '720p'; p.createdAt = 0; }
for (const c of VP.SEED.channels) c.seed = true;
})();
