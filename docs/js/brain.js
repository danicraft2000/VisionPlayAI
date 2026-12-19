/* VisionPlay Beta — "cérebro" de programação.
   Monta o espelho de cada episódio (matérias, blocos, capítulos, quadros),
   a grade de 24 horas de cada canal (com reprises, intervalos e vitrine)
   e as falas do chat. É determinístico: a mesma data gera o mesmo episódio.
   No VisionEngine (Python) a mesma lógica vive em visionengine/channel/. */
(() => {
'use strict';
const VP = window.VP;
const { rng, pick, shuffle, clamp, dateKey, keyToDate, addDays, weekdayOf, hmToMin, fmtDay, pad2, dayLabel } = VP.u;
const B = VP.brain = {};
const LEAD = VP.LEAD_MIN * 60000;
const D = () => VP.data; // preenchido pelo app: canais, programas e estado do usuário

/* ---------- acervo de pautas (conteúdo fictício) ---------- */
const NEWS = [
  ['Chuva forte alaga ruas da Zona Norte de Porto Claro', 'rain'],
  ['Nova linha de ônibus elétrico começa a circular na capital', 'traffic'],
  ['Feira de tecnologia reúne 300 startups no centro de convenções', 'tech'],
  ['Preço do tomate sobe 12% e pesa no bolso do consumidor', 'market'],
  ['Escola pública de Serra Alta vence olimpíada de robótica', 'school'],
  ['Campanha de vacinação contra a gripe é ampliada para todas as idades', 'health'],
  ['Ponte histórica de Vale Verde passa por restauração', 'city'],
  ['Festival de inverno movimenta hotéis e restaurantes da serra', 'culture'],
  ['Frente fria derruba as temperaturas no fim de semana', 'weather'],
  ['Mutirão retira duas toneladas de lixo da praia do Farol', 'nature'],
  ['Hospital regional inaugura nova ala de pediatria', 'health'],
  ['Moradores pedem mais iluminação na praça do bairro Aurora', 'city'],
  ['Cooperativa de agricultores bate recorde na colheita de café', 'nature'],
  ['Biblioteca municipal ganha acervo digital e abre até as 22h', 'culture'],
  ['Obras no viaduto mudam o trânsito a partir de segunda-feira', 'traffic'],
  ['Universidade cria sensor barato para avisar sobre enchentes', 'tech'],
  ['Feira livre de Nova Aurora completa 50 anos', 'market'],
  ['Projeto ensina programação para idosos em centros comunitários', 'school'],
  ['Parque estadual reabre trilhas depois das chuvas', 'nature'],
  ['Porto de Porto Claro registra movimento recorde de cargas', 'city'],
  ['Comércio abre 1.200 vagas temporárias para o fim de ano', 'market'],
  ['Ciclovia nova liga a zona sul ao centro em 20 minutos', 'traffic'],
  ['Orquestra jovem se apresenta de graça no teatro municipal', 'culture'],
  ['Calor de 35 graus lota parques e piscinas públicas', 'weather'],
];
const NOTES = ['Rodízio de carros suspenso no feriado', 'Postos de saúde abrem no sábado', 'Inscrições abertas para cursos gratuitos',
  'Linha 4 do metrô terá horário estendido', 'Prazo para regularizar o título termina sexta', 'Feira de adoção de animais no domingo'];
const REPORTERS = ['Lia Prado', 'Caio Torres', 'Marina Bento', 'Téo Ramos', 'Júlia Faria', 'Davi Lemos', 'Nina Couto', 'Enzo Paiva'];
const GUESTS = ['Helena Dias, secretária de Obras', 'Otávio Reis, pesquisador', 'Sara Mota, economista', 'Paula Viana, médica',
  'Lucas Brito, diretor do festival', 'Renata Luz, urbanista'];
const CITIES = ['Porto Claro', 'Vale Verde', 'Serra Alta', 'Nova Aurora', 'Planalto', 'Farol'];
const TOPIC_WORDS = [
  [/tr[aâ]nsito|mobilidade|[oô]nibus/i, 'traffic'], [/clima|tempo|chuva/i, 'rain'], [/economia|pre[cç]o|mercado|emprego/i, 'market'],
  [/tecnologia|ci[eê]ncia|inova/i, 'tech'], [/sa[uú]de|hospital|vacina/i, 'health'], [/educa|escola|ensino/i, 'school'],
  [/cultura|arte|m[uú]sica|teatro/i, 'culture'], [/ambiente|natureza|praia|rio/i, 'nature'], [/cidade|bairro|obra/i, 'city'],
];

const TEAMS = [['Atlético Vale Verde', 'AVV', '#2e9d5b'], ['Porto Claro FC', 'PCF', '#2f74e0'], ['Serra Alta EC', 'SAE', '#d0453a'],
  ['União Aurora', 'UNA', '#f2c230'], ['Real Planalto', 'RPL', '#8a52c9'], ['Maré EC', 'MAR', '#1aa39a'],
  ['Estrela do Vale', 'EDV', '#ec8a2f'], ['Nova Aurora FC', 'NAF', '#e8edf2']];

const DOC_SERIES = {
  'p-td-brasil': ['As nascentes', 'O caminho do rio', 'Gente da serra', 'Cerrado em flor', 'O sertão que canta', 'Mangues e marés', 'Floresta de pé', 'Cidades do interior', 'Estradas de terra', 'A volta das chuvas'],
  'p-td-oceanos': ['Recifes de coral', 'Correntes frias', 'Gigantes do mar', 'Luz no fundo', 'Tartarugas viajantes', 'Ilhas e ventos', 'O plâncton que alimenta tudo', 'Noite no recife'],
  'p-td-cidades': ['Os túneis do metrô', 'Mercados de madrugada', 'A rede de água', 'Telhados verdes', 'Quem acende a cidade', 'O caminho do lixo', 'A central do trânsito'],
  'p-pa-inv': ['Para onde vai a chuva', 'O preço da passagem', 'Quem cuida das pontes', 'A conta de luz por dentro', 'Escolas que viraram exemplo'],
};
const DOC_GENERIC = {
  land: ['Primeiros passos', 'Terra e água', 'Vozes do lugar', 'Estações', 'Memórias', 'O futuro da paisagem'],
  ocean: ['A superfície', 'Águas rasas', 'Vida no recife', 'Mar aberto', 'As profundezas', 'O retorno'],
  city: ['A cidade acorda', 'Bastidores', 'Quem faz funcionar', 'Os números', 'Problemas e soluções', 'O amanhã'],
};
const DOC_PARTS = {
  land: ['Amanhecer', 'A paisagem', 'Quem vive aqui', 'O desafio', 'O que fica'],
  ocean: ['Superfície', 'Águas rasas', 'O recife', 'Mar aberto', 'Profundezas'],
  city: ['A cidade dorme', 'Os bastidores', 'Quem trabalha', 'Os números', 'O amanhã'],
};
const QUADROS = [['Desafio da plateia', 'plateia'], ['Musical ao vivo', 'musical'], ['Entrevista no sofá', 'sofa'], ['Receita relâmpago', 'cozinha'],
  ['Quiz de 1 minuto', 'quiz'], ['Talentos da casa', 'musical'], ['Bastidores do palco', 'plateia'], ['Dança dos convidados', 'musical']];
const COZINHA = [['Entrada fresca', 'cozinha'], ['Prato principal', 'cozinha'], ['Sobremesa da casa', 'cozinha'], ['Dica de feira', 'cozinha'], ['Pergunta do público', 'sofa']];
const QUIZ = [['Rodada de aquecimento', 'quiz'], ['Rodada de geografia', 'quiz'], ['Rodada de música', 'quiz'], ['Rodada final', 'quiz'], ['Prêmio da noite', 'plateia']];

const ADS = [
  { brand: 'Café Serra Alta', line: 'Torrado na montanha', color: '#6b3a24', ink: '#ffe9c9', shape: 'cup' },
  { brand: 'Refri Maré', line: 'Gelado do jeito certo', color: '#0f7ea8', ink: '#e8fbff', shape: 'can' },
  { brand: 'Tênis Pulso', line: 'Corra a cidade', color: '#20232a', ink: '#e9ff70', shape: 'shoe' },
  { brand: 'Forno Vivo', line: 'Pizza em 30 minutos', color: '#b8401f', ink: '#fff1d6', shape: 'box' },
  { brand: 'Ótica Lúmen', line: 'Enxergue o detalhe', color: '#e8e1d5', ink: '#1d2a33', shape: 'glasses' },
  { brand: 'Conta Aurora', line: 'Conta digital sem tarifa', color: '#123f63', ink: '#9fe7ff', shape: 'card' },
  { brand: 'Mercado Cesta Cheia', line: 'Ofertas toda quarta', color: '#2f7d32', ink: '#fff7d1', shape: 'bag' },
  { brand: 'Fone Onda', line: 'Som sem fio o dia todo', color: '#4b2a77', ink: '#f3e8ff', shape: 'phones' },
];

const CHAT = {
  telejornal: ['Boa noite, equipe!', 'Aqui em Vale Verde também choveu muito', 'Que matéria importante', 'Assisto todo dia', 'A apresentadora de IA manda bem',
    'Manda um salve pra Serra Alta!', 'Quando volta a previsão do tempo?', 'Essa ponte precisava mesmo de reforma', 'Ótima entrevista', 'Informação sem enrolação'],
  esportes: ['Que golaço!', 'Juiz, olha o VAR!', 'Vamos, Porto Claro!', 'Esse time tá voando', 'Mostra o replay de novo', 'Análise perfeita',
    'Quem ganha a rodada?', 'Defesa absurda do goleiro', 'Tabela embolada demais', 'Vai ter virada'],
  documentario: ['Que imagens lindas', 'Aprendendo muito hoje', 'Narração muito calma', 'Quero visitar esse lugar', 'Próximo capítulo é amanhã?',
    'A natureza é incrível', 'Assistindo com meus filhos', 'Que trilha sonora boa'],
  entretenimento: ['Kkkk muito bom', 'Essa plateia é animada', 'Quero participar do quiz', 'Que receita fácil', 'Canta mais uma!',
    'Melhor programa da noite', 'Alguém sabe a resposta?', 'Que apresentadora carismática'],
};
const NICKS = ['ana_vv', 'rafa10', 'dudu.tv', 'mari_sa', 'joao.pc', 'bia_luz', 'gui_play', 'leo_serra', 'carol.m', 'pedrinho', 'tati_n', 'vini.aurora', 'lu_costa', 'fefe', 'marcos_r', 'nanda'];
const NICK_COLORS = ['#7cd4ff', '#ffd23f', '#ff9ec7', '#9be89b', '#ffb37a', '#c7b4ff', '#7ef0e0'];
B.TEAMS = TEAMS; B.ADS = ADS; B.CITIES = CITIES;

/* ---------- cache simples ---------- */
const cache = new Map();
function cached(key, fn) {
  if (cache.has(key)) return cache.get(key);
  if (cache.size > 800) cache.clear();
  const v = fn(); cache.set(key, v); return v;
}
B.clearCache = () => cache.clear();

/* ---------- utilidades de horário ---------- */
const startMs = (p, dk) => { const d = keyToDate(dk); return new Date(d.getFullYear(), d.getMonth(), d.getDate(), 0, hmToMin(p.start)).getTime(); };
const dayStartMs = dk => keyToDate(dk).getTime();
const atMin = (dk, min) => { const d = keyToDate(dk); return new Date(d.getFullYear(), d.getMonth(), d.getDate(), 0, min).getTime(); };
const epId = (pid, dk) => `ep-${pid}-${dk}`;
B.epId = epId; B.startMs = startMs;
B.parseEpId = id => { const m = /^ep-(.+)-(\d{8})$/.exec(id || ''); return m ? { pid: m[1], dk: m[2] } : null; };
const isSlot = p => VP.FORMATS[p.format] && VP.FORMATS[p.format].slot;
B.genreOf = ch => ch.genre || (() => {
  const counts = {};
  for (const p of D().programs()) if (p.channelId === ch.id && isSlot(p)) counts[p.format] = (counts[p.format] || 0) + 1;
  return Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0] || 'telejornal';
})();

function epNumber(p, dk) {
  const s = p.createdAt ? new Date(p.createdAt) : new Date(2026, 8, 1);
  const d0 = new Date(s.getFullYear(), s.getMonth(), s.getDate());
  const days = Math.round((keyToDate(dk) - d0) / 864e5);
  if (days < 0) return 1;
  const total = days + 1, full = Math.floor(total / 7), extra = total % 7;
  let n = full * p.days.length;
  for (let i = 0; i < extra; i++) if (p.days.includes((d0.getDay() + i) % 7)) n++;
  return Math.max(1, n);
}

/* ---------- montagem de segmentos ---------- */
const S = (type, title, dur, extra) => Object.assign({ type, title, dur }, extra || {});
function distribute(segs, total) {
  const MIN = 45;
  const fixedSum = () => segs.filter(s => !s.flex).reduce((a, s) => a + s.dur, 0);
  let flex = segs.filter(s => s.flex), rest = total - fixedSum();
  while (rest < MIN * Math.max(1, flex.length)) {
    const opt = segs.findIndex(s => s.optional);
    if (opt >= 0) { segs.splice(opt, 1); rest = total - fixedSum(); continue; }
    if (flex.length > 1) { const f = flex.pop(); segs.splice(segs.indexOf(f), 1); continue; }
    break;
  }
  const W = flex.reduce((a, s) => a + s.flex, 0) || 1;
  let acc = 0;
  flex.forEach((s, i) => {
    s.dur = i === flex.length - 1 ? Math.max(10, rest - acc) : Math.max(MIN, Math.round(rest * s.flex / W));
    acc += s.dur;
  });
  for (const s of segs) { delete s.flex; delete s.optional; }
  let sum = segs.reduce((a, s) => a + s.dur, 0);
  if (sum !== total) { // normaliza para bater exatamente com a duração do programa
    const k = total / sum;
    for (const s of segs) s.dur = Math.max(3, Math.floor(s.dur * k));
    sum = segs.reduce((a, s) => a + s.dur, 0);
    const big = segs.reduce((a, s) => (s.dur > a.dur ? s : a), segs[0]);
    big.dur += total - sum;
  }
  let t = 0;
  for (const s of segs) { s.start = t; t += s.dur; }
  return segs;
}

function spotList(r, ch, len) { // comerciais e chamadas de um intervalo
  const mine = D().spotsOf(ch.id);
  const progs = D().programs().filter(p => p.channelId === ch.id && isSlot(p));
  const spots = [];
  let t = 0, guard = 0;
  while (t < len && guard++ < 400) {
    let sp;
    const x = r();
    if (mine.length && x < 0.45) {
      const p = pick(r, mine);
      sp = p.format === 'comercial'
        ? { kind: 'ad', brand: p.brand || p.name, line: p.line || '', color: p.color || '#20323a', ink: VP.u.inkFor(p.color || '#20323a'), shape: p.shape || 'box', dur: p.secs || 30, mine: 1 }
        : promoSpot(D().program(p.target) || progs[0], ch, p.secs || 20, 1);
    } else if (progs.length && x < 0.7) sp = promoSpot(pick(r, progs), ch, 20);
    else sp = Object.assign({ kind: 'ad', dur: 30 }, pick(r, ADS));
    if (!sp) sp = Object.assign({ kind: 'ad', dur: 30 }, pick(r, ADS));
    sp = Object.assign({}, sp, { dur: Math.min(sp.dur, len - t), at: t });
    spots.push(sp); t += sp.dur;
  }
  return spots;
}
function promoSpot(p, ch, dur, mine) {
  if (!p) return null;
  const nx = B.nextAiring(p);
  return { kind: 'promo', program: p.name, format: p.format, when: nx ? B.whenText(nx.ms) : '', color: ch.color, dur, mine: mine ? 1 : 0 };
}
function intervalo(r, ch, dur) { return S('intervalo', 'Intervalo comercial', dur, { spots: spotList(r, ch, dur) }); }

/* ---------- espelhos por formato ---------- */
function newsPool(r, p) {
  const want = [];
  const txt = `${p.topics || ''} ${p.instructions || ''}`;
  for (const [re, v] of TOPIC_WORDS) if (re.test(txt)) want.push(v);
  const pool = shuffle(r, NEWS);
  if (!want.length) return pool;
  return pool.filter(n => want.includes(n[1])).concat(pool.filter(n => !want.includes(n[1])));
}
function newsRundown(r, p, ch, total, dk) {
  const topics = newsPool(r, p);
  const blocks = total >= 2400 ? 3 : total >= 1200 ? 2 : 1;
  const segs = [S('vinheta', 'Abertura', 12), S('escalada', 'Escalada', 45, { heads: topics.slice(0, 3).map(x => x[0]) })];
  let ti = 0;
  for (let b = 0; b < blocks; b++) {
    const n = blocks === 1 ? clamp(Math.floor(total / 240), 1, 4) : 3;
    for (let i = 0; i < n; i++) {
      const [t, v] = topics[ti++ % topics.length];
      segs.push(S('materia', t, 0, { variant: v, reporter: pick(r, REPORTERS), flex: 1 + r() }));
    }
    if (b === 0 && r() < 0.75) segs.push(S('nota', pick(r, NOTES), 35, { optional: 1 }));
    if (b === 1 && total >= 1800) { const g = pick(r, GUESTS); segs.push(S('entrevista', 'Entrevista: ' + g, 0, { guest: g, flex: 1.7 })); }
    if (b === blocks - 1) segs.push(S('tempo', 'Previsão do tempo', 75, { optional: 1, cities: shuffle(r, CITIES).slice(0, 4).map(c => [c, 18 + Math.floor(r() * 16), pick(r, ['sol', 'nuvem', 'chuva', 'sol'])]) }));
    if (b < blocks - 1) segs.push(intervalo(r, ch, 120));
  }
  segs.push(S('encerramento', 'Encerramento', 30));
  const mats = segs.filter(s => s.type === 'materia');
  return { segs: distribute(segs, total), title: `Edição de ${fmtDay(dk)}`,
    summary: `Nesta edição: ${mats.slice(0, 2).map(m => m.title.toLowerCase()).join('; ')}${mats.length > 2 ? ' e mais' : ''}.` };
}

function makeMatch(r, A, Bt, live) {
  const ga = Math.floor(r() * 3.3), gb = Math.floor(r() * 2.8), ev = [];
  for (let i = 0; i < ga; i++) ev.push({ min: 3 + Math.floor(r() * 86), side: 0 });
  for (let i = 0; i < gb; i++) ev.push({ min: 3 + Math.floor(r() * 86), side: 1 });
  ev.sort((a, b) => a.min - b.min);
  return { a: A, b: Bt, ga, gb, ev, live: !!live };
}
function table(r, dk) {
  const round = 10 + (keyToDate(dk).getDate() % 9);
  return shuffle(r, TEAMS).map(t => ({ t, j: round, pts: Math.floor(round * (0.6 + r() * 1.6)), sg: Math.floor(r() * 21) - 8 }))
    .sort((a, b) => b.pts - a.pts || b.sg - a.sg);
}
function sportsRundown(r, p, ch, total, dk) {
  const teams = shuffle(r, TEAMS), matches = [];
  for (let i = 0; i + 1 < teams.length; i += 2) matches.push(makeMatch(r, teams[i], teams[i + 1]));
  const live = /ao vivo/i.test(p.name) || total >= 5400;
  const segs = [S('vinheta', 'Abertura', 10)];
  if (live) {
    const m = makeMatch(r, matches[0].a, matches[0].b, true);
    segs.push(S('destaques', 'Pré-jogo e escalações', 0, { matches: matches.slice(1), flex: 0.5 }));
    segs.push(S('jogo', `Primeiro tempo: ${m.a[1]} x ${m.b[1]}`, 0, { match: m, half: 0, flex: 2.2 }));
    segs.push(intervalo(r, ch, 180));
    segs.push(S('jogo', `Segundo tempo: ${m.a[1]} x ${m.b[1]}`, 0, { match: m, half: 1, flex: 2.2 }));
    segs.push(S('entrevista', 'Entrevistas na saída do campo', 0, { guest: `Técnico do ${m.a[0]}`, flex: 0.5 }));
  } else {
    segs.push(S('destaques', 'Gols da rodada', 0, { matches, flex: 1.4 }));
    segs.push(S('jogo', `Melhores momentos: ${matches[0].a[1]} x ${matches[0].b[1]}`, 0, { match: matches[0], half: -1, flex: 1.3 }));
    segs.push(S('analise', 'Análise tática', 0, { flex: 1 }));
    if (total >= 1500) segs.push(intervalo(r, ch, 120));
    segs.push(S('entrevista', 'Coletiva', 0, { guest: `Técnico do ${pick(r, teams)[0]}`, flex: 0.8, optional: 1 }));
  }
  segs.push(S('tabela', 'Classificação', 50, { table: table(r, dk), optional: 1 }));
  segs.push(S('encerramento', 'Encerramento', 20));
  return { segs: distribute(segs, total), title: live ? `Jogo: ${matches[0].a[0]} x ${matches[0].b[0]}` : `Edição de ${fmtDay(dk)}`,
    summary: live ? `${matches[0].a[0]} e ${matches[0].b[0]} lance a lance, com pré-jogo e entrevistas.`
      : `Gols da rodada, melhores momentos de ${matches[0].a[0]} x ${matches[0].b[0]} e a tabela atualizada.` };
}

function themeOf(p) {
  if (p.theme) return p.theme;
  const t = `${p.name} ${p.desc || ''}`;
  return /mar|oceano|rio|praia|água/i.test(t) ? 'ocean' : /cidade|metr|urban|ci[eê]ncia/i.test(t) ? 'city' : 'land';
}
function docRundown(r, p, ch, total, dk, n) {
  const theme = themeOf(p);
  const series = DOC_SERIES[p.id] || DOC_GENERIC[theme];
  const chapter = series[(n - 1) % series.length];
  const parts = DOC_PARTS[theme];
  const k = clamp(Math.round(total / 720), 2, 5);
  const segs = [S('vinheta', 'Abertura', 15, { theme })];
  for (let i = 0; i < k; i++) {
    segs.push(S('capitulo', `Parte ${i + 1}: ${parts[i % parts.length]}`, 0, { theme, idx: i, chapter, flex: 1 }));
    if (total >= 2400 && i === Math.floor(k / 2) - 1) segs.push(intervalo(r, ch, 90));
  }
  segs.push(S('creditos', 'Créditos', 30, { theme }));
  return { segs: distribute(segs, total), title: `Capítulo ${n}: ${chapter}`,
    summary: `${chapter}. Narração de ${ch.presenter || 'IA do canal'}, em ${k} partes.` };
}

function entRundown(r, p, ch, total, dk, n) {
  const pool = /cozinha|receita|chef/i.test(p.name) ? COZINHA : /quiz/i.test(p.name) ? QUIZ : shuffle(r, QUADROS);
  const k = clamp(Math.round(total / 600), 2, 5);
  const segs = [S('vinheta', 'Abertura', 12), S('quadro', `Abertura com ${ch.presenter || 'a apresentadora'}`, 40, { variant: 'plateia' })];
  for (let i = 0; i < k; i++) {
    const [t, v] = pool[i % pool.length];
    segs.push(S('quadro', t, 0, { variant: v, flex: 1 }));
    if (total >= 1800 && i % 2 === 1 && i < k - 1) segs.push(intervalo(r, ch, 120));
  }
  segs.push(S('encerramento', 'Final do programa', 30));
  const q = segs.filter(s => s.type === 'quadro').slice(1);
  return { segs: distribute(segs, total), title: /quiz/i.test(p.name) ? `Rodada ${n}` : `Programa de ${fmtDay(dk)}`,
    summary: `Hoje: ${q.map(x => x.title.toLowerCase()).join(', ')}.` };
}
const RUNDOWN = { telejornal: newsRundown, esportes: sportsRundown, documentario: docRundown, entretenimento: entRundown };
const PARTS = new Set(['materia', 'entrevista', 'capitulo', 'quadro', 'jogo', 'destaques', 'analise', 'tabela', 'tempo', 'nota']);

/* ---------- episódios ---------- */
B.episode = (p, dk) => cached(`ep|${p.id}|${dk}|${p.v || 0}|${D().ver}`, () => {
  const ch = D().channel(p.channelId) || { id: p.channelId, name: 'Canal', color: '#4aa8ff', initials: 'VP' };
  const airStart = startMs(p, dk), n = epNumber(p, dk);
  const r = VP.u.rng(`${p.id}|${dk}|${p.v || 0}`);
  const built = (RUNDOWN[p.format] || newsRundown)(r, p, ch, p.dur * 60, dk, n);
  return {
    id: epId(p.id, dk), program: p, channel: ch, dk, n, airStart, airEnd: airStart + p.dur * 60000, genAt: airStart - LEAD,
    dur: p.dur * 60, segs: built.segs, title: built.title, summary: built.summary, parts: built.segs.filter(s => PARTS.has(s.type)),
  };
});
B.episodeById = id => { const x = B.parseEpId(id); if (!x) return null; const p = D().program(x.pid); return p && isSlot(p) ? B.episode(p, x.dk) : null; };
B.existsOn = (p, dk) => p.days.includes(weekdayOf(dk)) && !(p.createdAt && startMs(p, dk) < p.createdAt);

B.episodesBetween = (fromMs, toMs, filter) => {
  const out = [], days = [];
  const a = new Date(fromMs);
  for (let d = new Date(a.getFullYear(), a.getMonth(), a.getDate() - 1); d.getTime() <= toMs; d = addDays(d, 1)) days.push(dateKey(d));
  for (const p of D().programs()) {
    if (!isSlot(p) || (filter && !filter(p))) continue;
    for (const dk of days) {
      if (!B.existsOn(p, dk)) continue;
      const st = startMs(p, dk);
      if (st >= fromMs && st < toMs) out.push(B.episode(p, dk));
    }
  }
  return out.sort((x, y) => x.airStart - y.airStart);
};
B.programEpisodes = (p, back = 7, fwd = 2, now = Date.now()) => {
  const out = [];
  for (let i = -back; i <= fwd; i++) {
    const dk = dateKey(addDays(new Date(now), i));
    if (B.existsOn(p, dk)) out.push(B.episode(p, dk));
  }
  return out;
};
B.nextAiring = (p, ms = Date.now()) => {
  for (let i = 0; i < 9; i++) {
    const dk = dateKey(addDays(new Date(ms), i));
    if (!B.existsOn(p, dk)) continue;
    const st = startMs(p, dk);
    if (st > ms) return { dk, ms: st };
  }
  return null;
};
B.whenText = (ms, now = Date.now()) => {
  const d = new Date(ms);
  const h = d.getMinutes() ? `${d.getHours()}h${pad2(d.getMinutes())}` : `${d.getHours()}h`;
  return `${dayLabel(dateKey(d), now)}, ${h}`;
};

/* ---------- grade de 24 horas ---------- */
function repriseSource(ch, dk) {
  const progs = D().programs().filter(p => p.channelId === ch.id && isSlot(p));
  const out = [];
  if (D().isMine(ch.id)) { // só reprisa o que a IA realmente gerou
    for (const id of D().generatedIds()) {
      const x = B.parseEpId(id), p = x && D().program(x.pid);
      if (p && p.channelId === ch.id && x.dk < dk) out.push({ program: p, epId: id, dk: x.dk });
    }
    out.sort((a, b) => (a.dk < b.dk ? 1 : -1));
    return out.slice(0, 12);
  }
  for (let back = 1; back <= 2; back++) {
    for (const p of progs) {
      let found = 0;
      for (let i = 1; i <= 8; i++) {
        const k = dateKey(addDays(keyToDate(dk), -i));
        if (p.days.includes(weekdayOf(k)) && ++found === back) { out.push({ program: p, epId: epId(p.id, k), dk: k }); break; }
      }
    }
  }
  return out;
}
function mkSlot(kind, start, end, dk, extra) {
  return Object.assign({ kind, start, end, dk, startMs: atMin(dk, start), endMs: atMin(dk, end), id: `${kind}-${dk}-${start}` }, extra);
}
function fillGap(slots, ch, dk, a, b, reps) {
  let t = a;
  while (b - t > 0) {
    const gap = b - t;
    if (gap >= 20 && reps.length) {
      const rep = reps.shift(); reps.push(rep);
      const len = Math.min(rep.program.dur, gap);
      slots.push(mkSlot('reprise', t, t + len, dk, { program: rep.program, epId: rep.epId, title: rep.program.name }));
      t += len;
    } else if (gap >= 20) {
      const len = Math.min(60, gap);
      slots.push(mkSlot('vitrine', t, t + len, dk, { title: 'Vitrine do canal' }));
      t += len;
    } else {
      slots.push(mkSlot('intervalo', t, b, dk, { title: 'Intervalo e chamadas' }));
      t = b;
    }
  }
}
B.daySlots = (ch, dk) => cached(`slots|${ch.id}|${dk}|${D().ver}|${D().genVer}`, () => {
  const progs = D().programs().filter(p => p.channelId === ch.id && isSlot(p) && B.existsOn(p, dk));
  const items = progs.map(p => ({ s: hmToMin(p.start), e: Math.min(1440, hmToMin(p.start) + p.dur), p })).sort((x, y) => x.s - y.s);
  const reps = repriseSource(ch, dk), slots = [];
  let cur = 0;
  for (const it of items) {
    const s = Math.max(it.s, cur);
    if (s >= it.e) continue;
    if (s > cur) fillGap(slots, ch, dk, cur, s, reps);
    slots.push(mkSlot('programa', s, it.e, dk, { program: it.p, epId: epId(it.p.id, dk), title: it.p.name, cut: s - it.s }));
    cur = it.e;
  }
  if (cur < 1440) fillGap(slots, ch, dk, cur, 1440, reps);
  return slots;
});
B.slotAt = (ch, ms = Date.now()) => {
  const d = new Date(ms), min = d.getHours() * 60 + d.getMinutes() + d.getSeconds() / 60;
  return B.daySlots(ch, dateKey(d)).find(s => min >= s.start && min < s.end);
};
B.nextSlots = (ch, ms = Date.now(), n = 3) => {
  const today = dateKey(new Date(ms)), tomorrow = dateKey(addDays(new Date(ms), 1));
  return B.daySlots(ch, today).concat(B.daySlots(ch, tomorrow)).filter(s => s.startMs > ms).slice(0, n);
};

/* ---------- linha do tempo que o player toca ---------- */
function loopTL(kind, ch, len, slot, segs, note) {
  let t = 0;
  for (const s of segs) { s.start = t; t += s.dur; }
  return { kind, ch, len, slot, segs, loop: t, offset: 0, note: note || '', title: kind === 'intervalo' ? 'Intervalo comercial' : 'Vitrine do canal' };
}
function vitrineTL(ch, len, slot, note) {
  const r = VP.u.rng(`vit|${ch.id}|${slot ? slot.id : ''}`);
  const progs = D().programs().filter(p => p.channelId === ch.id && isSlot(p)).slice(0, 4);
  const segs = [S('vinheta', ch.name, 12)];
  for (const p of progs) { const sp = promoSpot(p, ch, 20); if (sp) segs.push(S('intervalo', 'Chamada: ' + p.name, 20, { spots: [Object.assign(sp, { at: 0 })] })); }
  segs.push(S('intervalo', 'Comerciais', 60, { spots: spotList(r, ch, 60) }));
  segs.push(S('sinal', progs.length ? 'Vitrine do canal' : 'Programação em montagem', 45));
  return loopTL('vitrine', ch, len, slot, segs, note);
}
B.timeline = (slot, ch) => {
  const len = (slot.end - slot.start) * 60;
  if (slot.kind === 'programa' || slot.kind === 'reprise') {
    let id = slot.epId, reprise = slot.kind === 'reprise', note = '';
    if (slot.kind === 'programa' && D().isMine(ch.id) && !D().genOk(id)) {
      const alt = repriseSource(ch, slot.dk)[0];
      if (!alt) return vitrineTL(ch, len, slot, 'Sem créditos para o episódio: vitrine no ar');
      id = alt.epId; reprise = true; note = 'Sem créditos para o episódio: reprise no ar';
    }
    const ep = B.episodeById(id);
    if (!ep) return vitrineTL(ch, len, slot);
    return { kind: reprise ? 'reprise' : 'programa', ch, len, slot, ep, segs: ep.segs, offset: slot.kind === 'programa' ? (slot.cut || 0) * 60 : 0,
      reprise, note, title: ep.program.name, loop: 0 };
  }
  if (slot.kind === 'intervalo') {
    const r = VP.u.rng(`int|${ch.id}|${slot.id}`);
    return loopTL('intervalo', ch, len, slot, [intervalo(r, ch, Math.min(len, 180))]);
  }
  return vitrineTL(ch, len, slot);
};
B.episodeTimeline = ep => ({ kind: 'vod', ch: ep.channel, len: ep.dur, ep, segs: ep.segs, offset: 0, reprise: false, note: '', title: ep.program.name, loop: 0 });
B.segAt = (tl, t) => {
  const tt = tl.loop ? ((t % tl.loop) + tl.loop) % tl.loop : t;
  let seg = tl.segs[0];
  for (const s of tl.segs) { if (s.start <= tt) seg = s; else break; }
  return { seg, segT: tt - seg.start };
};

/* ---------- audiência e chat ---------- */
B.viewers = (ch, now = Date.now()) => {
  const d = new Date(now), h = d.getHours() + d.getMinutes() / 60;
  const curve = 0.3 + 0.7 * Math.exp(-(((h - 20.5) / 3.5) ** 2)) + 0.3 * Math.exp(-(((h - 12.5) / 2) ** 2));
  const wob = 1 + 0.06 * Math.sin(now / 47000 + (VP.u.hashStr(ch.id) % 100));
  return Math.max(1, Math.round((ch.followers || 20) * 0.04 * curve * wob));
};
B.botLine = (ch, r) => ({ nick: pick(r, NICKS), text: pick(r, CHAT[B.genreOf(ch)] || CHAT.telejornal), color: pick(r, NICK_COLORS) });

/* ---------- busca ---------- */
const norm = s => String(s || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
B.search = (q, now = Date.now()) => {
  const n = norm(q).trim();
  if (n.length < 2) return { channels: [], programs: [], episodes: [] };
  const hit = s => norm(s).includes(n);
  const channels = D().channels().filter(c => hit(c.name) || hit(c.handle) || hit(c.desc));
  const programs = D().programs().filter(p => isSlot(p) && (hit(p.name) || hit(p.desc) || hit(VP.FORMATS[p.format].label)));
  const episodes = B.episodesBetween(now - 2 * 864e5, now + LEAD, p => true)
    .filter(e => hit(e.title) || hit(e.program.name) || e.parts.some(s => hit(s.title))).slice(-30).reverse();
  return { channels, programs, episodes };
};
})();
