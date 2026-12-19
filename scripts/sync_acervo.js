// Copia o acervo de pautas do site (docs/js/brain.js) para o motor
// (visionengine/channel/acervo.json), para os dois montarem os mesmos episódios.
// Uso: node scripts/sync_acervo.js            (grava o arquivo)
//      node scripts/sync_acervo.js --check    (só confere se está igual)
'use strict';
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const src = fs.readFileSync(path.join(root, 'docs/js/brain.js'), 'utf8');
const a = src.indexOf('/* ---------- acervo de pautas');
const b = src.indexOf('B.TEAMS = TEAMS;');
if (a < 0 || b < 0) throw new Error('não achei o acervo em brain.js');
const names = ['NEWS', 'NOTES', 'REPORTERS', 'GUESTS', 'CITIES', 'TOPIC_WORDS', 'TEAMS', 'DOC_SERIES', 'DOC_GENERIC',
  'DOC_PARTS', 'QUADROS', 'COZINHA', 'QUIZ', 'ADS', 'CHAT', 'NICKS', 'NICK_COLORS'];
const data = new Function(`${src.slice(a, b)}\nreturn { ${names.join(', ')} };`)();
data.TOPIC_WORDS = data.TOPIC_WORDS.map(([re, v]) => [re.source, v]);
const out = JSON.stringify(data, null, 1) + '\n';
const target = path.join(root, 'visionengine/channel/acervo.json');
if (process.argv.includes('--check')) {
  const cur = fs.existsSync(target) ? fs.readFileSync(target, 'utf8') : '';
  if (cur !== out) { console.error('acervo.json está diferente de brain.js: rode node scripts/sync_acervo.js'); process.exit(1); }
  console.log('acervo.json igual ao do site');
} else {
  fs.writeFileSync(target, out);
  console.log(`acervo.json gravado (${names.length} listas)`);
}
