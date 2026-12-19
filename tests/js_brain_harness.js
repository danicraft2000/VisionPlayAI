// Roda o "cérebro" do site (docs/js/brain.js) com um canal dado e imprime
// episódios e grades em JSON, para o teste comparar com o motor em Python.
// Uso: TZ=America/Sao_Paulo node tests/js_brain_harness.js entrada.json
'use strict';
const fs = require('fs');
const path = require('path');
const input = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
global.window = {};
const root = path.resolve(__dirname, '..');
require(path.join(root, 'docs/js/core.js'));
const VP = window.VP;
VP.data = { ver: 0, genVer: 0 }; // o brain.js lê VP.data só quando é chamado
require(path.join(root, 'docs/js/brain.js'));
const B = VP.brain;
Date.now = () => input.now;
const ch = input.channel;
const all = input.programs.concat(input.spots);
const isSlot = p => VP.FORMATS[p.format] && VP.FORMATS[p.format].slot;
Object.assign(VP.data, {
  channels: () => [ch], programs: () => all, channel: id => (id === ch.id ? ch : undefined),
  program: id => all.find(p => p.id === id), isMine: () => true,
  spotsOf: id => all.filter(p => p.channelId === id && !isSlot(p)),
  genOk: id => input.generated.includes(id), generatedIds: () => input.generated.slice(),
});
const out = { episodes: [], slots: {} };
for (const dk of input.dates) {
  for (const p of input.programs) {
    if (!B.existsOn(p, dk)) continue;
    const e = B.episode(p, dk);
    out.episodes.push({ id: e.id, n: e.n, air_start: e.airStart, gen_at: e.genAt, dur: e.dur, title: e.title, summary: e.summary, segs: e.segs });
  }
  out.slots[dk] = B.daySlots(ch, dk).map(s => ({ kind: s.kind, start: s.start, end: s.end, start_ms: s.startMs, id: s.id, title: s.title,
    ep_id: s.epId || null, cut: s.cut === undefined ? null : s.cut }));
}
process.stdout.write(JSON.stringify(out));
