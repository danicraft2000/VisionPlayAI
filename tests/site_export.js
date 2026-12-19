// Cria um canal no site (docs/), com programa, chamada e comercial, e baixa o pacote
// canal-<endereço>.json. Uso: node tests/site_export.js <pasta-docs> <pasta-de-saída>
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const [docs, outDir] = process.argv.slice(2);
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ acceptDownloads: true, timezoneId: 'America/Sao_Paulo' });
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  const go = async h => { await page.evaluate(x => { location.hash = x; }, h); await page.waitForTimeout(300); };
  await page.goto('file://' + path.resolve(docs, 'index.html') + '#studio-canal');
  await page.waitForSelector('#cf-name');
  await page.fill('#cf-name', 'TV Teste da Serra');
  await page.fill('#cf-handle', 'testeserra');
  await page.fill('#cf-desc', 'Notícias da serra e documentários de natureza.');
  await page.click('#view button[type="submit"]');
  await page.waitForTimeout(400);
  const add = async (fmt, name, fill) => {
    await go('#studio-programas');
    await page.check('#pf-f-' + fmt);
    await page.fill('#pf-name', name);
    if (fill) await fill();
    await page.click('#pf button[type="submit"]');
    await page.waitForTimeout(300);
    const err = await page.evaluate(() => (document.querySelector('#pf-err') || {}).textContent || '');
    if (err) throw new Error(`${fmt}: ${err}`);
  };
  await add('telejornal', 'Jornal Teste', async () => { await page.fill('#pf-start', '19:00'); });
  await add('chamada', 'Chamada do Jornal');
  await add('comercial', 'Café da Serra', async () => { await page.fill('#pf-brand', 'Café da Serra'); });
  await go('#studio-ia');
  const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 10000 }), page.click('[data-act="export"]')]);
  const out = path.join(outDir, dl.suggestedFilename());
  await dl.saveAs(out);
  await browser.close();
  console.log(JSON.stringify({ file: out, errors }));
})().catch(e => { console.error(e); process.exit(1); });
