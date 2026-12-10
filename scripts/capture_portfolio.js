// Capture real local pages. Never supplies mock replies or intercepts /chat.
// node scripts/capture_portfolio.js --playwright-module <module> [--base-url <url>]
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const arg = (name, fallback) => { const i = process.argv.indexOf(name); return i < 0 ? fallback : process.argv[i + 1]; };
const { chromium } = require(arg('--playwright-module', 'playwright'));
const base = arg('--base-url', 'http://127.0.0.1:18000');
const root = path.resolve(__dirname, '../docs/portfolio');
const assets = path.join(root, 'assets');

(async () => {
  fs.mkdirSync(assets, { recursive: true });
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined });
  const manifest = { captured_at: new Date().toISOString(), mode: 'real-browser-real-postgresql', data: 'simulated-business-data', model_invocations: 0, assets: [] };
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
    const errors = []; page.on('pageerror', e => errors.push(e.message));
    async function capture(name, title, target, selector) {
      await page.goto(base + target); await page.waitForLoadState('networkidle');
      const file = path.join(assets, name);
      if (selector) await page.locator(selector).screenshot({ path: file, animations: 'disabled' });
      else await page.screenshot({ path: file, fullPage: true, animations: 'disabled' });
      manifest.assets.push({ file: 'assets/' + name, title, source_path: target, sha256: crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex') });
    }
    await capture('workspace-desktop.png', '桌面客服工作台与场景入口', '/');
    const list = await page.request.get(base + '/api/tickets');
    if (!list.ok()) throw new Error('Ticket API returned ' + list.status());
    const rows = (await list.json()).items;
    const pending = rows.find(t => t.status === '待处理');
    const complete = rows.find(t => t.status === '已完成');
    if (!pending || !complete) throw new Error('Need a pending and a completed demo ticket for capture');
    await capture('ticket-pending.png', '真实数据库中的待处理演示工单', '/tickets.html?ticket=' + pending.ticket_id);
    await capture('ticket-completed.png', '真实数据库中的已完成工单及处理记录', '/tickets.html?ticket=' + complete.ticket_id);
    await page.setViewportSize({ width: 390, height: 844 });
    await capture('workspace-mobile.png', '手机端客服工作台', '/', '.conversation');
    await capture('ticket-mobile.png', '手机端工单详情', '/tickets.html?ticket=' + complete.ticket_id, '#detail');
    if (errors.length) throw new Error('Browser errors during capture');
    fs.writeFileSync(path.join(root, 'screenshots.json'), JSON.stringify(manifest, null, 2) + '\n');
    console.log('Captured ' + manifest.assets.length + ' real screenshots; no model calls.');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
