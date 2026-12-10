// Capture portfolio showcase screenshots with presentation fixtures and real webfonts.
// node web/portfolio-shots.js [--playwright-module <module>] [--out <dir>]
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const flag = process.argv.indexOf('--playwright-module');
const { chromium } = require(flag < 0 ? 'playwright' : process.argv[flag + 1]);
const outFlag = process.argv.indexOf('--out');
const outDir = outFlag < 0 ? path.join(os.tmpdir(), 'customer-service-portfolio-shots') : process.argv[outFlag + 1];

const MIME = { '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.woff2': 'font/woff2', '.png': 'image/png' };
const created = '2026-10-31T11:59:03Z';
const order = { order_id: '9527', status: '已发货', logistics_status: '异常', logistics_detail: '快件在【广州转运中心】滞留超过 48 小时，物流轨迹未更新' };
const tickets = {
  pending: { ticket_id: 2, order_id: '9527', reason: '[演示] 物流轨迹未更新，等待人工联系承运方。', status: '待处理', created_at: created, order, events: [{ event_id: 1, from_status: null, to_status: '待处理', note: '客服对话创建工单', created_at: created }] },
  completed: { ticket_id: 1, order_id: '9527', reason: '[演示验收] 物流滞留超过48小时，请人工核实签收进展。', status: '已完成', created_at: created, order, events: [
    { event_id: 1, from_status: null, to_status: '待处理', note: '客服对话创建工单', created_at: created },
    { event_id: 2, from_status: '待处理', to_status: '处理中', note: '已联系承运方核实，开始跟进。', created_at: '2026-10-31T11:59:13Z' },
    { event_id: 3, from_status: '处理中', to_status: '已完成', note: '承运方确认已送达，客户已核实签收。', created_at: '2026-10-31T11:59:13Z' },
  ] },
};

(async () => {
  const webDir = __dirname;
  const server = http.createServer((req, res) => {
    const pathname = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = path.join(webDir, pathname === '/' ? 'index.html' : pathname);
    if (!file.startsWith(webDir) || !fs.existsSync(file) || !fs.statSync(file).isFile()) { res.writeHead(404); res.end('not found'); return; }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
    res.end(fs.readFileSync(file));
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const base = 'http://127.0.0.1:' + server.address().port;
  fs.mkdirSync(outDir, { recursive: true });
  let browser;
  try {
    browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined });
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.on('pageerror', e => console.error('PAGE ERROR', e.message));

    // Ticket center fixtures: a two-row list, detail switches between pending and completed.
    let detailTicket = tickets.pending;
    await page.route('**/api/tickets**', route => {
      const req = route.request(), url = new URL(req.url());
      if (/\/api\/tickets\/\d+$/.test(url.pathname)) return route.fulfill({ status: 200, json: detailTicket });
      const rows = [tickets.pending, tickets.completed];
      return route.fulfill({ status: 200, json: { total: rows.length, items: rows, offset: 0, limit: 20 } });
    });
    const fontsReady = () => page.evaluate(() => document.fonts.ready.then(() => undefined));

    // 1. workspace welcome, exact cover aspect 1440x1000
    await page.goto(base + '/index.html');
    await page.waitForSelector('.scenario-card, [class*=scenario]', { timeout: 5000 }).catch(() => {});
    await fontsReady();
    await page.screenshot({ path: path.join(outDir, 'cs-agent-workspace.png'), animations: 'disabled' });

    // 2. ticket pending: select first row, detail shows update form
    await page.goto(base + '/tickets.html');
    await page.waitForSelector('.ticket-item');
    await page.locator('.ticket-item').first().click();
    await page.waitForSelector('#update-form');
    await fontsReady();
    await page.screenshot({ path: path.join(outDir, 'cs-agent-ticket-pending.png'), fullPage: true, animations: 'disabled' });

    // 3. ticket completed: same list, detail switched to completed ticket with full timeline
    detailTicket = tickets.completed;
    await page.goto(base + '/tickets.html?ticket=1');
    await page.waitForSelector('.detail-title');
    await page.waitForFunction(() => document.querySelector('.detail-title').textContent.includes('已完成'));
    await fontsReady();
    await page.screenshot({ path: path.join(outDir, 'cs-agent-ticket-completed.png'), fullPage: true, animations: 'disabled' });

    // 4. mobile workspace welcome
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(base + '/index.html');
    await fontsReady();
    await page.screenshot({ path: path.join(outDir, 'cs-agent-mobile.png'), fullPage: true, animations: 'disabled' });

    // 5. mobile ticket detail (completed), element capture like the original
    await page.goto(base + '/tickets.html?ticket=1');
    await page.waitForSelector('.detail-title');
    await fontsReady();
    const detail = page.locator('#detail');
    await detail.screenshot({ path: path.join(outDir, 'cs-agent-ticket-mobile.png'), animations: 'disabled' });

    // Convert all PNGs to webp through the browser's canvas encoder.
    await page.goto('about:blank');
    for (const file of fs.readdirSync(outDir).filter(f => f.endsWith('.png'))) {
      const b64 = fs.readFileSync(path.join(outDir, file)).toString('base64');
      const webp = await page.evaluate(async data => {
        const img = new Image();
        img.src = 'data:image/png;base64,' + data;
        await img.decode();
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
        canvas.getContext('2d').drawImage(img, 0, 0);
        return canvas.toDataURL('image/webp', 0.86).split(',')[1];
      }, b64);
      fs.writeFileSync(path.join(outDir, file.replace(/\.png$/, '.webp')), Buffer.from(webp, 'base64'));
    }
    console.log('Portfolio shots written to ' + outDir);
    for (const f of fs.readdirSync(outDir)) console.log(' ', f, (fs.statSync(path.join(outDir, f)).size / 1024).toFixed(1) + 'KB');
  } finally { if (browser) await browser.close(); await new Promise(resolve => server.close(resolve)); }
})().catch(e => { console.error(e); process.exitCode = 1; });
