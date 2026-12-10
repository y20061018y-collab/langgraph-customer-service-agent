// Isolated browser fixtures, plus optional real-service E2E on a dedicated demo ticket.
// node web/tickets.test.js [--playwright-module <module>]
// TICKET_BROWSER_BASE_URL and TICKET_BROWSER_ID enable the real-service lifecycle check.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const assert = require('node:assert/strict');
const flag = process.argv.indexOf('--playwright-module');
const { chromium } = require(flag < 0 ? 'playwright' : process.argv[flag + 1]);
const html = fs.readFileSync(path.join(__dirname, 'tickets.html'));
const screenshotDir = path.join(os.tmpdir(), 'customer-service-ticket-qa');
const created = '2026-10-31T08:00:00Z';
const fixture = { ticket_id: 701, order_id: '9527', reason: '物流超过 48 小时未更新，请人工跟进。', status: '待处理', created_at: created, order: { order_id: '9527', status: '已发货', logistics_status: '异常', logistics_detail: '广州转运中心滞留' }, events: [{ event_id: 1, from_status: null, to_status: '待处理', note: '客服助手创建工单', created_at: created }] };

(async () => {
  const server = http.createServer((req, res) => { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html); });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  fs.mkdirSync(screenshotDir, { recursive: true });
  let browser, passed = 0;
  async function test(name, fn) { await fn(); passed++; console.log('PASS ' + name); }
  try {
    browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined });
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = []; page.on('pageerror', e => errors.push(e.message));
    const base = 'http://127.0.0.1:' + server.address().port;
    let ticket = structuredClone(fixture), patches = [], queries = [], failPatch = false, failList = false, missing = false, hold = false, release;
    let rows = Array.from({ length: 23 }, (_, i) => ({ ...fixture, ticket_id: 701 + i, order_id: i < 2 ? '9527' : '12345', reason: '演示反馈 ' + i }));
    await page.route('**/api/tickets**', async route => {
      const req = route.request(), url = new URL(req.url());
      if (req.method() === 'PATCH') {
        patches.push(req.postDataJSON());
        if (hold) await new Promise(resolve => { release = resolve; });
        if (failPatch) return route.fulfill({ status: 409, json: { detail: '工单状态已变化，请刷新后核实，勿重复提交' } });
        const body = req.postDataJSON();
        ticket = { ...ticket, status: body.status, events: [...ticket.events, { event_id: ticket.events.length + 1, from_status: ticket.status, to_status: body.status, note: body.note, created_at: created }] };
        return route.fulfill({ status: 200, json: ticket });
      }
      if (/\/api\/tickets\/\d+$/.test(url.pathname)) return route.fulfill({ status: missing ? 404 : 200, json: missing ? { detail: '工单不存在' } : ticket });
      queries.push(url.searchParams);
      if (failList) return route.fulfill({ status: 503, json: { detail: '工单服务暂时不可用' } });
      let filtered = rows.filter(r => (!url.searchParams.get('status') || r.status === url.searchParams.get('status')) && (!url.searchParams.get('order_id') || r.order_id === url.searchParams.get('order_id')));
      const offset = Number(url.searchParams.get('offset') || 0), limit = Number(url.searchParams.get('limit') || 20);
      return route.fulfill({ status: 200, json: { total: filtered.length, items: filtered.slice(offset, offset + limit), offset, limit } });
    });
    await page.goto(base + '/tickets.html');
    await test('list loads actual response count and paginates', async () => {
      await page.waitForFunction(() => document.querySelectorAll('.ticket-item').length === 20);
      assert.match(await page.locator('#count').innerText(), /23/);
      await page.locator('#next').click();
      await page.waitForFunction(() => document.querySelectorAll('.ticket-item').length === 3);
      assert.match(await page.locator('#page-label').innerText(), /21–23/);
      await page.locator('#previous').click();
      await page.waitForFunction(() => document.querySelectorAll('.ticket-item').length === 20);
    });
    await test('status buttons and order search call filtered API without native selects', async () => {
      await page.locator('[data-status="已完成"]').click();
      await page.waitForFunction(() => document.querySelector('#ticket-list').textContent.includes('没有符合'));
      assert.equal(queries.at(-1).get('status'), '已完成');
      await page.locator('[data-status=""]').click();
      await page.locator('#order-search').fill('9527'); await page.locator('#search button').click();
      await page.waitForFunction(() => document.querySelectorAll('.ticket-item').length === 2);
      assert.equal(queries.at(-1).get('order_id'), '9527');
      assert.equal(await page.locator('select').count(), 0);
    });
    await test('selection renders order and history and updates deep link', async () => {
      await page.locator('.ticket-item').first().click();
      await page.waitForSelector('#update-form');
      assert.match(page.url(), /ticket=701/);
      assert.match(await page.locator('#detail').innerText(), /广州转运中心/);
      assert.equal(await page.locator('.timeline li').count(), 1);
      await page.screenshot({ path: path.join(screenshotDir, 'desktop-pending.png'), fullPage: true, animations: 'disabled' });
    });
    await test('whitespace note is rejected without PATCH', async () => {
      await page.locator('#note').fill('   '); await page.locator('#update-form button[type=submit]').click();
      assert.equal(patches.length, 0);
      assert.match(await page.locator('.feedback').innerText(), /请填写/);
    });
    await test('pending save locks controls and prevents duplicate updates', async () => {
      hold = true;
      await page.locator('#note').fill('已联系承运方，开始跟进。'); await page.locator('#update-form button[type=submit]').click();
      await page.waitForFunction(() => document.querySelector('#note').disabled);
      assert.equal(await page.locator('#refresh').isDisabled(), true);
      assert.equal(await page.locator('.ticket-item').first().isDisabled(), true);
      await page.locator('#update-form').evaluate(f => f.dispatchEvent(new Event('submit', { cancelable: true })));
      await page.waitForFunction(() => document.querySelector('.feedback').textContent.includes('正在保存'));
      assert.equal(patches.length, 1);
      hold = false; release();
      await page.waitForFunction(() => document.querySelector('.detail-title .status').textContent === '处理中');
      assert.equal(patches[0].expected_status, '待处理');
      assert.equal(await page.locator('.timeline li').count(), 2);
    });
    await test('completion appends record and removes edit form', async () => {
      await page.locator('#note').fill('已核实签收，物流问题已解决。'); await page.locator('#update-form button[type=submit]').click();
      await page.waitForFunction(() => document.querySelector('.detail-title .status').textContent === '已完成');
      assert.equal(await page.locator('#update-form').count(), 0);
      assert.equal(await page.locator('.timeline li').count(), 3);
      assert.match(await page.locator('.timeline').innerText(), /已核实签收/);
      await page.reload(); await page.waitForSelector('.detail-title');
      assert.match(await page.locator('.detail-title').innerText(), /已完成/);
      await page.screenshot({ path: path.join(screenshotDir, 'desktop-completed.png'), fullPage: true, animations: 'disabled' });
    });
    await test('conflict preserves draft and requires requery before another save', async () => {
      ticket = structuredClone(fixture); failPatch = true;
      await page.reload(); await page.waitForSelector('#note');
      await page.locator('#note').fill('不要丢失这条说明'); await page.locator('#update-form button[type=submit]').click();
      await page.waitForFunction(() => document.querySelector('.feedback').textContent.includes('状态已变化'));
      assert.equal(await page.locator('#note').inputValue(), '不要丢失这条说明');
      assert.equal(await page.locator('#update-form button[type=submit]').isDisabled(), true);
      const count = patches.length;
      await page.locator('#update-form').evaluate(f => f.dispatchEvent(new Event('submit', { cancelable: true })));
      assert.equal(patches.length, count);
      failPatch = false; await page.getByRole('button', { name: '重新查询工单', exact: true }).click();
      await page.waitForFunction(() => !!document.querySelector('#note') && !document.querySelector('#update-form button[type=submit]').disabled);
    });
    await test('legacy history and untrusted feedback are rendered as text', async () => {
      ticket = { ...structuredClone(fixture), events: [], reason: '<img src=x onerror=alert(1)>' };
      await page.reload(); await page.waitForSelector('#note');
      assert.match(await page.locator('.timeline').innerText(), /历史工单/);
      assert.equal(await page.locator('#detail img').count(), 0);
      assert.match(await page.locator('.reason').innerText(), /<img/);
    });
    await test('missing ticket and unavailable list show recovery options', async () => {
      missing = true; failList = true;
      await page.reload(); await page.waitForFunction(() => document.querySelector('#detail').textContent.includes('工单不存在'));
      assert.match(await page.locator('#ticket-list').innerText(), /暂时不可用/);
      missing = false; failList = false;
      await page.getByRole('button', { name: '重新查询', exact: true }).click(); await page.waitForSelector('#note');
      await page.locator('#refresh').click(); await page.waitForSelector('.ticket-item');
    });
    await test('mobile layouts and primary controls fit 320 to 1920 pixels', async () => {
      for (const width of [1920, 1440, 1024, 768, 390, 320]) {
        await page.setViewportSize({ width, height: 900 });
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'overflow at ' + width);
      }
      await page.setViewportSize({ width: 390, height: 844 });
      await page.locator('.ticket-item').first().click(); await page.waitForSelector('#note');
      await page.screenshot({ path: path.join(screenshotDir, 'mobile-detail.png'), fullPage: true, animations: 'disabled' });
    });
    await test('no uncaught browser errors', async () => assert.deepEqual(errors, []));

    if (process.env.TICKET_BROWSER_BASE_URL && process.env.TICKET_BROWSER_ID) {
      await test('REAL API + PostgreSQL: process, complete, reload and verify persisted history', async () => {
        const live = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
        live.on('pageerror', e => { throw e; });
        const id = process.env.TICKET_BROWSER_ID;
        await live.goto(process.env.TICKET_BROWSER_BASE_URL + '/tickets.html?ticket=' + id);
        await live.waitForSelector('#note');
        await live.locator('#note').fill('浏览器验收：已联系承运方核实，开始跟进。');
        await live.getByRole('button', { name: '开始处理', exact: true }).click();
        await live.waitForFunction(() => document.querySelector('.detail-title .status').textContent === '处理中');
        await live.locator('#note').fill('浏览器验收：承运方确认已送达，客户已核实签收。');
        await live.getByRole('button', { name: '完成工单', exact: true }).click();
        await live.waitForFunction(() => document.querySelector('.detail-title .status').textContent === '已完成');
        await live.reload(); await live.waitForSelector('.detail-title');
        assert.equal(await live.locator('.timeline li').count(), 3);
        assert.match(await live.locator('.timeline').innerText(), /客户已核实签收/);
        assert.equal(await live.locator('#update-form').count(), 0);
        await live.screenshot({ path: path.join(screenshotDir, 'real-postgres-completed.png'), fullPage: true, animations: 'disabled' });
        await live.close();
      });
    }
    console.log('\n' + passed + ' ticket browser checks passed. Screenshots: ' + screenshotDir);
  } finally { if (browser) await browser.close(); await new Promise(resolve => server.close(resolve)); }
})().catch(e => { console.error(e); process.exitCode = 1; });
