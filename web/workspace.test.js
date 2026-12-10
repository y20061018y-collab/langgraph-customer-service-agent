// Browser checks with isolated fixture responses; never calls a live model or database.
// node web/workspace.test.js [--playwright-module <installed playwright module>]
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const http = require('node:http');
const assert = require('node:assert/strict');
const moduleFlag = process.argv.indexOf('--playwright-module');
const { chromium } = require(moduleFlag === -1 ? 'playwright' : process.argv[moduleFlag + 1]);
const html = fs.readFileSync(path.join(__dirname, 'index.html'));
const screenshots = path.join(os.tmpdir(), 'customer-service-workspace-qa');
const order = { order_id: '9527', status: '已发货', logistics_status: '异常', logistics_detail: '广州转运中心滞留超过 48 小时' };
const orderCall = { tool_name: 'query_order', tool_input: { order_id: '9527' }, tool_output: JSON.stringify(order) };
const retrieval = { query: '物流异常', status: 'hit', degraded: false, hits: [{ source: '07-物流异常处理.md', similarity: 0.68, snippet: '超过 48 小时未更新，视为物流异常。<img src=x onerror=alert(1)>' }] };
const result = { session_id: 'fixture-session-a', reply: '订单 **9527** 物流异常，可申请人工跟进。', tool_calls: [orderCall], retrievals: [] };

(async () => {
  fs.mkdirSync(screenshots, { recursive: true });
  const server = http.createServer((req, res) => {
    if (req.url === '/' || req.url === '/index.html') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(html); }
    else { res.writeHead(503); res.end('Isolated UI check: backend disabled'); }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  let browser;
  let passed = 0;
  async function test(name, fn) { await fn(); passed++; console.log('PASS ' + name); }
  try {
    browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined });
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const base = 'http://127.0.0.1:' + server.address().port;
    await page.goto(base);
    await test('desktop welcome and three scenarios', async () => {
      assert.equal(await page.locator('.scenario').count(), 3);
      assert.equal(await page.locator('.session-item').count(), 1);
      assert.equal(await page.locator('select').count(), 0);
      await page.screenshot({ path: path.join(screenshots, 'desktop-welcome.png'), fullPage: true, animations: 'disabled' });
    });
    let requests = [];
    let response = result;
    let release;
    let hold = false;
    let status = 200;
    await page.route('**/chat', async route => {
      requests.push(route.request().postDataJSON());
      if (hold) await new Promise(resolve => { release = resolve; });
      await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(response) });
    });
    await test('scenario only fills input, without sending', async () => {
      for (const name of ['order', 'policy', 'exception']) {
        await page.locator('[data-scenario="' + name + '"]').click();
        assert.ok((await page.locator('#input').inputValue()).length > 5);
      }
      assert.equal(requests.length, 0);
    });
    await test('pending state blocks duplicate submits and session changes', async () => {
      hold = true;
      await page.locator('#input').press('Enter');
      await page.waitForFunction(() => document.getElementById('send').disabled);
      await page.waitForFunction(() => document.querySelector('.pending'));
      assert.equal(await page.locator('#reset').isDisabled(), true);
      assert.equal(await page.locator('.session-item').isDisabled(), true);
      await page.locator('#form').evaluate(form => form.dispatchEvent(new Event('submit', { cancelable: true })));
      await page.waitForFunction(() => document.querySelector('#flow-context').textContent.includes('正在处理咨询'));
      assert.equal(requests.length, 1);
      hold = false; release();
      await page.waitForFunction(() => !document.getElementById('send').disabled);
    });
    await test('order result and follow-up use returned data', async () => {
      assert.match(await page.locator('#order-context').innerText(), /9527/);
      assert.match(await page.locator('#order-context').innerText(), /48 小时/);
      assert.equal(await page.locator('#log .result-card').count(), 1);
      await page.locator('.followup').click();
      assert.match(await page.locator('#input').inputValue(), /订单9527建个工单/);
      assert.equal(requests.length, 1);
    });
    await test('ticket result preserves session and renders actual ticket number', async () => {
      response = { ...result, reply: '已创建工单 **701**。', tool_calls: [{ tool_name: 'create_ticket', tool_input: { order_id: '9527' }, tool_output: JSON.stringify({ ticket_id: 701, order_id: '9527', status: '待处理', reason: '物流异常' }) }] };
      await page.locator('#input').press('Enter');
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.equal(requests[1].session_id, 'fixture-session-a');
      assert.match(await page.locator('#order-context').innerText(), /工单 #701/);
      assert.equal(await page.locator('#order-context .ticket-link').getAttribute('href'), '/tickets.html?ticket=701');
      assert.equal(await page.locator('.followup').count(), 0);
    });
    await test('new session isolates messages, draft, order, and ticket', async () => {
      await page.locator('#reset').click();
      assert.equal(await page.locator('#log .msg').count(), 0);
      assert.equal(await page.locator('#log .scenario').count(), 3);
      assert.doesNotMatch(await page.locator('#order-context').innerText(), /9527|701/);
      await page.locator('#input').fill('尚未发送的退货咨询');
      await page.locator('.session-item').nth(1).click();
      assert.equal(await page.locator('#log .msg').count(), 4);
      assert.match(await page.locator('#order-context').innerText(), /701/);
      await page.locator('.session-item').nth(0).click();
      assert.equal(await page.locator('#input').inputValue(), '尚未发送的退货咨询');
    });
    await test('policy source, similarity, trace, and escaped content', async () => {
      response = { session_id: 'fixture-session-b', reply: '**政策依据**\n- 请核实 <script>alert(1)</script>', tool_calls: [{ tool_name: 'search_knowledge', tool_input: { query: '物流异常' }, tool_output: '检索结果' }], retrievals: [retrieval] };
      await page.locator('#input').press('Enter');
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.equal(requests[2].session_id, null);
      await page.locator('#source-context summary').click();
      assert.match(await page.locator('#source-context').innerText(), /0.68/);
      assert.match(await page.locator('#source-context').innerText(), /48 小时/);
      assert.equal(await page.locator('#source-context img, #log script').count(), 0);
      await page.locator('#log .trace summary').click();
      assert.match(await page.locator('#log .trace').innerText(), /search_knowledge/);
      await page.screenshot({ path: path.join(screenshots, 'desktop-policy.png'), fullPage: true, animations: 'disabled' });
    });
    await test('all retrieval fallback states retain their meaning', async () => {
      for (const state of ['not_found', 'kb_not_built', 'error', 'unknown']) {
        response = { ...response, retrievals: [{ ...retrieval, status: state, degraded: state === 'unknown' ? null : true, hits: [] }] };
        await page.locator('#input').fill('政策状态检查 ' + state);
        await page.locator('#input').press('Enter');
        await page.waitForFunction(() => !document.getElementById('send').disabled);
        assert.equal(await page.locator('#source-context .degraded').count(), 1);
        assert.equal(await page.locator('#source-context .source-item').count(), 0);
      }
    });
    await test('tool error never produces a successful business card', async () => {
      await page.locator('#reset').click();
      response = { ...result, tool_calls: [{ ...orderCall, tool_output: JSON.stringify({ error: '订单不存在' }) }] };
      await page.locator('#input').fill('查询不存在的订单'); await page.locator('#input').press('Enter');
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.equal(await page.locator('#log .result-card').count(), 0);
      assert.match(await page.locator('#flow-context').innerText(), /工具返回错误/);
    });
    await test('HTTP failure recovers controls and persists failure on session switch', async () => {
      status = 503;
      await page.locator('#input').fill('查询订单'); await page.locator('#input').press('Enter');
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.match(await page.locator('#log .error').innerText(), /503/);
      assert.match(await page.locator('#flow-context').innerText(), /未完成/);
      await page.locator('#reset').click(); await page.locator('.session-item').nth(1).click();
      assert.match(await page.locator('#flow-context').innerText(), /未完成/);
      status = 200;
    });
    await test('network failure and request timeout recover without automatic retries', async () => {
      await page.unroute('**/chat');
      await page.route('**/chat', route => route.abort('failed'));
      await page.locator('#input').fill('网络失败'); await page.locator('#input').press('Enter');
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.match(await page.locator('#log .error').last().innerText(), /请求失败/);
      await page.unroute('**/chat');
      await page.evaluate(() => {
        window.fetch = (_url, options) => new Promise((_resolve, reject) => options.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError'))));
        const original = window.setTimeout;
        window.setTimeout = (fn, ms, ...args) => original(fn, ms === 120000 ? 1 : ms, ...args);
      });
      await page.locator('#input').fill('超时检查'); await page.locator('#input').press('Enter');
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.match(await page.locator('#log .error').last().innerText(), /超时.*避免重复建单/);
    });
    await test('responsive widths have no horizontal overflow', async () => {
      await page.goto(base);
      for (const width of [1920, 1440, 1024, 768, 390, 320]) {
        await page.setViewportSize({ width, height: 900 });
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true, 'overflow at ' + width);
        const box = await page.locator('#send').boundingBox();
        assert.ok(box.width >= 30 && box.x >= 0 && box.x + box.width <= width);
      }
    });
    await test('mobile drawer supports keyboard, Escape, and outside close', async () => {
      await page.setViewportSize({ width: 390, height: 844 });
      assert.equal(await page.locator('#sidebar').evaluate(e => e.inert), true);
      assert.equal(await page.locator('#log').evaluate(e => e.scrollHeight <= e.clientHeight + 1), true, 'welcome cards should scroll with the page on mobile');
      await page.locator('#menu').click();
      assert.equal(await page.locator('#menu').getAttribute('aria-expanded'), 'true');
      await page.keyboard.press('Shift+Tab');
      assert.equal(await page.evaluate(() => document.activeElement.classList.contains('session-item')), true);
      await page.keyboard.press('Escape');
      assert.equal(await page.locator('#menu').getAttribute('aria-expanded'), 'false');
      assert.equal(await page.evaluate(() => document.activeElement.id), 'menu');
      await page.locator('#menu').click();
      await page.locator('#drawer-shade').click({ position: { x: 350, y: 200 } });
      assert.equal(await page.locator('#menu').getAttribute('aria-expanded'), 'false');
      await page.screenshot({ path: path.join(screenshots, 'mobile-welcome.png'), fullPage: true, animations: 'disabled' });
    });
    await test('mobile conversation renders results and keeps composer usable', async () => {
      await page.route('**/chat', route => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...result, retrievals: [retrieval] }) }));
      await page.locator('[data-scenario="exception"]').click();
      await page.locator('#send').click();
      await page.waitForFunction(() => !document.getElementById('send').disabled);
      assert.equal(await page.locator('#log .result-card').count(), 1);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
      await page.locator('#input').fill('继续跟进');
      assert.equal(await page.locator('#input').inputValue(), '继续跟进');
      await page.screenshot({ path: path.join(screenshots, 'mobile-conversation.png'), fullPage: true, animations: 'disabled' });
    });
    await test('browser reports no uncaught JavaScript errors', async () => assert.deepEqual(errors, []));
    console.log('\n' + passed + ' browser checks passed. Fixtures only; no live LLM or DB calls.');
    console.log('Screenshots: ' + screenshots);
  } finally {
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
