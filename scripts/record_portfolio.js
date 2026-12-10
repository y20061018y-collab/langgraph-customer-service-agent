// Plain browser recording. --with-ai includes real local-Qwen chat and ticket creation.
// No mocked routes. Default mode records only the manual ticket workflow.
// Set PORTFOLIO_TICKET_ID to a disposable pending ticket in the local demo DB.
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const crypto = require('node:crypto');
const { execFileSync } = require('node:child_process');
const arg = (name, fallback) => { const i = process.argv.indexOf(name); return i < 0 ? fallback : process.argv[i + 1]; };
const { chromium } = require(arg('--playwright-module', 'playwright'));
const base = arg('--base-url', 'http://127.0.0.1:18000');
const withAi = process.argv.includes('--with-ai');
const chatModel = process.env.PORTFOLIO_CHAT_MODEL || 'qwen3:8b';
let ticketId = Number(process.env.PORTFOLIO_TICKET_ID);
if (!withAi && (!Number.isSafeInteger(ticketId) || ticketId < 1)) throw new Error('Set PORTFOLIO_TICKET_ID to a disposable pending demo ticket');
const ffmpeg = process.env.FFMPEG_PATH;
if (!ffmpeg) throw new Error('Set FFMPEG_PATH to an existing full FFmpeg executable');
const root = path.resolve(__dirname, '../docs/portfolio');
const assets = path.join(root, 'assets');
const raw = path.join(os.tmpdir(), 'customer-service-portfolio-recordings');

(async () => {
  fs.mkdirSync(raw, { recursive: true }); fs.mkdirSync(assets, { recursive: true });
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined });
  const evidence = { recorded_at: new Date().toISOString(), mode: 'real-browser-real-api-real-postgresql', business_data: 'simulated', llm_calls: withAi ? 'real model; internal call count not instrumented' : 0, chat_model: withAi ? chatModel : null, audio: 'silent-browser-recording', ticket_id: withAi ? null : ticketId, steps: [], api_checks: [] };
  let context, video, source;
  const start = performance.now();
  try {
    context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, reducedMotion: 'reduce', recordVideo: { dir: raw, size: { width: 1920, height: 1080 } } });
    const page = await context.newPage(); video = page.video();
    if (!withAi) {
      const check = await page.request.get(base + '/api/tickets/' + ticketId);
      if (!check.ok() || (await check.json()).status !== '待处理') throw new Error('Recording ticket must be pending');
    }
    await page.addInitScript(({ withAi, chatModel }) => {
      document.addEventListener('DOMContentLoaded', () => {
        const box = document.createElement('div'); box.id = 'recording-caption';
        box.style.cssText = "position:fixed;top:10px;left:50%;transform:translateX(-50%);z-index:1000;padding:7px 22px;border:1px solid #eaecee;border-radius:12px;background:#fff;color:#18181b;text-align:center;pointer-events:none;font-family:Inter,'Noto Sans SC',sans-serif;box-shadow:0 1px 2px rgba(17,24,39,.06)";
        const heading = document.createElement('div'); heading.id = 'recording-heading'; heading.style.cssText = 'font-size:17px;font-weight:600';
        const label = document.createElement('div'); label.textContent = withAi ? `本地千问 ${chatModel} · 真实工具与数据库 · 模拟业务数据` : '真实工单操作 · 模拟订单与处理说明 · 本片未调用对话模型'; label.style.cssText = 'font-size:11px;color:#64676e;margin-top:3px';
        box.append(heading, label); document.body.append(box);
      });
    }, { withAi, chatModel });
    async function caption(text, holdMs = 4000) {
      await page.locator('#recording-heading').evaluate((e, text) => { e.textContent = text; }, text);
      evidence.steps.push({ seconds: Number(((performance.now() - start) / 1000).toFixed(2)), text });
      await page.waitForTimeout(holdMs);
    }
    await page.goto(base); await page.waitForLoadState('networkidle');
    await caption('有序客服：从售后咨询，到人工跟进', 5000);
    if (withAi) {
      async function chat(message) {
        const response = page.waitForResponse(r => r.url().endsWith('/chat') && r.request().method() === 'POST', { timeout: 120000 });
        await page.locator('#input').fill(message); await page.locator('#send').click();
        const res = await response; if (!res.ok()) throw new Error('Live model chat returned ' + res.status());
        const data = await res.json();
        await page.waitForFunction(() => !document.getElementById('send').disabled);
        evidence.api_checks.push({ action: 'real-model-chat', http_status: res.status(), tools: data.tool_calls.map(c => c.tool_name), reply: data.reply, retrieval_statuses: data.retrievals.map(r => r.status) });
        return data;
      }
      await caption('查询正常订单，查看真实物流信息', 2500);
      const queried = await chat('帮我查一下订单12345');
      if (!queried.tool_calls.some(c => c.tool_name === 'query_order') || queried.tool_calls.some(c => c.tool_name === 'create_ticket')) throw new Error('No-ticket policy check failed during live recording');
      if (/已.{0,12}(?:创建|生成|建立).{0,8}工单|工单(?:号|编号).{0,6}[：:]|TICKET-|TK\d/.test(queried.reply)) throw new Error('Model reply claims an uncreated ticket');
      await caption('本轮查询未建单，展开查看执行记录', 2500);
      await page.locator('#log .trace summary').first().click();
      await page.waitForTimeout(3500);
      await page.locator('#log .trace summary').first().click();
      await caption('用户明确要求后，再创建人工工单', 2000);
      const created = await chat('另外，请为订单9527创建工单，人工核实物流异常。回复仅包含工具返回的工单号和状态。');
      const calls = created.tool_calls.filter(c => c.tool_name === 'create_ticket');
      if (calls.length !== 1) throw new Error('Expected exactly one real create_ticket call');
      const value = JSON.parse(calls[0].tool_output);
      if (!value.ticket_id || value.order_id !== '9527') throw new Error('Invalid real ticket creation result');
      if (!new RegExp('(?<![A-Za-z0-9])#?' + value.ticket_id + '(?![A-Za-z0-9])').test(created.reply)) throw new Error('Model reply does not quote the real ticket ID');
      if (/\d+\s*小时/.test(created.reply)) throw new Error('Model added an unsupported processing deadline');
      ticketId = value.ticket_id; evidence.ticket_id = ticketId;
      await caption('工单已写入数据库，进入详情继续处理', 4000);
      await page.locator('#log .ticket-link').last().click(); await page.waitForSelector('#note');
    } else {
      await page.getByRole('link', { name: '工单中心', exact: true }).click(); await page.waitForSelector('.ticket-item');
      await caption('按状态与订单号，找到待跟进的问题', 5000);
      await page.locator('.ticket-item[data-ticket="' + ticketId + '"]').click(); await page.waitForSelector('#note');
    }
    await caption('查看客户反馈、物流状态与已有记录', 5500);
    await page.locator('#note').scrollIntoViewIfNeeded();
    await caption('填写处理说明，再开始人工跟进', 2000);
    await page.locator('#note').pressSequentially('【模拟处理】已联系承运方核实，开始跟进物流异常。', { delay: 90 });
    await page.waitForTimeout(2200);
    const first = page.waitForResponse(r => r.url().endsWith('/api/tickets/' + ticketId) && r.request().method() === 'PATCH');
    await page.getByRole('button', { name: '开始处理', exact: true }).click();
    const firstResponse = await first;
    if (!firstResponse.ok()) throw new Error('Start-processing update failed');
    evidence.api_checks.push({ action: 'start-processing', http_status: firstResponse.status(), status: (await firstResponse.json()).status });
    await page.waitForFunction(() => document.querySelector('.detail-title .status').textContent === '处理中');
    await page.locator('.detail-title').scrollIntoViewIfNeeded(); await caption('状态已更新，处理说明同步写入数据库', 5500);
    await page.locator('#note').scrollIntoViewIfNeeded(); await caption('记录处理结论，将工单标记为完成', 2000);
    await page.locator('#note').pressSequentially('【模拟处理】按演示场景确认签收，记录处理结论。', { delay: 90 });
    await page.waitForTimeout(2200);
    const second = page.waitForResponse(r => r.url().endsWith('/api/tickets/' + ticketId) && r.request().method() === 'PATCH');
    await page.getByRole('button', { name: '完成工单', exact: true }).click();
    const secondResponse = await second;
    if (!secondResponse.ok()) throw new Error('Completion update failed');
    evidence.api_checks.push({ action: 'complete', http_status: secondResponse.status(), status: (await secondResponse.json()).status });
    await page.waitForFunction(() => document.querySelector('.detail-title .status').textContent === '已完成');
    await caption('创建、跟进、完成：处理过程可以回看', 5500);
    await page.reload(); await page.waitForSelector('.detail-title');
    if (await page.locator('.timeline li').count() !== 3) throw new Error('Persisted event count must be 3');
    if (!(await page.locator('.detail-title .status').innerText()).includes('已完成')) throw new Error('Completed status did not persist');
    await page.locator('.detail-title').scrollIntoViewIfNeeded(); await caption('刷新后，状态与三条处理记录仍然保留', 6000);
    await page.screenshot({ path: path.join(assets, withAi ? 'ai-video-final-frame.png' : 'video-final-frame.png'), fullPage: false, animations: 'disabled' });
    evidence.persistence_verified = true;
    source = await video.path(); await context.close(); context = null;
  } finally { if (context) await context.close(); await browser.close(); }
  const filename = withAi ? 'ai-ticket-workflow.mp4' : 'ticket-workflow.mp4';
  const output = path.join(assets, filename);
  execFileSync(ffmpeg, ['-hide_banner', '-loglevel', 'error', '-i', source, '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p', '-r', '30', '-an', '-movflags', '+faststart', '-y', output]);
  evidence.output = 'assets/' + filename;
  evidence.sha256 = crypto.createHash('sha256').update(fs.readFileSync(output)).digest('hex');
  fs.writeFileSync(path.join(root, withAi ? 'ai-recording-evidence.json' : 'recording-evidence.json'), JSON.stringify(evidence, null, 2) + '\n');
  console.log('Saved ' + filename + '. Persisted lifecycle verified; real model=' + withAi);
})().catch(e => { console.error(e); process.exitCode = 1; });
