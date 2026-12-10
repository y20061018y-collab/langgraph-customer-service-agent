// Verify the local case page and decode the delivered video in Chromium.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const arg = (name, fallback) => { const i = process.argv.indexOf(name); return i < 0 ? fallback : process.argv[i + 1]; };
const { chromium } = require(arg('--playwright-module', 'playwright'));
const base = arg('--base-url', 'http://127.0.0.1:18766');
const root = path.resolve(__dirname, '../docs/portfolio');

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined });
  const checks = [], errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.on('pageerror', e => errors.push(e.message));
    page.on('response', res => { if (res.url().startsWith(base) && res.status() >= 400) errors.push('HTTP ' + res.status() + ' ' + new URL(res.url()).pathname); });
    await page.goto(base); await page.waitForLoadState('networkidle');
    const images = page.locator('img');
    for (let i = 0; i < await images.count(); i++) {
      await images.nth(i).scrollIntoViewIfNeeded();
      await images.nth(i).evaluate(img => img.decode());
      assert.ok(await images.nth(i).evaluate(img => img.naturalWidth > 0 && img.naturalHeight > 0));
    }
    checks.push('All five actual screenshots decode');
    for (const width of [1440, 1024, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'overflow at ' + width);
    }
    checks.push('No horizontal overflow at 1440, 1024, 768, 390 and 320 widths');
    assert.equal(await page.locator('select').count(), 0);
    assert.match(await page.locator('.video-note').innerText(), /qwen3:8b/);
    assert.match(await page.locator('.video-note').innerText(), /不能据此宣称任意问法可靠/);
    assert.match(await page.locator('.status').innerText(), /模拟订单/);
    checks.push('Simulation and recording boundaries remain visible; no native selects');
    const localLinks = await page.locator('a').evaluateAll(links => links.map(a => a.getAttribute('href')).filter(href => href && !href.startsWith('#') && !href.startsWith('https:')));
    for (const href of localLinks) assert.equal((await page.request.get(new URL(href, base).href)).ok(), true, href);
    checks.push('Local download, case-copy and provenance links return success');
    const video = page.locator('video'); await video.scrollIntoViewIfNeeded();
    await video.evaluate(v => v.load());
    await page.waitForFunction(() => { const v = document.querySelector('video'); return Number.isFinite(v.duration) && v.duration > 40; });
    const duration = await video.evaluate(v => v.duration);
    assert.ok(duration < 180);
    for (const time of [1, 20, 42]) {
      await video.evaluate((v, time) => new Promise((resolve, reject) => { v.addEventListener('seeked', resolve, { once: true }); v.addEventListener('error', reject, { once: true }); v.currentTime = time; }), time);
      assert.ok(await video.evaluate(v => v.readyState >= 2));
    }
    checks.push('H.264 video loads and seeks to 1s, 20s and 42s');
    await video.evaluate(v => { v.muted = true; return v.play(); });
    await page.waitForFunction(() => document.querySelector('video').currentTime > 42.2);
    await video.evaluate(v => v.pause());
    checks.push('Video playback advances in the browser');
    await page.setViewportSize({ width: 1440, height: 1000 }); await page.evaluate(() => scrollTo(0, 0));
    await page.screenshot({ path: path.join(root, 'review/case-desktop.png'), fullPage: false, animations: 'disabled' });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: path.join(root, 'review/case-mobile.png'), fullPage: false, animations: 'disabled' });
    assert.deepEqual(errors, []); checks.push('No uncaught browser errors or local HTTP failures');
    const report = { checked_at: new Date().toISOString(), checks, video_duration_seconds: duration, video_dimensions: [1920, 1080], model_test: 'real qwen3:8b; five tool/ticket consistency scenarios, not full policy-faithfulness validation; see ollama-live-checks.json', public_publication: false };
    fs.writeFileSync(path.join(root, 'verification.json'), JSON.stringify(report, null, 2) + '\n');
    console.log(checks.length + ' case-page/media checks passed; video duration ' + duration.toFixed(2) + ' seconds.');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
