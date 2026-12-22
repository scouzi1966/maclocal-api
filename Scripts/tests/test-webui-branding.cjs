// Run with Playwright available to Node and a running 'afm -w' or 'afm mlx ... -w'.
// Set AFM_WEBUI_TEST_CHAT=1 to exercise a real turn and check message placement.
// node Scripts/tests/test-webui-branding.cjs http://127.0.0.1:9999 [chromium|webkit]
const assert = require('node:assert/strict');
const playwright = require('playwright');

const url = new URL(process.argv[2]);
const engine = process.argv[3] || 'chromium';
assert(['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname), 'Use a local AFM server');
assert(['chromium', 'webkit'].includes(engine));

async function check(browser, mobile) {
    const page = await browser.newPage({
        viewport: mobile ? { width: 390, height: 844 } : { width: 1300, height: 860 },
        colorScheme: mobile ? 'dark' : 'light',
        isMobile: mobile,
        hasTouch: mobile
    });
    const errors = [];
    let polls = 0;
    page.setDefaultTimeout(15000);
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
        const path = new URL(request.url()).pathname;
        if (path === '/metrics') polls++;
        if (path.startsWith('/afm/launcher/')) errors.push(path);
    });
    const props = await (await page.request.get(new URL('/props', url).href)).json();
    const manifest = await (await page.request.get(new URL('/manifest.webmanifest', url).href)).json();
    assert.equal(manifest.name, 'AFM');
    assert.equal(manifest.short_name, 'AFM');
    await page.goto(url.href, { waitUntil: 'domcontentloaded' });
    const strip = page.locator('#afm-model-info');
    await strip.waitFor();
    assert.equal(await page.title(), 'AFM');
    assert.equal(await page.locator('.afm-wordmark:visible').innerText(), 'AFM');
    assert.equal(await page.locator('.afm-sub:visible').innerText().then(s => s.toLowerCase()), 'llama.cpp webui');
    if (!mobile) {
        const logo = page.locator('[aria-label="Expand navigation"] img[alt="AFM"]');
        await logo.waitFor();
        assert(await logo.evaluate(img => img.complete && img.naturalWidth > 0));
    }
    if (props.role === 'router') {
        assert.equal(await page.locator('.afm-ai-badge').count(), 0);
    } else {
        const backend = props.role === 'mlx' ? 'Swift MLX' : 'Apple Intelligence';
        assert.equal(await page.locator('.afm-ai-badge:visible').innerText(), backend);
        assert.equal(await strip.getAttribute('data-backend'), backend);
        const n = props.default_generation_settings.n_ctx;
        const ctx = (n % 1024 ? n : n / 1024 + 'K') + ' ctx';
        assert((await strip.innerText()).includes(ctx));
        if (props.modalities.vision) assert.match(await strip.innerText(), /Vision/);
    }

    if (process.env.AFM_WEBUI_TEST_CHAT === '1') {
        const prompt = 'What is the capital of Canada? Reply with just the name of the city.';
        const input = page.locator('[contenteditable=true]:visible').first();
        await input.click();
        await page.keyboard.insertText(prompt);
        await page.getByRole('button', { name: /^Send( message)?$/i }).last().click();
        await page.getByText(/Ottawa/i).first().waitFor({ timeout: 45000 });
        await page.getByRole('button', { name: /^Stop$/i }).last().waitFor({ state: 'hidden' });
        await page.waitForFunction(() => document.title.endsWith(' - AFM'));
        await page.waitForFunction(() => {
            const message = document.querySelector('[aria-label="User message with actions"]');
            const toolbar = document.querySelector('.afm-toolbar');
            return message && toolbar && message.getBoundingClientRect().top >= toolbar.getBoundingClientRect().bottom;
        });
        await page.reload({ waitUntil: 'domcontentloaded' });
        await page.getByText(/Ottawa/i).first().waitFor();
        assert.equal(await strip.count(), 1);
        assert(await strip.isVisible());
    }

    const dash = page.locator('#afm-dash');
    const status = page.locator('#afm-dash-status');
    const pause = page.locator('#afm-pause');
    assert.equal(polls, 0);
    await page.locator('#afm-console-toggle').click();
    await page.waitForFunction(() => document.querySelector('#afm-dash-status').textContent === 'live');
    assert.equal(await dash.getAttribute('data-mode'), 'summary');
    const checkSpace = async () => {
        if (mobile) return;
        await page.waitForFunction(() => {
            const input = document.querySelector('.conversation-chat-form [data-slot="input-area"]');
            const drawer = document.querySelector('#afm-dash');
            return input && drawer && input.getBoundingClientRect().right <= innerWidth - drawer.offsetWidth;
        });
    };
    await checkSpace();
    assert.equal(await page.locator('#afm-dash-model').innerText(), await strip.getAttribute('data-model'));
    assert.equal(await page.locator('#afm-console-caps').innerText(), await strip.innerText());
    assert(await page.locator('[data-key="ttft"]').isVisible());
    assert(!await page.locator('#afm-latency-grid').isVisible());
    await pause.click();
    assert.equal(await status.innerText(), 'paused');
    const paused = polls;
    await page.waitForTimeout(1200);
    assert.equal(polls, paused);
    await page.locator('#afm-refresh').click();
    await page.waitForFunction(() => !document.querySelector('#afm-refresh').disabled);
    assert.equal(polls, paused + 1);
    assert.equal(await status.innerText(), 'paused');
    await pause.click();
    await page.locator('#afm-console-stats').click();
    await page.locator('#afm-latency-grid').waitFor();
    await checkSpace();
    await page.waitForTimeout(1300);
    assert(polls >= paused + 3);
    assert(await dash.evaluate(el => el.scrollWidth <= el.clientWidth + 1), 'Dashboard overflow');
    await page.keyboard.press('Escape');
    assert.equal(await dash.getAttribute('aria-hidden'), 'true');
    await page.locator('#afm-dash-toggle').click();
    assert.equal(await dash.getAttribute('data-mode'), 'details');
    await page.locator('#afm-dash-close').click();
    const closed = polls;
    await page.waitForTimeout(1200);
    assert.equal(polls, closed);
    assert.deepEqual(errors, []);
    console.log('PASS', engine, mobile ? 'mobile' : 'desktop', await strip.innerText());
    await page.close();
}

(async () => {
    const browser = await playwright[engine].launch({ executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH });
    try {
        await check(browser, false);
        await check(browser, true);
    } finally {
        await browser.close();
    }
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
