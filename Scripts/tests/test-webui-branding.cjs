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
    if (!mobile && process.env.AFM_WEBUI_TEST_CHAT === '1') {
        await page.addInitScript(() => {
            if (!localStorage.getItem('LlamaUi.config')) {
                localStorage.setItem('LlamaUi.config', JSON.stringify({ conversationTabs: true }));
            }
        });
    }
    await page.goto(url.href, { waitUntil: 'domcontentloaded' });
    const strip = page.locator('#afm-model-info');
    await strip.waitFor();
    assert.equal(await page.title(), 'AFM');
    assert.equal(await page.locator('.afm-wordmark:visible').innerText(), 'AFM');
    assert.equal(await page.locator('.afm-sub:visible').innerText().then(s => s.toLowerCase()), 'llama.cpp webui');
    if (!mobile) {
        const logo = page.locator('[aria-label="Expand navigation"] img[alt="AFM"]');
        await logo.waitFor();
        await logo.evaluate(img => img.decode());
        assert(await logo.evaluate(img => img.naturalWidth > 0));
    }
    if (props.role === 'router') {
        assert.equal(await page.locator('.afm-ai-badge').count(), 0);
    } else {
        const list = await (await page.request.get(new URL('/v1/models', url).href)).json();
        const caps = list.models.find(m => m.model === props.model_path).capabilities;
        const model = list.data.find(m => m.id === props.model_path);
        const backend = caps.includes('dwarfstar_runtime') ? 'DwarfStar' :
            caps.includes('mlx_runtime') || model.owned_by === 'mlx' ? 'Swift MLX' : 'Apple Intelligence';
        assert.equal(await page.locator('.afm-ai-badge:visible').innerText(), backend);
        assert.equal(await strip.getAttribute('data-backend'), backend);
        const n = model.max_context_length ?? props.default_generation_settings.n_ctx;
        assert.equal(props.default_generation_settings.n_ctx, n);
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
        if (!mobile) {
            await page.locator('nav[aria-label="Open conversations"]').waitFor();
            await page.waitForFunction(() => {
                const tabs = document.querySelector('nav[aria-label="Open conversations"]');
                return document.querySelector('.afm-toolbar').getBoundingClientRect().top >=
                    tabs.getBoundingClientRect().bottom;
            });
        }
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
    const metrics = await (await page.request.get(new URL('/metrics', url).href)).text();
    const reported = metrics.match(/^afm:max_concurrent_slots\{[^}]*model_name="([^"]*)"/m)?.[1];
    assert.equal(await page.locator('#afm-dash-model').innerText(), reported || 'Local AFM server');
    const selected = await strip.getAttribute('data-model');
    const chat = page.locator('#afm-chat-model');
    assert.equal(await chat.isVisible(), selected !== reported);
    if (selected !== reported) assert.equal(await chat.innerText(), 'Chat · ' + selected);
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
    const nextPoll = () => page.waitForRequest(req => new URL(req.url()).pathname === '/metrics');
    await Promise.all([nextPoll(), pause.click()]);
    const automaticPoll = nextPoll();
    await page.locator('#afm-console-stats').click();
    await page.locator('#afm-latency-grid').waitFor();
    await checkSpace();
    await automaticPoll;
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

// The local runtimes share the same /props role. Use a distinct server label
// and controlled counters so this also exercises gateway attribution and resume.
async function checkMetadataAndRates(browser) {
    const page = await browser.newPage({ serviceWorkers: 'block' });
    page.setDefaultTimeout(15000);
    const id = 'fixture/local-chat';
    const props = await (await page.request.get(new URL('/props', url).href)).json();
    Object.assign(props, { role: 'mlx', model_path: id, default_model: id });
    props.default_generation_settings.n_ctx = 32768;
    await page.route('**/props*', route => route.fulfill({ json: props }));
    await page.route('**/v1/models*', route => route.fulfill({ json: {
        object: 'list',
        data: [{ id, object: 'model', owned_by: 'mlx', loaded: true, max_context_length: 32768 }],
        models: [{ name: id, model: id, capabilities: ['chat', 'completion', 'dwarfstar_runtime'] }]
    }}));
    let count = 1;
    await page.route('**/metrics', route => route.fulfill({ body: [
        'afm:max_concurrent_slots{model_name="local-metrics"} 1',
        'afm:requests_started_total ' + count,
        'afm:requests_completed_total ' + count,
        'afm:generation_tokens_total ' + count * 100,
        'afm:request_decode_time_seconds_sum ' + count * 2
    ].join('\n') }));
    await page.goto(url.href, { waitUntil: 'domcontentloaded' });
    assert.equal(await page.locator('.afm-ai-badge:visible').innerText(), 'DwarfStar');
    assert.match(await page.locator('#afm-model-info').innerText(), /DwarfStar.*32K ctx/);
    await page.locator('#afm-console-toggle').click();
    const live = () => page.waitForFunction(() => document.querySelector('#afm-dash-status').textContent === 'live');
    await live();
    assert.equal(await page.locator('#afm-dash-model').innerText(), 'local-metrics');
    assert.equal(await page.locator('#afm-chat-model').innerText(), 'Chat · ' + id);
    const pause = page.locator('#afm-pause');
    await pause.click();
    await page.locator('#afm-refresh').click();
    await page.waitForFunction(() => !document.querySelector('#afm-refresh').disabled);
    count += 3;
    await pause.click();
    await live();
    const rate = page.locator('[data-key="tps"]');
    assert.match(await rate.innerText(), /lifetime avg/);
    assert.doesNotMatch(await page.locator('[data-key="sustained"]').innerText(), /[1-9]/);
    count += 3;
    await rate.filter({ hasText: '3 requests' }).waitFor();
    assert.match(await rate.innerText(), /50\.0 tok\/s/);
    count++;
    await rate.filter({ hasText: 'last request' }).waitFor();
    assert.match(await rate.innerText(), /100 tok/);
    await page.close();
    console.log('PASS', engine, 'runtime, metrics source and completion counts');
}

(async () => {
    const browser = await playwright[engine].launch({ executablePath: process.env.PLAYWRIGHT_EXECUTABLE_PATH });
    try {
        await check(browser, false);
        await check(browser, true);
        await checkMetadataAndRates(browser);
    } finally {
        await browser.close();
    }
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
