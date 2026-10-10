import test from 'node:test';
import assert from 'node:assert/strict';
import { createApp } from '../server.js';
import { askAI, validateImage } from '../lib/ai.js';

const image = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aD1sAAAAASUVORK5CYII=';

async function withServer(options, action) {
  const server = createApp({ aiKey: '', ...options });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  const post = (path, body, headers = {}) => fetch(base + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body),
  });
  try { await action(base, post); }
  finally { await new Promise(resolve => server.close(resolve)); }
}

test('HTTP serves the interface, catalog, trait matching and offline answers without AI', async () => {
  await withServer({}, async (base, post) => {
    const page = await fetch(base);
    assert.equal(page.status, 200);
    assert.match(await page.text(), /PalmPal/);
    assert.match(page.headers.get('content-security-policy'), /object-src 'none'/);
    assert.equal((await (await fetch(base + '/api/species?q=Phoenix')).json()).length, 2);
    assert.deepEqual(await (await fetch(base + '/api/config')).json(), { aiEnabled: false });
    const match = await post('/api/identify', { fruit: 'coconut' });
    assert.equal((await match.json()).matches[0].species.id, 'coconut');
    const answer = await post('/api/ask', { speciesId: 'date-palm', question: 'How do I grow it?' });
    assert.match((await answer.json()).answer, /Full sun/);
    assert.equal((await post('/api/photo', { image, consent: true })).status, 503);
    assert.equal((await post('/api/ask', { speciesId: 'date-palm', question: 'Care?', useAI: true, consent: true })).status, 503);
  });
});

test('HTTP rejects malformed inputs, absent species, oversized requests and cross-origin posts', async () => {
  await withServer({}, async (base, post) => {
    assert.equal((await post('/api/identify', {})).status, 400);
    assert.equal((await post('/api/identify', { leaf: 'invalid' })).status, 400);
    assert.equal((await post('/api/ask', { speciesId: 'unknown', question: 'Care?' })).status, 404);
    assert.equal((await post('/api/ask', { speciesId: 'date-palm', question: '' })).status, 400);
    assert.equal((await post('/api/ask', { speciesId: 'date-palm', question: 'x'.repeat(1001) })).status, 400);
    assert.equal((await post('/api/identify', { leaf: 'fan' }, { Origin: 'https://untrusted.example' })).status, 403);
    assert.equal((await post('/api/identify', {}, { 'Content-Type': 'text/plain' })).status, 415);
    assert.equal((await post('/api/identify', null)).status, 400);
    assert.equal((await fetch(base + '/api/identify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{' })).status, 400);
    assert.equal((await post('/api/identify', { leaf: 'x'.repeat(6_000_000) })).status, 413);
    assert.equal((await fetch(base + '/data/species.json')).status, 404);
    assert.equal((await fetch(base + '/lib/ai.js')).status, 404);
  });
});

test('AI routes require consent, validate images, and do not return provider secrets on failure', async () => {
  let calls = 0;
  await withServer({ aiKey: 'test-value', ai: async input => {
    calls++;
    assert.equal(input.catalog.length, 6);
    return 'Possible palm; verify with an expert.';
  } }, async (base, post) => {
    assert.deepEqual(await (await fetch(base + '/api/config')).json(), { aiEnabled: true });
    const question = { speciesId: 'date-palm', question: 'How does it grow?', useAI: true };
    assert.equal((await post('/api/ask', question)).status, 400);
    assert.equal((await post('/api/photo', { image })).status, 400);
    assert.equal((await post('/api/photo', { image: 'https://untrusted.example/image', consent: true })).status, 400);
    assert.equal((await post('/api/photo', { image: 'data:image/png;base64,YWJj', consent: true })).status, 400);
    assert.equal(calls, 0);
    assert.equal((await post('/api/photo', { image, consent: true })).status, 200);
    const answer = await post('/api/ask', { ...question, consent: true });
    assert.match((await answer.json()).mode, /AI suggestion/);
    assert.equal(calls, 2);
  });
  await withServer({ aiKey: 'test-value', ai: async () => { throw new Error('private-provider-detail'); } }, async (_, post) => {
    const response = await post('/api/photo', { image, consent: true });
    assert.equal(response.status, 502);
    assert.doesNotMatch(await response.text(), /private-provider-detail/);
  });
});

test('AI adapter sends grounded text and image requests and handles provider errors', async () => {
  const requests = [];
  const options = { key: 'test-value', fetchImpl: async (url, init) => {
    assert.equal(url, 'https://api.openai.com/v1/chat/completions');
    assert.equal(init.headers.Authorization, 'Bearer ' + options.key);
    requests.push(JSON.parse(init.body));
    return { ok: true, json: async () => ({ choices: [{ message: { content: 'A tentative suggestion.' } }] }) };
  } };
  await askAI({ species: { commonName: 'Date palm' }, question: 'Care?', catalog: [] }, options);
  await askAI({ image, catalog: [] }, options);
  assert.match(requests[0].messages[0].content, /Use only the supplied catalog/);
  assert.match(requests[0].messages[1].content[0].text, /Care/);
  assert.equal(requests[1].messages[1].content[1].image_url.url, image);
  await assert.rejects(askAI({ catalog: [] }, { key: '' }), /not configured/);
  await assert.rejects(askAI({ catalog: [] }, { key: 'test-value', fetchImpl: async () => ({ ok: false }) }), /request failed/);
  await assert.rejects(askAI({ catalog: [] }, { key: 'test-value', fetchImpl: async () => ({ ok: true, json: async () => ({}) }) }), /no answer/);
  assert.equal(validateImage(image), image);
  assert.throws(() => validateImage('data:image/svg+xml;base64,YWJj'));
  assert.throws(() => validateImage('x'.repeat(5_600_001)));
});
