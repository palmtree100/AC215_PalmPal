import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { createCatalog, identify, answerFromCatalog } from './lib/catalog.js';
import { askAI, validateImage } from './lib/ai.js';

const assets = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/app.js': ['app.js', 'text/javascript; charset=utf-8'],
  '/style.css': ['style.css', 'text/css; charset=utf-8'],
};

async function readJSON(request) {
  let size = 0;
  const chunks = [];
  for await (const chunk of request) {
    size += chunk.length;
    if (size > 6_000_000) {
      const error = new Error('Request is too large.');
      error.status = 413;
      throw error;
    }
    chunks.push(chunk);
  }
  try {
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if (!body || typeof body !== 'object' || Array.isArray(body)) throw new Error();
    return body;
  } catch {
    const error = new Error('Provide a JSON object.');
    error.status = 400;
    throw error;
  }
}

export function createApp({ catalog = createCatalog(), aiKey = process.env.OPENAI_API_KEY, aiModel = process.env.OPENAI_MODEL, ai = askAI } = {}) {
  const server = createServer(async (request, response) => {
    response.setHeader('X-Content-Type-Options', 'nosniff');
    response.setHeader('Referrer-Policy', 'no-referrer');
    response.setHeader('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'");
    const json = (status, body) => {
      response.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
      response.end(JSON.stringify(body));
    };
    try {
      const url = new URL(request.url, 'http://localhost');
      if (request.method === 'GET' && assets[url.pathname]) {
        const [file, type] = assets[url.pathname];
        const content = await readFile(new URL(`./public/${file}`, import.meta.url));
        response.writeHead(200, { 'Content-Type': type });
        response.end(content);
      } else if (request.method === 'GET' && url.pathname === '/api/species') {
        json(200, catalog.search((url.searchParams.get('q') || '').slice(0, 200)));
      } else if (request.method === 'GET' && url.pathname === '/api/config') {
        json(200, { aiEnabled: Boolean(aiKey) });
      } else if (request.method === 'POST' && ['/api/identify', '/api/ask', '/api/photo'].includes(url.pathname)) {
        if (!request.headers['content-type']?.startsWith('application/json')) return json(415, { error: 'Use application/json.' });
        // Same-origin browser requests only; JSON also prevents simple cross-origin form submissions.
        if (request.headers.origin && request.headers.origin !== `http://${request.headers.host}` &&
            request.headers.origin !== `https://${request.headers.host}`) return json(403, { error: 'Cross-origin requests are not allowed.' });
        const body = await readJSON(request);
        if (url.pathname === '/api/identify') {
          try {
            json(200, { method: 'trait similarity (not a trained image model)', matches: identify(catalog, body), warning: 'Scores measure matching observations, not probabilities. Similar species and hybrids may be absent from this small catalog.' });
          } catch (error) { json(400, { error: error.message }); }
          return;
        }
        let species;
        if (url.pathname === '/api/ask') {
          species = typeof body.speciesId === 'string' && catalog.get(body.speciesId);
          if (!species) return json(404, { error: 'Select a catalog species.' });
          if (typeof body.question !== 'string' || !body.question.trim() || body.question.length > 1000) {
            return json(400, { error: 'Enter a question of 1–1000 characters.' });
          }
          if (body.useAI !== true) return json(200, { answer: answerFromCatalog(species, body.question), source: species.source, mode: 'Offline catalog summary, not generated AI' });
        }
        if (!aiKey) return json(503, { error: 'AI is not configured. Use the offline catalog and trait matcher.' });
        if (body.consent !== true) return json(400, { error: 'Consent is required before sending text or photos to the AI provider.' });
        if (url.pathname === '/api/photo') {
          try { validateImage(body.image); } catch (error) { return json(400, { error: error.message }); }
        }
        try {
          const answer = await ai({ species, question: body.question, image: url.pathname === '/api/photo' ? body.image : undefined, catalog: catalog.all() }, { key: aiKey, model: aiModel });
          json(200, { answer, source: species?.source, mode: 'AI suggestion — verify with local botanical expertise' });
        } catch {
          json(502, { error: 'AI service unavailable. Try again later or use the offline tools.' });
        }
      } else {
        json(404, { error: 'Not found.' });
      }
    } catch (error) {
      json(error.status || 500, { error: error.status ? error.message : 'Unable to process request.' });
    }
  });
  server.on('close', () => catalog.close());
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const server = createApp({ catalog: createCatalog(process.env.PALMPAL_DB || 'palmpal.sqlite') });
  server.listen(Number(process.env.PORT || 3000), process.env.HOST || '127.0.0.1', () => {
    console.log(`PalmPal listening on ${JSON.stringify(server.address())}`);
  });
}
