import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createCatalog, identify, answerFromCatalog } from '../lib/catalog.js';

test('catalog searches scientific/common names and regions and uses parameterized lookup', () => {
  const catalog = createCatalog();
  try {
    assert.equal(catalog.all().length, 6);
    assert.equal(catalog.search('PHOENIX').length, 2);
    assert.equal(catalog.search('coconut')[0].scientificName, 'Cocos nucifera');
    assert.equal(catalog.search('Madagascar')[0].id, 'areca');
    assert.deepEqual(catalog.search('missing'), []);
    assert.equal(catalog.get("' OR 1=1 --"), undefined);
    for (const species of catalog.all()) {
      assert.equal(species.family, 'Arecaceae');
      assert.match(species.source, /^https:\/\//);
      assert.ok(species.care && species.dates && species.notes);
    }
  } finally { catalog.close(); }
});

test('SQLite catalog persists and repeated startup does not duplicate species', () => {
  const directory = mkdtempSync(join(tmpdir(), 'palmpal-'));
  try {
    let catalog = createCatalog(join(directory, 'test.sqlite'));
    catalog.close();
    catalog = createCatalog(join(directory, 'test.sqlite'));
    assert.equal(catalog.all().length, 6);
    catalog.close();
  } finally { rmSync(directory, { recursive: true, force: true }); }
});

test('trait identification ranks candidates and rejects unknown or absent observations', () => {
  const catalog = createCatalog();
  try {
    const matches = identify(catalog, { leaf: 'feather', fruit: 'date', climate: 'arid' });
    assert.equal(matches[0].species.id, 'date-palm');
    assert.equal(matches[0].score, 1);
    assert.equal(matches[1].species.id, 'canary-date');
    assert.equal(matches[1].score, 2 / 3);
    assert.equal(identify(catalog, { leaf: 'fan' }).length, 2);
    for (const input of [{}, null, [], { leaf: 'invalid' }, { unexpected: 'fan' }]) {
      assert.throws(() => identify(catalog, input));
    }
  } finally { catalog.close(); }
});

test('offline summaries distinguish dates, cultivation, and general botanical education', () => {
  const catalog = createCatalog();
  try {
    const date = catalog.get('date-palm');
    assert.match(answerFromCatalog(date, 'How are dates pollinated?'), /managed pollination/);
    assert.equal(answerFromCatalog(date, 'What soil and watering does it need?'), date.care);
    assert.match(answerFromCatalog(date, 'Tell me about this palm'), /Arecaceae/);
    assert.match(answerFromCatalog(catalog.get('coconut'), 'Does it produce dates?'), /not dates/);
  } finally { catalog.close(); }
});
