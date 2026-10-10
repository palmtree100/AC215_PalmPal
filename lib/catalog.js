import { DatabaseSync } from 'node:sqlite';
import { readFileSync } from 'node:fs';

export const traits = {
  leaf: ['fan', 'feather'],
  fruit: ['date', 'coconut', 'small'],
  climate: ['arid', 'tropical', 'subtropical'],
};

export function createCatalog(filename = ':memory:') {
  const db = new DatabaseSync(filename);
  db.exec('CREATE TABLE IF NOT EXISTS species (id TEXT PRIMARY KEY, record TEXT NOT NULL)');
  const seed = JSON.parse(readFileSync(new URL('../data/species.json', import.meta.url), 'utf8'));
  const insert = db.prepare('INSERT INTO species VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET record = excluded.record');
  db.exec('BEGIN');
  try {
    for (const species of seed) insert.run(species.id, JSON.stringify({ family: 'Arecaceae', ...species }));
    db.exec('COMMIT');
  } catch (error) {
    db.exec('ROLLBACK');
    db.close();
    throw error;
  }
  const all = () => db.prepare('SELECT record FROM species ORDER BY id').all().map(row => JSON.parse(row.record));
  return {
    all,
    get: id => {
      const row = db.prepare('SELECT record FROM species WHERE id = ?').get(id);
      return row ? JSON.parse(row.record) : undefined;
    },
    search: query => all().filter(item =>
      `${item.commonName} ${item.scientificName} ${item.region}`.toLowerCase().includes(query.toLowerCase())),
    close: () => db.close(),
  };
}

export function identify(catalog, observations) {
  if (!observations || typeof observations !== 'object' || Array.isArray(observations)) {
    throw new Error('Provide at least one leaf, fruit, or climate observation.');
  }
  const entries = Object.entries(observations);
  if (!entries.length || entries.some(([key, value]) => !traits[key]?.includes(value))) {
    throw new Error('Use the supported leaf, fruit, and climate observations.');
  }
  return catalog.all().map(species => ({
    species,
    score: entries.filter(([key, value]) => species[key] === value).length / entries.length,
  })).filter(match => match.score > 0).sort((a, b) => b.score - a.score);
}

export function answerFromCatalog(species, question) {
  const text = question.toLowerCase();
  if (/\b(date|dates|fruit|seed|seeds|pollination|edible)\b/.test(text)) return `${species.dates} ${species.notes}`;
  if (/\b(care|grow|growing|cultivation|water|watering|soil|sun|frost|plant|planting)\b/.test(text)) return species.care;
  return `${species.commonName} (${species.scientificName}) belongs to Arecaceae. ${species.region}. ${species.notes} ${species.care}`;
}
