const $ = selector => document.querySelector(selector);

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Request failed.');
  return result;
}

function text(tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}

function sourceLink(url) {
  const link = text('a', 'Read botanical source');
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}

function showAnswer(target, result) {
  target.replaceChildren(text('p', result.mode), text('p', result.answer));
  if (result.source) target.append(sourceLink(result.source));
}

async function submit(form, output, action) {
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const button = form.querySelector('button');
    button.disabled = true;
    output.textContent = 'Working…';
    try { await action(); } catch (error) { output.textContent = error.message; }
    finally { button.disabled = false; }
  });
}

let species = [];
function renderCatalog() {
  const query = $('#search').value.toLowerCase();
  const filtered = species.filter(item => `${item.commonName} ${item.scientificName} ${item.region}`.toLowerCase().includes(query));
  $('#catalog').replaceChildren(...filtered.map(item => {
    const card = document.createElement('article');
    card.append(text('h3', item.commonName), text('em', item.scientificName),
      text('p', `${item.family} · ${item.region}`), text('p', item.care),
      text('p', item.dates), text('p', item.notes), sourceLink(item.source));
    return card;
  }));
  if (!filtered.length) $('#catalog').append(text('p', 'No matches in this small starter catalog.'));
}

$('#search').addEventListener('input', renderCatalog);
submit($('#identify'), $('#matches'), async () => {
  const observations = Object.fromEntries([...new FormData($('#identify'))].filter(([, value]) => value));
  const result = await api('/api/identify', observations);
  $('#matches').replaceChildren(text('p', result.warning));
  for (const match of result.matches) {
    $('#matches').append(text('p', `${match.species.commonName} (${match.species.scientificName}): ${Math.round(match.score * 100)}% of observed traits match`));
  }
  if (!result.matches.length) $('#matches').append(text('p', 'No candidates. Try additional observations or seek expert help.'));
});
submit($('#ask'), $('#answer'), async () => {
  const body = Object.fromEntries(new FormData($('#ask')));
  body.useAI = $('#use-ai').checked;
  body.consent = $('#consent').checked;
  showAnswer($('#answer'), await api('/api/ask', body));
});
submit($('#photo'), $('#photo-result'), async () => {
  if (!$('#consent').checked) throw new Error('Consent is required before sending photos to OpenAI.');
  const file = $('#image').files[0];
  if (!file || file.size > 4 * 1024 * 1024 || !['image/jpeg', 'image/png'].includes(file.type)) {
    throw new Error('Choose a JPEG or PNG under 4 MB.');
  }
  const image = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Unable to read image.'));
    reader.readAsDataURL(file);
  });
  showAnswer($('#photo-result'), await api('/api/photo', { image, consent: true }));
});

try {
  species = await api('/api/species');
  $('#species').replaceChildren(...species.map(item => {
    const option = text('option', `${item.commonName} (${item.scientificName})`);
    option.value = item.id;
    return option;
  }));
  renderCatalog();
  const config = await api('/api/config');
  $('#use-ai').disabled = !config.aiEnabled;
  $('#photo-button').disabled = !config.aiEnabled;
  $('#ai-status').textContent = config.aiEnabled
    ? 'AI is enabled. Suggestions use a vision-capable language model and need expert verification.'
    : 'AI is not configured. The catalog, trait matcher, and offline Q&A still work.';
} catch (error) {
  $('#catalog').textContent = error.message;
  $('#ai-status').textContent = 'Unable to load configuration.';
}
