# PalmPal
Harvard AC215-E115 Final Project - Team PalmPal

PalmPal is an educational starter application for exploring the palm family
(Arecaceae), possible species identifications, cultivation, and dates. It serves
students and educators, growers, landscapers and nurseries, date farmers, and
conservationists.

## Run locally

Requires **Node.js 22.13 or newer**, including the built-in `node:sqlite` module
(which may emit an experimental warning). There are no third-party dependencies.

```sh
npm start
```

Open <http://127.0.0.1:3000>. The SQLite catalog is created at `palmpal.sqlite`
and seeded on startup. `PALMPAL_DB` overrides the database path; `PORT` overrides
the port. `HOST` defaults to loopback intentionally.

```sh
npm run check
npm test
```

## What works

- Search six starter species by common/scientific name or region.
- Read cultivation, date/seed information, and botanical source links.
- Rank candidates using leaf shape, fruit type, and growing climate. This is a
  deterministic trait-similarity baseline, **not trained ML**. Percentages are
  fractions of matched observations, not confidence probabilities.
- Ask about a selected species offline. These answers are topic-based catalog
  summaries, not an LLM, and cannot answer arbitrary botanical questions.
- Optionally use an LLM for grounded educational Q&A and a vision-capable model
  for tentative photo identification.

### Optional AI

Set `OPENAI_API_KEY` in the server environment before `npm start`. Optionally set
`OPENAI_MODEL` to a Chat Completions-compatible vision model (default:
`gpt-4o-mini`). No `.env` loader is included; do not put credentials in source
files. Keys remain server-side, and calls go only to OpenAI's fixed HTTPS API.
Requests may incur provider charges.

The user must explicitly enable AI for questions and consent to sending text or
photos to OpenAI. Uploads accept JPEG/PNG up to 4 MB. PalmPal does not persist
questions or photos; provider retention policies still apply. Remove personal
details and image location metadata before uploading. AI is never silently used
as a fallback; provider failures leave offline tools available.

This is a **local MVP**, not an authenticated public service. Before deployment,
add authentication, request/rate quotas, HTTPS, and an appropriate privacy policy
to prevent abuse of paid AI calls. Do not expose it publicly with a provider key
without those protections.

## Data and limitations

`data/species.json` contains manually curated, general educational summaries and
reference links to University of Florida IFAS plant profiles. The linked sources
are reading references, not a live ingestion pipeline; link availability was not
verified in the implementation environment. Catalog startup upserts bundled
records by ID. Taxonomy, local conditions, and source material may change; have a
botanical expert review data before using it for consequential decisions.

The catalog is intentionally small, lacks species-specific image training data,
and does not cover all palms, hybrids, diseases, or regional cultivation needs.
AI photo results may suggest species outside the catalog and may be wrong. There
is **no custom trained palm classifier** or measured identification accuracy.
Use several diagnostic views and seek expert confirmation. Never eat
unidentified fruit, prescribe pesticides from this tool, or collect wild palms;
check local invasive-species guidance before planting.

## Architecture and next steps

The dependency-free HTTP server serves a browser interface and JSON endpoints:
`GET /api/species?q=`, `GET /api/config`, `POST /api/identify`,
`POST /api/ask`, and `POST /api/photo`. SQLite stores the species catalog.
The optional AI adapter supplies catalog context to a hosted multimodal model.
Tests use Node's built-in test runner and mock provider calls.

Further work needs expert-reviewed broader data, a licensed and representative
palm/seed image dataset, a trained and evaluated classifier with unknown-species
rejection, retrieval over larger botanical resources, and stakeholder usability
testing. These are not implied by the starter catalog or the hosted AI option.
