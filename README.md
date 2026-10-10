# PalmPal

**Harvard AC215-E115 Final Project — Team PalmPal**

PalmPal is a proposed educational tool for identifying palm tree species and
making botanical information easier to explore. The project proposal brings
together image-based machine learning and a source-grounded AI assistant to
help people learn about palms and their care.

> **Proposal, not implementation status:** The features, architecture, and
> evaluation criteria below describe the team's plans in its
> [project proposal](ac215_ms1_proposal_palmpal_v2a.pdf). They are not claims
> that those features have been completed or deployed.

## The problem and intended users

Palm trees (family Arecaceae) are ecologically resilient and economically
important, but information about their many species, seeds (including dates),
and cultivation needs is scattered across specialized botanical resources.
Finding and interpreting that information can be difficult for non-experts.

The proposed tool is intended for:

- Students and educators learning botany
- Hobbyist and professional growers
- Landscapers and nursery staff
- Date farmers
- Conservationists

## Proposed experience

The proposal envisions a web-based application with:

- **Palm photo identification:** Capture or upload a palm image and use a
  machine-learning model to predict its species.
- **Interactive botanical assistant:** Ask questions and receive educational
  information, including identification support, grounded in retrieved
  reference material.
- **Data browsing panel:** Browse project data, files, and search results.

The assistant is intended to complement, not replace, botanical references.
The proposal recognizes that a single image may not contain enough detail to
distinguish visually similar species.

## Proposed data and methods

The team proposes collecting and preprocessing palm images and related
botanical information from sources such as:

- [Palmweb — Palms of the World Online](https://palmweb.org/) for taxonomy and
  species descriptions
- [iNaturalist](https://www.inaturalist.org/) and
  [Pl@ntNet / PlantNet-300K](https://plantnet.org/) for biodiversity images
- Field-collected palm photographs
- [Palm Seedlings](https://palmseedlings.com/species/), a visual palm archive
  cited in the proposal

Planned data includes images, species names, classifications, locations,
distribution information, and general descriptions. The proposal anticipates
reconciling inconsistent labels and taxonomy across sources and addressing
limited examples for rare species.

The proposed methods include:

1. Preprocess a diverse image dataset and its associated botanical attributes.
2. Generate data embeddings and store them in a vector database; key attributes
   may also be stored in a relational database.
3. Develop a machine-learning model for palm species recognition.
4. Retrieve relevant reference material to support the assistant's answers
   (a retrieval-augmented generation, or RAG, approach).

## Preliminary architecture and project plan

The proposal's preliminary design connects these components:

1. **Data collection and preprocessing** for palm images and botanical records.
2. **Vector and relational databases** for embedded reference material and
   selected structured attributes.
3. **Species-recognition model** for image-based identification.
4. **Web interface** for image capture or upload, the assistant, and data
   browsing.
5. **Scalable backend** intended to support multiple concurrent users.
6. **Containerized deployment with Docker** to deliver an accessible web app.

The tentative development sequence is to prepare and embed the data, develop
the recognition model and interface, then build and integrate the scalable
backend, test, and deploy. The course project plan also includes a final
report, presentation, and demo.

## Proposed success criteria

The proposal sets out these targets for evaluating the planned system:

- More than **85% species-classification accuracy** on a held-out test set.
- Assistant responses grounded in retrieved sources, assessed through manual
  relevance and factual-accuracy checks.
- Stable response latency under simulated concurrent load.

These are goals from the proposal, not reported results.

## Risks and limitations

- **Fine-grained identification:** Similar-looking species can be difficult to
  distinguish, especially when photos lack flowers, fruit, or scale cues.
- **Data quality and imbalance:** Labels and taxonomies may conflict between
  sources, while rare species may have too few examples.
- **Assistant accuracy:** An LLM may produce incorrect botanical facts; the
  proposal's mitigation is to ground answers in retrieved, sourced data.
- **Project constraints:** Available time, compute, and budget may limit the
  dataset size, model complexity, or ability to train, host, and scale the
  system.

## Proposal and references

The [PalmPal project proposal](ac215_ms1_proposal_palmpal_v2a.pdf) is the
source for this project overview. It also cites Palmweb, Palm Seedlings, and:

> Ferreira et al. (2020). “Individual tree detection and species
> classification of Amazonian palms using UAV images and deep learning.”
> *Forest Ecology and Management*, 475, 118397.
