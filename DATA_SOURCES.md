# Data sources and rights

Reviewed 2026-11-25. A public download is not automatically a redistribution license.
The source files, extracted text, generated recall PDF, and vector index are excluded from Git.
This file and the downloader are intended for GitHub.

## Default indexed source

### DOE/NREL — Plug-In Electric Vehicle Handbook for Consumers
- URL: https://afdc.energy.gov/files/u/publication/pev_consumer_handbook.pdf
- Publisher: U.S. Department of Energy / National Renewable Energy Laboratory.
- Date: **February 2015**, DOE/GO-102015-4616, verified on physical PDF page 16.
- 16 physical PDF pages; maintenance page 8, range factors page 5, charging pages 9–15.
- Terms: https://www.energy.gov/web-policies — DOE government information is public domain,
  with acknowledgement requested; third-party contributions, photographs and illustrations
  may carry separate rights. The report includes credited third-party images.
- Decision: do not assume the whole illustrated PDF is freely redistributable. Download from
  the publisher during local setup/Space image build, extract locally, and commit neither
  PDF, text nor index. Attribute DOE/NREL in citations. No manufacturer affiliation is implied.
- Scope: historical consumer education, not a current technical repair manual.

## Optional sources, not in the default evaluation

### NHTSA — Interim EV/HEV High-Voltage Battery Guidance (2012)
- URL: https://www.nhtsa.gov/sites/nhtsa.gov/files/interimguide_electrichybridvehicles_012012_v3.pdf
- Government safety guidance, with owner and trained-responder sections.
- Terms: U.S. federal government-authored works generally fall under 17 U.S.C. §105.
  Government hosting does not waive rights in third-party contributions; no blanket
  redistribution license is asserted for this document.
- Decision: optional `--with-nhtsa`, download only; exclude raw and derived content from Git.
- Access result in this environment: **HTTP 403**, not downloaded or indexed.
- Audience restrictions must be preserved; responder procedures are not DIY owner instructions.

### NHTSA — Towing and Recovery Operators / Storage Facilities (March 2014)
- URL: https://www.nhtsa.gov/sites/nhtsa.gov/files/811576-interimguidehev-hv-batt_towing-recovery-storage-v2.pdf
- DOT HS 811 576, Version 2.
- Terms: same conservative federal-work/third-party distinction as above. No blanket
  license is assumed from the `.gov` domain.
- Decision: optional `--with-nhtsa`; do not commit PDF, extracted text or index.
- Access result: **HTTP 403**, not downloaded or indexed.
- Scope: trained and equipped towing/storage professionals.

### NHTSA recalls public API — 2020 Chevrolet Bolt EV
- URL: https://api.nhtsa.gov/recalls/recallsByVehicle?make=CHEVROLET&model=BOLT%20EV&modelYear=2020
- API documentation: https://www.nhtsa.gov/nhtsa-datasets-and-apis
- Terms: public unauthenticated government API with manufacturer-supplied recall fields.
  Do not infer a separate open-content license for manufacturer descriptions or attachments.
- Decision: optional `--with-recalls`; download JSON and generate a clearly labelled PDF locally.
  Both remain outside Git, as does their derived index. The download/render path was tested.
- Page meaning: a **physical page of the generated snapshot PDF**, not an official recall
  notice page. The source name and PDF disclose that distinction.
- Scope: historical make/model/year records, **not a live or VIN-specific recall lookup**.
  Check https://www.nhtsa.gov/recalls and the manufacturer for current VIN applicability.
- The API output is not part of the default 20-question evaluation.

## Not included

No manufacturer owner's manual or service manual is currently downloaded or indexed.
Add one only after reviewing its actual terms; free-to-read does not mean free-to-republish.
Never add third-party copyrighted material under the project's MIT code license.

## Provenance and artifact handling

`sources.json` lists configured documents. `data/manifest.json` records the selected sources,
URLs, SHA-256 hashes, physical page counts and observation timestamps. The index manifest
records source provenance, model identifiers, chunk settings and artifact checksums.
An observation timestamp for a cached file means local verification, not a fresh remote fetch.

The Space image builds its own artifact from public download endpoints; Git contains only
code and metadata. This is a download/build workflow, not a claim that a public image confers
redistribution rights. For a source that restricts hosted retrieval or public excerpts as well
as redistribution, do not use it in a public Space: obtain permission or keep the entire
deployment and artifact private. Do not publish a private artifact URL or access token.

Model cards: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 and
https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2.
Model weight licenses are separate from source document terms.
