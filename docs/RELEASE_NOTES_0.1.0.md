# PeopleGator v0.1.0

The first official PeopleGator release annotates digitized documents that already have OCR and page layouts. It detects faces and person mentions, uses image and OCR evidence to propose names, and can link face and text occurrences to PeopleGatorApp person records.

## Install

Use Python 3.12 or newer, pip and Git in a virtual environment.

```bash
pip install "people-gator[full] @ git+https://github.com/LIBCAS/PeopleGator.git@v0.1.0"
```

Install `full` for all components, `tool` for local processing, `api` for a standalone server, or `client` for job submission and retrieval. Install `worker,tool` together on a processing host. Use a separate environment for the standalone `api` extra, which uses headless OpenCV. Local processing and workers can run on CPU. GPU processing requires CUDA hardware and a CUDA-enabled PyTorch build. PeopleGator is distributed under GPLv3.

## Processing engines

Select engines and their execution order in an INI file.

- **Face detection** finds faces and five landmarks in selected layout regions using a compatible YOLO face/keypoint model. **Face embedding** aligns faces and generates normalized vectors using pretrained timm weights.
- **Text entity detection** extracts source-grounded person mentions from OCR. **Text entity clustering** groups mentions across the document and proposes consolidated identities.
- **Single-face and batch face assignment** propose names using face crops or marked context images, captions, and available OCR evidence.
- **Entity matching** uses face proposals and text clusters to select or create PeopleGatorApp person records where the evidence supports a match.

The language-model engines require an OpenAI-compatible Responses endpoint, credentials, a model and a prompt template. Face assignment also requires image input support.

## Inputs and outputs

Process one document at a time with the `peoplegator` command. Supply ALTO or PAGE XML layouts, matching page JPEGs for image-based stages, and optional document and page metadata in JSON. Outputs include enriched ALTO or PAGE XML, JPEG overlays with face geometry and available names, embeddings in JSON or JSON Lines, and per-face LLM diagnostics in JSON. Linked face and OCR occurrences can share a person annotation. PeopleGator can save and resume processing from trusted stage checkpoints.

## Distributed processing and PeopleGatorApp

The DocAPI-based REST server uses PostgreSQL. The client submits jobs and retrieves result archives, and the worker runs the local processing command with the registered engine configuration and resources. Workers stream processing diagnostics and write a separate `processing.log` in each job directory.

The distributed client can request enriched ALTO and PAGE XML, annotated page images, per-face prompt diagnostics, and per-page face embeddings in JSON or JSON Lines. The requested files are included in the result archive.

A configured PeopleGatorApp deployment supports document, page, face and eligible text-mention export, with resolved person UUIDs and face embeddings where available. PeopleGator can also use existing app face annotations as input.

See the [PeopleGator documentation](https://github.com/LIBCAS/PeopleGator/blob/v0.1.0/Documentation.md) for deployment, configuration and format examples.
