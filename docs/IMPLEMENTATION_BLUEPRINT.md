# PlantVision AI — Implementation Blueprint v0.1

Status: proposed implementation baseline; no application deployed yet.

## Goal and scope
Public experimental potato leaf image classifier based on UEF master's research. Support JPEG/PNG, three target categories, model scores and limitations. No diagnosis guarantee. No accounts, payments, database or GPU serving initially. RAG and optional weather context follow first release; no unvalidated disease-risk estimates.

## Architecture
Next.js/TypeScript web app -> HTTPS -> FastAPI modular service -> TensorFlow/Keras model loaded once. Python training and evaluation scripts remain separate from serving. Docker and GitHub Actions for tests/build/deployment checks. No image persistence by default. Choose hosting only after measuring memory, latency and cost. Keep credentials server-side.

## First model and data
Reimplement recovered CNN (128x128 RGB, convolution/pooling 32/64/128, flatten, dense 128, three-class softmax). Preserve original architecture as baseline; any change must be recorded. Explicit preprocessing and class mapping. Proposed grouped stratified 70/15/15 split, fixed seed 42, subject to audit and minority representation. Augmentation only in training. Record checksums, relative paths, labels, groups and split assignments. Compare class weighting and augmentation using validation only if needed. Save best validation checkpoint, training config, model metadata and version. Report macro F1, per-class precision/recall, confusion matrix, score calibration and latency; independent field and unsupported-input checks before public release. No arbitrary accuracy guarantee. Compare ResNet-50 after first baseline, before or after public release depending on evidence; do not deploy an unsuitable CNN merely to meet schedule.

## API and operational acceptance
GET /health/live, GET /health/ready, GET /api/v1/model, POST /api/v1/predict. Bound file size/dimensions, validate decoded image, handle invalid/corrupt uploads, bound inference concurrency. Return model version, prediction, scores, request ID and timing. Use 'model score', not calibrated probability unless validated. Document experimental limits and uncertain inputs. Automated tests, structured logs without raw photos, deployment smoke checks, rollback and rate limits. Public demo contingent on data/model licensing and acceptable documented evaluation; otherwise use a clearly restricted demo.

## Delivery sequence
M0: PV-001 complete; PV-002 consolidated; PV-003 dataset audit open; PV-004 legacy compatibility deferred as nonblocking; PV-005 retraining proposed in ADR-001. PV-006 repository/environment bootstrap.
M1: PV-007 dataset provenance/manifest/grouped split; PV-008 CNN implementation and training; PV-009 evaluation/export and local inference smoke test.
M2: PV-010 FastAPI; PV-011 Next.js UI; integration tests.
M3: PV-012 independent field/unsupported-input evaluation and release decision; PV-013 Docker/CI/hosting/public smoke tests.
M4: ResNet comparison, bounded evidence retrieval/LLM with source citations and evaluation, optional weather. No vector database until justified.
M5: hardening, monitoring and portfolio case study.

## PV-006 — Repository bootstrap
Initialize local Git repo and private GitHub repository when ready. Add README, docs and ignore rules. Store original research and raw dataset outside tracked files. Check Python, Git, Node and pnpm availability. Select and pin compatible Python/TF dependencies in next ticket. Acceptance: clean Git status after initial commit, no large/private data tracked, verified local tools and dataset accessible. No training or cloud purchase in this ticket.
