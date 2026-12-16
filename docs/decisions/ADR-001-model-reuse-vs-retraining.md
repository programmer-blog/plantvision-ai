# ADR-001 — Model reuse versus retraining

Status: proposed for adoption at kickoff.

## Context
Research source code and a raw potato dataset are recovered. No verified three-class trained potato model is available. The recovered legacy CNN has uncertain identity; old metrics have unresolved split and provenance differences.

## Decision
Train a new CNN using the recovered architecture and a versioned, independently partitioned dataset. Preserve historical artifacts unmodified. Keep legacy checkpoint outside deployment; defer its compatibility investigation. Compare pretrained ResNet-50 on the same splits after baseline establishment. Use standard architecture-specific preprocessing for new ResNet experiments and document differences from original 1/255 approach.

## Rationale and trade-offs
Retraining costs compute and does not guarantee historical accuracy, but provides traceable model identity, reproducible preprocessing, checkpoint and evaluation. CNN first minimizes initial serving complexity; deployment model selection remains evidence-based. This is a new thesis-derived implementation, not an exact reproduction.

## Revisit when
A verified original potato checkpoint is recovered, independent evaluation indicates inadequate CNN performance, or CPU memory/latency constraints require a different model.
