# Potato dataset preparation (PV-007)

Run from the repository root with the pinned Python environment:

```powershell
uv run python -m ml.datasets.prepare --archive data/raw/potato.zip --output data/processed/potato-v1
uv run python -m ml.datasets.split --dataset data/processed/potato-v1 --output data/processed/potato-v1/splits-v1.json
uv run python -m pytest -q
uv run ruff check ml tests
```

Both commands refuse to overwrite existing output. Keep the raw archive and
prepared datasets local (excluded from Git). The split manifest is the source
of truth for training, validation and test membership; no images are copied
or augmented by the split command. Training must consume the split assignments
rather than creating a second random split.

## Method

- Verify the source manifest and the SHA-256 of every prepared image.
- Group exact file and decoded-pixel matches plus 64-bit grayscale dHash
  candidates at Hamming distance <= 4. Grouping is transitive. Cross-label
  groups require review and stop the pipeline.
- Assign entire groups by class, largest first, with seeded SHA-256 ordering
  and a greedy allocation toward 70/15/15 targets (seed 42).
- Record source checksums, parameters, candidate pairs, groups and membership.

## Reference execution

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| early_blight | 700 | 150 | 150 |
| healthy | 106 | 23 | 23 |
| late_blight | 700 | 150 | 150 |
| Total | 1506 | 323 | 323 |

One candidate pair was flagged in Early Blight. These are reference results
from a local Linux execution, not field evaluation. Perceptual hashing is a
heuristic and does not establish independent plant identity. Data provenance,
licensing and independent field-image evaluation are still required before
public release. Do not select thresholds or models using final test results.
