"""Screen perceptual duplicates and build a deterministic grouped split manifest."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image

from ml.datasets.prepare import CLASS_MAP, file_sha256, validate_path

SPLITS = ("train", "validation", "test")
RATIOS = (70, 15, 15)


def difference_hash(path: Path) -> int:
    """64-bit dHash using adjacent grayscale pixels; not a leaf identity detector."""
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    value = 0
    for row in range(8):
        for col in range(8):
            i = row * 9 + col
            value = (value << 1) | int(pixels[i + 1] > pixels[i])
    return value


def group_images(
    records: list[dict], hashes: dict[str, int], threshold: int
) -> tuple[dict, list]:
    """Union exact and candidate near duplicates, including transitive links."""
    if not 0 <= threshold <= 64:
        raise ValueError("Threshold must be between 0 and 64")
    paths = sorted(r["path"] for r in records)
    parent = dict(zip(paths, paths, strict=True))

    def root(path: str) -> str:
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(a: str, b: str) -> None:
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    for field in ("sha256", "pixel_sha256"):
        seen = {}
        for record in records:
            path = record["path"]
            previous = seen.setdefault(record[field], path)
            union(path, previous)

    candidates = []
    for a, b in combinations(paths, 2):
        distance = (hashes[a] ^ hashes[b]).bit_count()
        if distance <= threshold:
            candidates.append({"a": a, "b": b, "distance": distance})
            union(a, b)

    groups = defaultdict(list)
    for path in paths:
        groups[root(path)].append(path)
    labels = {r["path"]: r["label"] for r in records}
    for members in groups.values():
        if len({labels[p] for p in members}) != 1:
            raise ValueError(
                f"Cross-label duplicate candidate; review before splitting: {members}"
            )
    return dict(groups), candidates


def allocate_groups(groups: dict, labels: dict[str, str], seed: int) -> dict[str, str]:
    """Allocate whole groups per class, greedily approaching the requested ratios."""
    by_label = defaultdict(list)
    for group_id, members in groups.items():
        by_label[labels[members[0]]].append((group_id, members))
    assigned = {}
    for label, items in sorted(by_label.items()):
        total = sum(len(members) for _, members in items)
        targets = {s: total * r / 100 for s, r in zip(SPLITS, RATIOS, strict=True)}
        counts = dict.fromkeys(SPLITS, 0)
        # Seeded SHA-256 ordering is independent of Python's process hash seed.
        items.sort(
            key=lambda item: (
                -len(item[1]),
                hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest(),
            )
        )
        for group_id, members in items:
            split = max(SPLITS, key=lambda s: targets[s] - counts[s])
            assigned[group_id] = split
            counts[split] += len(members)
        if not all(counts.values()):
            raise ValueError(f"Cannot represent {label} in all three splits: {counts}")
    return assigned


def build_split(dataset: Path, seed: int = 42, threshold: int = 4) -> dict:
    """Read and verify the prepared dataset, then return split assignments."""
    dataset = Path(dataset)
    manifest_path = dataset / "manifest.json"
    source_hash = file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = sorted(manifest["images"], key=lambda record: record["path"])
    paths = [record["path"] for record in records]
    counts = dict(Counter(record["label"] for record in records))
    if (
        manifest["schema_version"] != 1
        or len(records) != manifest["image_count"]
        or len(set(paths)) != len(paths)
        or counts != manifest["class_counts"]
        or set(counts) != set(CLASS_MAP.values())
    ):
        raise ValueError("Inconsistent dataset manifest")
    hashes = {}
    for record in records:
        path = record["path"]
        folder, _ = validate_path(path)
        image_path = dataset / path
        if (
            record["label"] != CLASS_MAP[folder]
            or file_sha256(image_path) != record["sha256"]
        ):
            raise ValueError(f"Manifest or file integrity mismatch: {path}")
        hashes[path] = difference_hash(image_path)
    groups, candidates = group_images(records, hashes, threshold)
    labels = {r["path"]: r["label"] for r in records}
    assignments = allocate_groups(groups, labels, seed)
    group_by_path = {path: gid for gid, paths in groups.items() for path in paths}
    images = [
        {
            **record,
            "group_id": group_by_path[record["path"]],
            "split": assignments[group_by_path[record["path"]]],
        }
        for record in records
    ]
    split_counts = {
        s: dict(sorted(Counter(r["label"] for r in images if r["split"] == s).items()))
        for s in SPLITS
    }
    return {
        "schema_version": 1,
        "source_manifest_sha256": source_hash,
        "source_archive_sha256": manifest["archive_sha256"],
        "seed": seed,
        "target_ratios_percent": dict(zip(SPLITS, RATIOS, strict=True)),
        "near_duplicate_method": "dhash64_grayscale_lanczos",
        "near_duplicate_threshold": threshold,
        "near_duplicate_candidates": candidates,
        "non_singleton_groups": [
            members for members in groups.values() if len(members) > 1
        ],
        "image_count": len(images),
        "split_counts": split_counts,
        "images": images,
    }


def write_split(
    dataset: Path, output: Path, seed: int = 42, threshold: int = 4
) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    report = build_split(dataset, seed, threshold)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=int, default=4)
    args = parser.parse_args()
    report = write_split(args.dataset, args.output, args.seed, args.threshold)
    print(f"Images assigned: {report['image_count']}")
    print(f"Near-duplicate candidate pairs: {len(report['near_duplicate_candidates'])}")
    print(f"Non-singleton groups: {len(report['non_singleton_groups'])}")
    for split, counts in report["split_counts"].items():
        print(f"{split}: {sum(counts.values())} {counts}")
    print(f"Split manifest: {args.output}")


if __name__ == "__main__":
    main()
