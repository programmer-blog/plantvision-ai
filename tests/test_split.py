import json
from zipfile import ZipFile

import pytest
from PIL import Image

from ml.datasets.prepare import CLASS_MAP, prepare_dataset
from ml.datasets.split import (
    SPLITS,
    allocate_groups,
    build_split,
    difference_hash,
    group_images,
    write_split,
)


def record(path, label="healthy", digest=None):
    return {
        "path": path,
        "label": label,
        "sha256": digest or path,
        "pixel_sha256": digest or path,
    }


def test_exact_duplicate_grouping():
    records = [record("a", digest="same"), record("b", digest="same")]
    groups, candidates = group_images(records, {"a": 0, "b": 2**64 - 1}, 4)
    assert list(groups.values()) == [["a", "b"]]
    assert candidates == []


def test_transitive_near_duplicate_grouping():
    records = [record(p) for p in "abc"]
    groups, candidates = group_images(records, {"a": 0, "b": 15, "c": 255}, 4)
    assert list(groups.values()) == [["a", "b", "c"]]
    assert len(candidates) == 2


def test_cross_label_conflict():
    with pytest.raises(ValueError, match="Cross-label"):
        group_images([record("a"), record("b", "early_blight")], {"a": 0, "b": 1}, 4)


def test_group_allocation_and_reproducibility():
    groups = {str(i): [str(i)] for i in range(1, 21)}
    groups["1"].append("related")
    labels = dict.fromkeys(
        [p for members in groups.values() for p in members], "healthy"
    )
    first = allocate_groups(groups, labels, 42)
    assert first == allocate_groups(dict(reversed(list(groups.items()))), labels, 42)
    assert set(first.values()) == set(SPLITS)
    assert set(first) == set(groups)
    assert sum(len(groups[g]) for g in first if first[g] == "train") == 15


def test_insufficient_groups():
    with pytest.raises(ValueError, match="Cannot represent"):
        allocate_groups({"a": ["a", "b"]}, {"a": "healthy", "b": "healthy"}, 42)


def test_dhash_identical(tmp_path):
    path = tmp_path / "leaf.jpg"
    Image.new("RGB", (256, 256), (10, 20, 30)).save(path)
    assert difference_hash(path) == 0


@pytest.fixture
def dataset(tmp_path):
    # Synthetic distinct patterns; threshold=0 below makes these fixture checks stable.
    import io
    import random

    rng = random.Random(7)
    archive = tmp_path / "raw.zip"
    with ZipFile(archive, "w") as z:
        for folder in CLASS_MAP:
            for i in range(10):
                image = Image.frombytes(
                    "RGB", (32, 32), rng.randbytes(32 * 32 * 3)
                ).resize((256, 256))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG")
                z.writestr(f"{folder}/{i}.jpg", buffer.getvalue())
    output = tmp_path / "prepared"
    prepare_dataset(archive, output)
    return output


def test_manifest_end_to_end(dataset):
    first = build_split(dataset, seed=42, threshold=0)
    assert first == build_split(dataset, seed=42, threshold=0)
    assert first["image_count"] == 30
    assert len({r["path"] for r in first["images"]}) == 30
    assert all(
        set(counts) == set(CLASS_MAP.values())
        for counts in first["split_counts"].values()
    )
    group_splits = {}
    for row in first["images"]:
        assert group_splits.setdefault(row["group_id"], row["split"]) == row["split"]
    output = dataset / "splits.json"
    assert write_split(dataset, output, threshold=0) == first
    assert json.loads(output.read_text()) == first
    with pytest.raises(FileExistsError):
        write_split(dataset, output, threshold=0)


def test_reject_modified_image(dataset):
    path = next(dataset.rglob("*.jpg"))
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="integrity mismatch"):
        build_split(dataset)
