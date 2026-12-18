import io
import json
from zipfile import ZipFile

import pytest
from PIL import Image, UnidentifiedImageError

from ml.datasets.prepare import CLASS_MAP, prepare_dataset


def jpeg(color=(10, 20, 30), size=(256, 256)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def make_archive(path, extras=(), same_pixels=False):
    with ZipFile(path, "w") as archive:
        for i, folder in enumerate(CLASS_MAP):
            archive.writestr(
                f"{folder}/leaf.jpg", jpeg((10 if same_pixels else i * 70, 20, 30))
            )
        for name, data in extras:
            archive.writestr(name, data)
    return path


def test_prepare_and_reproducibility(tmp_path):
    archive = make_archive(tmp_path / "raw.zip")
    first = prepare_dataset(archive, tmp_path / "first")
    second = prepare_dataset(archive, tmp_path / "second")
    assert first == second
    assert first["image_count"] == 3
    assert first["class_counts"] == dict.fromkeys(CLASS_MAP.values(), 1)
    assert first["exact_file_duplicate_groups"] == []
    assert first["exact_pixel_duplicate_groups"] == []
    assert json.loads((tmp_path / "first/manifest.json").read_text()) == first
    assert all(
        (tmp_path / "first" / record["path"]).is_file() for record in first["images"]
    )


@pytest.mark.parametrize(
    "name",
    [
        "../escape.jpg",
        "/outside.jpg",
        "Potato___healthy/../bad.jpg",
        "Potato___healthy/CON.jpg",
        "Potato___healthy/a:b.jpg",
        "other/leaf.jpg",
    ],
)
def test_reject_unsafe_paths(tmp_path, name):
    archive = make_archive(tmp_path / "raw.zip", [(name, jpeg())])
    with pytest.raises(ValueError):
        prepare_dataset(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reject_corrupt_image(tmp_path):
    archive = make_archive(
        tmp_path / "raw.zip", [("Potato___healthy/bad.jpg", b"not an image")]
    )
    with pytest.raises(UnidentifiedImageError):
        prepare_dataset(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reject_wrong_dimensions(tmp_path):
    archive = make_archive(
        tmp_path / "raw.zip", [("Potato___healthy/small.jpg", jpeg(size=(20, 20)))]
    )
    with pytest.raises(ValueError, match="256x256"):
        prepare_dataset(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_report_duplicates(tmp_path):
    archive = make_archive(tmp_path / "raw.zip", same_pixels=True)
    result = prepare_dataset(archive, tmp_path / "out")
    assert len(result["exact_file_duplicate_groups"][0]) == 3
    assert len(result["exact_pixel_duplicate_groups"][0]) == 3


def test_refuse_overwrite(tmp_path):
    archive = make_archive(tmp_path / "raw.zip")
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare_dataset(archive, output)
