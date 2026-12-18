"""Validate and inventory the original potato dataset without altering it."""

import argparse
import hashlib
import io
import json
import re
import stat
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

CLASS_MAP = {
    "Potato___Early_blight": "early_blight",
    "Potato___Late_blight": "late_blight",
    "Potato___healthy": "healthy",
}
MAX_IMAGE_BYTES = 5 * 1024**2
MAX_ARCHIVE_BYTES = 512 * 1024**2
MAX_ENTRIES = 10_000
WINDOWS_RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$", re.IGNORECASE)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_path(name: str) -> tuple[str, str]:
    """Accept only known class folders and safe, flat JPEG filenames."""
    parts = name.split("/")
    if len(parts) != 2 or parts[0] not in CLASS_MAP:
        raise ValueError(f"Unexpected archive path: {name!r}")
    folder, filename = parts
    if (
        not re.fullmatch(r"[A-Za-z0-9_ .()\-]+", filename)
        or filename.endswith((".", " "))
        or WINDOWS_RESERVED.fullmatch(filename.split(".")[0].rstrip())
        or Path(filename).suffix.lower() not in {".jpg", ".jpeg"}
    ):
        raise ValueError(f"Unsafe or unsupported filename: {name!r}")
    return folder, filename


def inspect_image(data: bytes) -> str:
    """Validate the actual image, then hash its decoded RGB pixels."""
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "JPEG" or image.size != (256, 256) or image.mode != "RGB":
            raise ValueError("Expected a 256x256 RGB JPEG")
        image.load()
        return sha256(image.tobytes())


def duplicate_groups(records: list[dict], field: str) -> list[list[str]]:
    groups = defaultdict(list)
    for record in records:
        groups[record[field]].append(record["path"])
    return [paths for paths in groups.values() if len(paths) > 1]


def prepare_dataset(archive: Path, output: Path) -> dict:
    """Write validated images and a manifest atomically to a new directory."""
    archive, output = Path(archive), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Archive exceeds size limit")
    archive_hash = file_sha256(archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    seen_paths = set()

    with (
        ZipFile(archive) as source,
        tempfile.TemporaryDirectory(
            prefix=".potato-stage-", dir=output.parent
        ) as stage_dir,
    ):
        stage = Path(stage_dir) / "dataset"
        stage.mkdir()
        entries = source.infolist()
        if (
            len(entries) > MAX_ENTRIES
            or sum(i.file_size for i in entries) > MAX_ARCHIVE_BYTES
        ):
            raise ValueError("Archive exceeds extraction limits")

        for entry in sorted(entries, key=lambda item: item.filename):
            name = entry.orig_filename
            if entry.is_dir():
                if name not in {f"{folder}/" for folder in CLASS_MAP}:
                    raise ValueError(f"Unexpected directory: {name!r}")
                continue
            folder, filename = validate_path(name)
            if stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ValueError(f"Non-regular archive entry: {name!r}")
            if name.casefold() in seen_paths:
                raise ValueError(f"Duplicate archive path: {name!r}")
            seen_paths.add(name.casefold())
            if not 0 < entry.file_size <= MAX_IMAGE_BYTES:
                raise ValueError(f"Invalid image size: {name!r}")
            with source.open(entry) as stream:
                data = stream.read(MAX_IMAGE_BYTES + 1)
            if len(data) != entry.file_size:
                raise ValueError(f"Invalid archive entry length: {name!r}")
            pixel_hash = inspect_image(data)
            target = stage / folder / filename
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
            records.append(
                {
                    "path": name,
                    "label": CLASS_MAP[folder],
                    "sha256": sha256(data),
                    "pixel_sha256": pixel_hash,
                    "width": 256,
                    "height": 256,
                }
            )

        counts = dict(sorted(Counter(r["label"] for r in records).items()))
        if set(counts) != set(CLASS_MAP.values()):
            raise ValueError("Dataset must contain all three potato classes")
        manifest = {
            "schema_version": 1,
            "archive_sha256": archive_hash,
            "image_count": len(records),
            "class_counts": counts,
            "exact_file_duplicate_groups": duplicate_groups(records, "sha256"),
            "exact_pixel_duplicate_groups": duplicate_groups(records, "pixel_sha256"),
            "images": records,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare_dataset(args.archive, args.output)
    print(f"Validated images: {manifest['image_count']}")
    for label, count in manifest["class_counts"].items():
        print(f"  {label}: {count}")
    print(
        f"Exact file duplicate groups: {len(manifest['exact_file_duplicate_groups'])}"
    )
    print(
        f"Exact pixel duplicate groups: {len(manifest['exact_pixel_duplicate_groups'])}"
    )
    print(f"Manifest: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
