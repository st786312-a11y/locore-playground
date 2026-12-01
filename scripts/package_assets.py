"""Build standalone GitHub Release tar assets, each safely below 2 GiB."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

MAX_ARCHIVE_BYTES = 2_000_000_000


def files_under(root: Path, archive_root: str) -> list[tuple[Path, str]]:
    return [
        (path, (Path(archive_root) / path.relative_to(root)).as_posix())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def files_for_models(official: Path) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    roots = [
        (official / "checkpoints" / "dinov2_locore_base", "LongContextReranker/checkpoints/dinov2_locore_base"),
        (official / "longformer-base-5120", "LongContextReranker/longformer-base-5120"),
    ]
    for root, archive_root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Missing model directory: {root}")
        items.extend(files_under(root, archive_root))
    detector = official / "checkpoints" / "dinov2_detector.pt"
    if not detector.is_file():
        raise FileNotFoundError(f"Missing AMES detector weights: {detector}")
    items.append((detector, "LongContextReranker/checkpoints/dinov2_detector.pt"))
    return items


def write_tar_parts(items: list[tuple[Path, str]], prefix: str, out_dir: Path) -> list[Path]:
    parts: list[Path] = []
    group: list[tuple[Path, str]] = []
    estimated = 1024  # tar end markers and headers

    def flush() -> None:
        nonlocal group, estimated
        if not group:
            return
        target = out_dir / f"{prefix}-{len(parts) + 1:02d}.tar"
        with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as archive:
            for source, archive_name in group:
                archive.add(source, arcname=archive_name, recursive=False)
        actual = target.stat().st_size
        if actual >= 2 * 1024**3:
            target.unlink()
            raise RuntimeError(f"Archive exceeds GitHub's 2 GiB release-asset limit: {target}")
        parts.append(target)
        print(f"[asset-package] wrote {target.name}: {actual / 1024**3:.2f} GiB", flush=True)
        group = []
        estimated = 1024

    for source, archive_name in items:
        size = source.stat().st_size
        if size + 1024 > MAX_ARCHIVE_BYTES:
            raise RuntimeError(f"Single source file is too large for one release archive: {source}")
        if group and estimated + size + 1024 > MAX_ARCHIVE_BYTES:
            flush()
        group.append((source, archive_name))
        estimated += size + 1024
    flush()
    return parts


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("release-assets"))
    args = parser.parse_args()
    official = args.official_root.resolve()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {out_dir}")

    feature_root = official / "data" / "ames_reproduce_files"
    image_root = official / "data" / "datasets"
    cache_root = Path("torch-cache").resolve()
    for required in (feature_root, image_root, cache_root):
        if not required.is_dir():
            raise FileNotFoundError(f"Required asset directory not found: {required}")

    groups = [
        ("locore-assets-features", files_under(feature_root, "LongContextReranker/data/ames_reproduce_files")),
        ("locore-assets-images", files_under(image_root, "LongContextReranker/data/datasets")),
        ("locore-assets-models", files_for_models(official)),
        ("locore-assets-dinov2", files_under(cache_root, "torch-cache")),
    ]
    all_parts: list[Path] = []
    for prefix, items in groups:
        all_parts.extend(write_tar_parts(items, prefix, out_dir))

    manifest = out_dir / "SHA256SUMS.txt"
    with manifest.open("w", encoding="ascii", newline="\n") as handle:
        for part in all_parts:
            handle.write(f"{sha256(part)}  {part.name}\n")
    print(f"[asset-package] checksum manifest: {manifest}", flush=True)
    print(f"[asset-package] {len(all_parts)} tar assets ready", flush=True)


if __name__ == "__main__":
    main()
