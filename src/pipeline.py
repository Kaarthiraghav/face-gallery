import hashlib
import sys
from pathlib import Path
from typing import Iterable

from src.clusterer import cluster_faces
from src.config import DB_PATH, DBSCAN_EPS, DBSCAN_MIN_SAMPLES
from src.db import create_album, image_exists_by_hash, init_db, insert_face, insert_image
from src.detector import extract_faces

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_images(
    image_paths: Iterable[Path],
    album_id: int | None = None,
    db_path: Path = DB_PATH,
    run_clustering: bool = True,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> dict:
    """Ingest a batch of image paths into the DB, skipping duplicates by sha256."""
    init_db(db_path)

    ingested_images = 0
    skipped_duplicates = 0
    faces_detected = 0

    for raw_path in image_paths:
        path = Path(raw_path).expanduser().resolve()
        if (
            not path.is_file()
            or path.name.startswith("._")
            or path.suffix.lower() not in SUPPORTED_EXTENSIONS
        ):
            continue

        file_hash = compute_sha256(path)
        if image_exists_by_hash(file_hash, db_path=db_path):
            skipped_duplicates += 1
            continue

        width, height, faces = extract_faces(path)
        image_id = insert_image(
            file_path=str(path),
            sha256=file_hash,
            width=width,
            height=height,
            album_id=album_id,
            db_path=db_path,
        )
        ingested_images += 1

        for face in faces:
            insert_face(
                image_id=image_id,
                bbox=face.bbox,
                det_score=face.det_score,
                embedding=face.embedding,
                crop_path=face.crop_path,
                db_path=db_path,
            )
            faces_detected += 1

    cluster_stats = None
    if run_clustering and (ingested_images > 0 or faces_detected > 0):
        cluster_stats = cluster_faces(
            eps=eps, min_samples=min_samples, db_path=db_path
        )

    return {
        "ingested_images": ingested_images,
        "skipped_duplicates": skipped_duplicates,
        "faces_detected": faces_detected,
        "clustering": cluster_stats,
    }


def ingest_directory(
    directory: str | Path,
    recursive: bool = True,
    db_path: Path = DB_PATH,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> dict:
    root = Path(directory).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Directory does not exist or is not a folder: {directory}")

    init_db(db_path)
    album_name = root.name or str(root)
    album_id = create_album(name=album_name, folder_path=str(root), db_path=db_path)

    candidates = root.rglob("*") if recursive else root.iterdir()
    paths = sorted(
        p
        for p in candidates
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )
    summary = ingest_images(
        paths,
        album_id=album_id,
        db_path=db_path,
        eps=eps,
        min_samples=min_samples,
    )
    return {
        **summary,
        "album_id": album_id,
        "album_name": album_name,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: uv run python -m src.pipeline <folder_path> [--no-recursive]")
    recursive_flag = "--no-recursive" not in sys.argv[2:]
    summary = ingest_directory(sys.argv[1], recursive=recursive_flag)
    print("Pipeline summary:", summary)