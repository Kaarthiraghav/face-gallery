import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
import numpy as np

from src.config import DB_PATH, THUMBNAILS_DIR, UNKNOWN_PERSON_ID


@contextmanager
def db_session(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS albums (
                album_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT NOT NULL,
                folder_path TEXT NOT NULL,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP
            ) STRICT;

            CREATE TABLE IF NOT EXISTS images (
                image_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                album_id    INTEGER,
                file_path   TEXT NOT NULL,
                sha256      TEXT NOT NULL UNIQUE,
                width       INTEGER NOT NULL,
                height      INTEGER NOT NULL,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (album_id) REFERENCES albums (album_id) ON DELETE CASCADE
            ) STRICT;

            CREATE TABLE IF NOT EXISTS persons (
                person_id      INTEGER PRIMARY KEY,
                name           TEXT,
                cover_face_id  INTEGER
            ) STRICT;

            CREATE TABLE IF NOT EXISTS faces (
                face_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id   INTEGER NOT NULL,
                person_id  INTEGER NOT NULL DEFAULT -1,
                bbox_x1    REAL NOT NULL,
                bbox_y1    REAL NOT NULL,
                bbox_x2    REAL NOT NULL,
                bbox_y2    REAL NOT NULL,
                det_score  REAL NOT NULL,
                embedding  BLOB NOT NULL,
                crop_path  TEXT NOT NULL,
                FOREIGN KEY (image_id) REFERENCES images (image_id) ON DELETE CASCADE,
                FOREIGN KEY (person_id) REFERENCES persons (person_id)
            ) STRICT;
            """
        )

        # Safe migration for existing DBs created before albums existed
        image_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(images)").fetchall()
        }
        if "album_id" not in image_cols:
            conn.execute(
                "ALTER TABLE images ADD COLUMN album_id INTEGER REFERENCES albums(album_id) ON DELETE CASCADE"
            )

        # Attach any legacy rows with NULL album_id to a default "Imported" album
        orphan = conn.execute(
            "SELECT file_path FROM images WHERE album_id IS NULL LIMIT 1"
        ).fetchone()
        if orphan is not None:
            existing_imported = conn.execute(
                "SELECT album_id FROM albums WHERE name = 'Imported' ORDER BY album_id ASC LIMIT 1"
            ).fetchone()
            if existing_imported is not None:
                default_album_id = int(existing_imported["album_id"])
            else:
                fallback_folder = str(Path(orphan["file_path"]).parent)
                cur = conn.execute(
                    "INSERT INTO albums (name, folder_path) VALUES (?, ?)",
                    ("Imported", fallback_folder),
                )
                default_album_id = int(cur.lastrowid)
            conn.execute(
                "UPDATE images SET album_id = ? WHERE album_id IS NULL",
                (default_album_id,),
            )

        # Ensure the -1 ("Unknown / Single Appearance") bucket always exists
        conn.execute(
            "INSERT OR IGNORE INTO persons (person_id, name, cover_face_id) VALUES (?, ?, NULL)",
            (UNKNOWN_PERSON_ID, "Unknown"),
        )


def create_album(name: str, folder_path: str, db_path: Path = DB_PATH) -> int:
    with db_session(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO albums (name, folder_path) VALUES (?, ?)",
            (name, folder_path),
        )
        return int(cur.lastrowid)


def list_albums(db_path: Path = DB_PATH) -> list[dict]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                a.album_id,
                a.name,
                a.folder_path,
                a.created_at,
                COUNT(i.image_id) AS image_count,
                (
                    SELECT i2.image_id
                    FROM images i2
                    WHERE i2.album_id = a.album_id
                    ORDER BY i2.image_id ASC
                    LIMIT 1
                ) AS cover_image_id,
                (
                    SELECT i2.sha256
                    FROM images i2
                    WHERE i2.album_id = a.album_id
                    ORDER BY i2.image_id ASC
                    LIMIT 1
                ) AS cover_sha256
            FROM albums a
            LEFT JOIN images i ON a.album_id = i.album_id
            GROUP BY a.album_id
            ORDER BY a.created_at DESC, a.album_id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def rename_album(album_id: int, name: str, db_path: Path = DB_PATH) -> bool:
    with db_session(db_path) as conn:
        cur = conn.execute(
            "UPDATE albums SET name = ? WHERE album_id = ?", (name, album_id)
        )
        return cur.rowcount > 0


def delete_album(
    album_id: int,
    db_path: Path = DB_PATH,
    thumbnails_dir: Path = THUMBNAILS_DIR,
) -> tuple[bool, int]:
    """
    Delete an album from SQLite (cascading to its images & faces) and unlink
    only orphaned thumbnail files located inside thumbnails_dir.
    Never touches or deletes original photo files on disk.
    Returns (found_and_deleted, deleted_thumbnail_count).
    """
    with db_session(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM albums WHERE album_id = ?", (album_id,)
        ).fetchone()
        if exists is None:
            return False, 0

        crop_rows = conn.execute(
            """
            SELECT f.crop_path
            FROM faces f
            JOIN images i ON f.image_id = i.image_id
            WHERE i.album_id = ?
            """,
            (album_id,),
        ).fetchall()
        crop_paths = [r["crop_path"] for r in crop_rows if r["crop_path"]]

        conn.execute("DELETE FROM albums WHERE album_id = ?", (album_id,))

    deleted_thumbs = 0
    thumbs_root = thumbnails_dir.resolve()
    for raw_crop in crop_paths:
        crop_file = Path(raw_crop).resolve()
        if crop_file.is_relative_to(thumbs_root) and crop_file.is_file():
            crop_file.unlink(missing_ok=True)
            deleted_thumbs += 1

    return True, deleted_thumbs


def embedding_to_blob(embedding: np.ndarray) -> bytes:
    return np.asarray(embedding, dtype=np.float32).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


def image_exists_by_hash(sha256: str, db_path: Path = DB_PATH) -> bool:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM images WHERE sha256 = ?", (sha256,)
        ).fetchone()
        return row is not None


def insert_image(
    file_path: str,
    sha256: str,
    width: int,
    height: int,
    album_id: int | None = None,
    db_path: Path = DB_PATH,
) -> int:
    with db_session(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO images (album_id, file_path, sha256, width, height) VALUES (?, ?, ?, ?, ?)",
            (album_id, file_path, sha256, width, height),
        )
        return int(cur.lastrowid)


def insert_face(
    image_id: int,
    bbox: tuple[float, float, float, float],
    det_score: float,
    embedding: np.ndarray,
    crop_path: str,
    person_id: int = UNKNOWN_PERSON_ID,
    db_path: Path = DB_PATH,
) -> int:
    x1, y1, x2, y2 = bbox
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO faces (
                image_id, person_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                det_score, embedding, crop_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_id,
                person_id,
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                float(det_score),
                embedding_to_blob(embedding),
                crop_path,
            ),
        )
        return int(cur.lastrowid)


def fetch_all_embeddings(
    db_path: Path = DB_PATH,
) -> tuple[list[int], list[float], np.ndarray]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT face_id, det_score, embedding FROM faces ORDER BY face_id ASC"
        ).fetchall()
    if not rows:
        return [], [], np.empty((0, 512), dtype=np.float32)

    face_ids = [int(r["face_id"]) for r in rows]
    det_scores = [float(r["det_score"]) for r in rows]
    embeddings = np.vstack([blob_to_embedding(r["embedding"]) for r in rows])
    return face_ids, det_scores, embeddings


def get_image_by_id(image_id: int, db_path: Path = DB_PATH) -> dict | None:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT image_id, file_path, width, height FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_images_for_person(
    person_id: int,
    album_id: int | None = None,
    db_path: Path = DB_PATH,
) -> list[dict]:
    with db_session(db_path) as conn:
        if album_id is not None:
            rows = conn.execute(
                """
                SELECT DISTINCT i.image_id, i.album_id, i.file_path, i.sha256, i.width, i.height
                FROM images i
                JOIN faces f ON i.image_id = f.image_id
                WHERE f.person_id = ? AND i.album_id = ?
                ORDER BY i.created_at DESC
                """,
                (person_id, album_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT DISTINCT i.image_id, i.album_id, i.file_path, i.sha256, i.width, i.height
                FROM images i
                JOIN faces f ON i.image_id = f.image_id
                WHERE f.person_id = ?
                ORDER BY i.created_at DESC
                """,
                (person_id,),
            ).fetchall()
        return [dict(r) for r in rows]