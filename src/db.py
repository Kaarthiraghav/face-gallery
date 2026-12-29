import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
import numpy as np

from src.config import DB_PATH, UNKNOWN_PERSON_ID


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
            CREATE TABLE IF NOT EXISTS images (
                image_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path   TEXT NOT NULL,
                sha256      TEXT NOT NULL UNIQUE,
                width       INTEGER NOT NULL,
                height      INTEGER NOT NULL,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP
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
        # Ensure the -1 ("Unknown / Single Appearance") bucket always exists
        conn.execute(
            "INSERT OR IGNORE INTO persons (person_id, name, cover_face_id) VALUES (?, ?, NULL)",
            (UNKNOWN_PERSON_ID, "Unknown"),
        )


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
    file_path: str, sha256: str, width: int, height: int, db_path: Path = DB_PATH
) -> int:
    with db_session(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO images (file_path, sha256, width, height) VALUES (?, ?, ?, ?)",
            (file_path, sha256, width, height),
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


def get_images_for_person(person_id: int, db_path: Path = DB_PATH) -> list[dict]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT i.image_id, i.file_path, i.sha256, i.width, i.height
            FROM images i
            JOIN faces f ON i.image_id = f.image_id
            WHERE f.person_id = ?
            ORDER BY i.created_at DESC
            """,
            (person_id,),
        ).fetchall()
        return [dict(r) for r in rows]