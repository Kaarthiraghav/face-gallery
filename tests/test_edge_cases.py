import sqlite3
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi import HTTPException
from PIL import Image

from src.api import ScanRequest, get_image_file, pick_folder, scan_folder
from src.clusterer import cluster_faces
from src.config import DATA_DIR
from src.db import (
    db_session,
    delete_album,
    get_images_for_person,
    init_db,
    insert_face,
    insert_image,
    list_albums,
    rename_album,
)
from src.detector import DetectedFace
from src.pipeline import ingest_directory


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_group_photo_appears_under_multiple_persons():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "edge.db"
        init_db(db_path)

        p0 = _unit(rng.normal(size=512))
        p1 = _unit(rng.normal(size=512))

        # Two solo photos so DBSCAN forms 2 clusters (min_samples=2)
        solo0 = insert_image("solo0.jpg", "h0", 800, 800, db_path=db_path)
        insert_face(solo0, (0, 0, 100, 100), 0.95, p0, "c0.jpg", db_path=db_path)

        solo1 = insert_image("solo1.jpg", "h1", 800, 800, db_path=db_path)
        insert_face(solo1, (0, 0, 100, 100), 0.95, p1, "c1.jpg", db_path=db_path)

        # One group photo containing BOTH p0 and p1
        grp = insert_image("group.jpg", "hgrp", 1600, 900, db_path=db_path)
        insert_face(grp, (0, 0, 100, 100), 0.94, _unit(p0 + rng.normal(scale=0.01, size=512)), "c2.jpg", db_path=db_path)
        insert_face(grp, (200, 0, 300, 100), 0.94, _unit(p1 + rng.normal(scale=0.01, size=512)), "c3.jpg", db_path=db_path)

        stats = cluster_faces(eps=0.45, min_samples=2, db_path=db_path)
        assert stats["num_persons"] == 2, f"Expected 2 persons, got {stats}"

        with db_session(db_path) as conn:
            pids = [r["person_id"] for r in conn.execute("SELECT person_id FROM persons WHERE person_id >= 0").fetchall()]

        for pid in pids:
            imgs = get_images_for_person(pid, db_path=db_path)
            filenames = {Path(i["file_path"]).name for i in imgs}
            assert "group.jpg" in filenames, f"group.jpg missing for person {pid}: {filenames}"

        print("PASS: group photo linked to all detected persons")


def test_duplicate_hash_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "dup.db"
        init_db(db_path)

        insert_image("a.jpg", "same_hash", 100, 100, db_path=db_path)
        try:
            insert_image("b.jpg", "same_hash", 100, 100, db_path=db_path)
            raise AssertionError("Expected duplicate sha256 to raise IntegrityError")
        except Exception as e:
            assert "UNIQUE" in str(e).upper() or "unique" in str(e).lower()

        print("PASS: duplicate sha256 rejected by DB constraint")


def test_recursive_ingest_directory_without_copying():
    with tempfile.TemporaryDirectory() as tmp_db_dir, tempfile.TemporaryDirectory() as shoot_tmp:
        db_path = Path(tmp_db_dir) / "recursive.db"
        shoot_dir = Path(shoot_tmp)

        nested_a = shoot_dir / "day1"
        nested_b = shoot_dir / "day1" / "portraits"
        nested_b.mkdir(parents=True)

        img_top = shoot_dir / "top.jpg"
        img_sub = nested_a / "sub.jpg"
        img_deep = nested_b / "deep.png"
        for path, color in (
            (img_top, (255, 0, 0)),
            (img_sub, (0, 255, 0)),
            (img_deep, (0, 0, 255)),
        ):
            Image.new("RGB", (64, 64), color=color).save(path)

        # Non-image and macOS AppleDouble files should be ignored
        (nested_a / "notes.txt").write_text("ignore me", encoding="utf-8")
        (nested_a / "._hidden.jpg").write_bytes(b"not a real jpeg")

        data_entries_before = {p.relative_to(DATA_DIR) for p in DATA_DIR.rglob("*")}

        with patch("src.pipeline.extract_faces", return_value=(64, 64, [])):
            summary = ingest_directory(shoot_dir, recursive=True, db_path=db_path)

            assert summary["ingested_images"] == 3, f"Expected 3 ingested, got {summary}"
            assert summary["skipped_duplicates"] == 0

            # Re-scanning the same folder skips all 3 by sha256
            rescan = ingest_directory(shoot_dir, recursive=True, db_path=db_path)
            assert rescan["ingested_images"] == 0
            assert rescan["skipped_duplicates"] == 3

            # Non-recursive scan on a fresh DB only sees the top-level image
            nonrec_db = Path(tmp_db_dir) / "nonrec.db"
            nonrec_summary = ingest_directory(shoot_dir, recursive=False, db_path=nonrec_db)
            assert nonrec_summary["ingested_images"] == 1, f"Expected 1 top-level, got {nonrec_summary}"

        with db_session(db_path) as conn:
            stored_paths = {
                r["file_path"]
                for r in conn.execute("SELECT file_path FROM images").fetchall()
            }

        expected_paths = {
            str(img_top.resolve()),
            str(img_sub.resolve()),
            str(img_deep.resolve()),
        }
        assert stored_paths == expected_paths, f"Mismatch: {stored_paths} != {expected_paths}"

        data_entries_after = {p.relative_to(DATA_DIR) for p in DATA_DIR.rglob("*")}
        assert data_entries_after == data_entries_before, "Original images must not be copied into data/"

        # Verify API validation & file serving by image_id
        try:
            scan_folder(ScanRequest(folder_path=str(shoot_dir / "does_not_exist"), recursive=True))
            raise AssertionError("Expected 400 for nonexistent folder")
        except HTTPException as exc:
            assert exc.status_code == 400

        with db_session(db_path) as conn:
            sample_row = conn.execute("SELECT image_id, file_path FROM images LIMIT 1").fetchone()
            sample_id = int(sample_row["image_id"])
            sample_path = sample_row["file_path"]

        with patch("src.api.get_image_by_id", return_value={"image_id": sample_id, "file_path": sample_path}):
            resp = get_image_file(sample_id)
            assert Path(resp.path) == Path(sample_path)

        with patch("src.api.get_image_by_id", return_value=None):
            try:
                get_image_file(999999)
                raise AssertionError("Expected 404 for unknown image_id")
            except HTTPException as exc:
                assert exc.status_code == 404

        with patch("src.api.get_image_by_id", return_value={"image_id": 1, "file_path": str(shoot_dir / "deleted.jpg")}):
            try:
                get_image_file(1)
                raise AssertionError("Expected 404 for missing file on disk")
            except HTTPException as exc:
                assert exc.status_code == 404

        print("PASS: recursive folder scan stores original paths without copying files")


def test_pick_folder_handles_selection_and_cancel():
    selected = subprocess.CompletedProcess(
        args=["osascript"],
        returncode=0,
        stdout="/Volumes/Black Hole/my-shoot/\n",
        stderr="",
    )
    with patch("src.api.subprocess.run", return_value=selected):
        result = pick_folder()
        assert result == {"folder_path": "/Volumes/Black Hole/my-shoot", "cancelled": False}, result

    cancelled = subprocess.CompletedProcess(
        args=["osascript"],
        returncode=1,
        stdout="",
        stderr="execution error: User canceled. (-128)\n",
    )
    with patch("src.api.subprocess.run", return_value=cancelled):
        result = pick_folder()
        assert result == {"folder_path": None, "cancelled": True}, result

    print("PASS: pick_folder handles selection and cancel cleanly")


def test_album_create_rename_and_cascade_delete():
    rng = np.random.default_rng(123)
    with (
        tempfile.TemporaryDirectory() as tmp_db_dir,
        tempfile.TemporaryDirectory() as tmp_thumbs_dir,
        tempfile.TemporaryDirectory() as parent_tmp,
    ):
        db_path = Path(tmp_db_dir) / "albums.db"
        thumbs_dir = Path(tmp_thumbs_dir)
        shoot_dir = Path(parent_tmp) / "Beach Shoot 2026"
        shoot_dir.mkdir()

        img_a = shoot_dir / "a.jpg"
        img_b = shoot_dir / "b.jpg"
        Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_a)
        Image.new("RGB", (64, 64), color=(40, 50, 60)).save(img_b)

        thumb_a = thumbs_dir / "thumb_a.jpg"
        thumb_b = thumbs_dir / "thumb_b.jpg"
        thumb_a.write_bytes(b"fake-jpg-a")
        thumb_b.write_bytes(b"fake-jpg-b")

        base_emb = _unit(rng.normal(size=512))
        fake_faces_by_name = {
            "a.jpg": [DetectedFace((0, 0, 50, 50), 0.95, base_emb, str(thumb_a))],
            "b.jpg": [DetectedFace((0, 0, 50, 50), 0.94, _unit(base_emb + rng.normal(scale=0.01, size=512)), str(thumb_b))],
        }

        def fake_extract(path):
            return 64, 64, fake_faces_by_name[Path(path).name]

        with patch("src.pipeline.extract_faces", side_effect=fake_extract):
            summary = ingest_directory(shoot_dir, recursive=True, db_path=db_path)

        album_id = summary["album_id"]
        assert summary["album_name"] == "Beach Shoot 2026"
        assert summary["ingested_images"] == 2
        assert summary["faces_detected"] == 2

        albums = list_albums(db_path=db_path)
        assert len(albums) == 1
        assert albums[0]["album_id"] == album_id
        assert albums[0]["name"] == "Beach Shoot 2026"
        assert albums[0]["folder_path"] == str(shoot_dir.resolve())
        assert albums[0]["image_count"] == 2

        # Rename album
        assert rename_album(album_id, "Goa Trip", db_path=db_path) is True
        albums_after_rename = list_albums(db_path=db_path)
        assert albums_after_rename[0]["name"] == "Goa Trip"

        # Delete album: must cascade to images & faces, unlink thumbnails, keep original photos
        deleted, deleted_thumbs = delete_album(
            album_id, db_path=db_path, thumbnails_dir=thumbs_dir
        )
        assert deleted is True
        assert deleted_thumbs == 2
        assert not thumb_a.exists() and not thumb_b.exists()

        # Re-cluster after deletion clears stale persons
        stats = cluster_faces(db_path=db_path)
        assert stats == {"total_faces": 0, "num_persons": 0, "unknown_faces": 0}

        with db_session(db_path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM persons WHERE person_id >= 0").fetchone()[0] == 0

        # Original files on disk must NEVER be deleted
        assert img_a.is_file() and img_b.is_file(), "Original images on disk must remain intact!"

        print("PASS: album create, rename, and safe cascade delete verified")


def test_legacy_db_migrates_to_imported_album():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "legacy.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE images (
                image_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path   TEXT NOT NULL,
                sha256      TEXT NOT NULL UNIQUE,
                width       INTEGER NOT NULL,
                height      INTEGER NOT NULL,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP
            ) STRICT;
            INSERT INTO images (file_path, sha256, width, height)
            VALUES ('/tmp/old_shoot/img1.jpg', 'legacyhash1', 800, 600);
            """
        )
        conn.commit()
        conn.close()

        init_db(db_path)
        albums = list_albums(db_path=db_path)
        assert len(albums) == 1
        assert albums[0]["name"] == "Imported"
        assert albums[0]["image_count"] == 1

        print("PASS: legacy DB migrated cleanly into Imported album")


if __name__ == "__main__":
    test_group_photo_appears_under_multiple_persons()
    test_duplicate_hash_rejected()
    test_recursive_ingest_directory_without_copying()
    test_pick_folder_handles_selection_and_cancel()
    test_album_create_rename_and_cascade_delete()
    test_legacy_db_migrates_to_imported_album()