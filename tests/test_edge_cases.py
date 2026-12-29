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
from src.db import db_session, get_images_for_person, init_db, insert_face, insert_image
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


if __name__ == "__main__":
    test_group_photo_appears_under_multiple_persons()
    test_duplicate_hash_rejected()
    test_recursive_ingest_directory_without_copying()
    test_pick_folder_handles_selection_and_cancel()