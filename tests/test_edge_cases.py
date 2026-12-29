import tempfile
from pathlib import Path
import numpy as np

from src.clusterer import cluster_faces
from src.db import db_session, get_images_for_person, init_db, insert_face, insert_image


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


if __name__ == "__main__":
    test_group_photo_appears_under_multiple_persons()
    test_duplicate_hash_rejected()