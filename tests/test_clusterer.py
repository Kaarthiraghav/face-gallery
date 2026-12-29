import tempfile
from pathlib import Path
import numpy as np

from src.clusterer import cluster_faces
from src.db import init_db, insert_face, insert_image, db_session


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_dbscan_recovers_clusters_and_outlier():
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test_gallery.db"
        init_db(db_path)

        # Create 3 distinct "people" (base vectors) with 3 noisy photos each
        img_idx = 0
        for person_idx in range(3):
            base = _unit(rng.normal(size=512))
            for shot_idx in range(3):
                emb = _unit(base + rng.normal(scale=0.02, size=512))
                img_id = insert_image(
                    f"fake_{img_idx}.jpg", f"hash_{img_idx}", 1000, 1000, db_path=db_path
                )
                insert_face(
                    image_id=img_id,
                    bbox=(10, 10, 110, 110),
                    det_score=0.90 + 0.01 * shot_idx,
                    embedding=emb,
                    crop_path=f"crop_{img_idx}.jpg",
                    db_path=db_path,
                )
                img_idx += 1

        # Add 1 completely unrelated outlier (single appearance)
        outlier_emb = _unit(rng.normal(size=512))
        img_id = insert_image("outlier.jpg", "hash_outlier", 1000, 1000, db_path=db_path)
        insert_face(
            image_id=img_id,
            bbox=(10, 10, 110, 110),
            det_score=0.95,
            embedding=outlier_emb,
            crop_path="crop_outlier.jpg",
            db_path=db_path,
        )

        stats = cluster_faces(eps=0.45, min_samples=2, db_path=db_path)
        assert stats["total_faces"] == 10, f"Expected 10, got {stats}"
        assert stats["num_persons"] == 3, f"Expected 3 clusters, got {stats}"
        assert stats["unknown_faces"] == 1, f"Expected 1 outlier, got {stats}"

        with db_session(db_path) as conn:
            persons = conn.execute(
                "SELECT person_id, name, cover_face_id FROM persons WHERE person_id >= 0 ORDER BY person_id"
            ).fetchall()
            assert len(persons) == 3
            assert all(p["cover_face_id"] is not None for p in persons)

        print("PASS:", stats)


if __name__ == "__main__":
    test_dbscan_recovers_clusters_and_outlier()