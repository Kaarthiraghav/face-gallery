from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

from src.config import DB_PATH, DBSCAN_EPS, DBSCAN_MIN_SAMPLES, UNKNOWN_PERSON_ID
from src.db import db_session, fetch_all_embeddings


def _pick_cover_face_id(
    face_ids: list[int],
    det_scores: list[float],
    embeddings: np.ndarray,
) -> int:
    """Select the most representative, sharp face in a cluster as its avatar."""
    if len(face_ids) == 1:
        return face_ids[0]

    # Compute L2-normalized centroid of the cluster
    centroid = embeddings.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0.0:
        centroid = centroid / norm

    # Cosine similarity to centroid (since all vectors are L2-normalized)
    similarities = embeddings @ centroid

    # Combine centrality (70%) and detection confidence (30%)
    best_idx = int(np.argmax(0.7 * similarities + 0.3 * np.asarray(det_scores)))
    return face_ids[best_idx]


def cluster_faces(
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
    db_path: Path = DB_PATH,
) -> dict[str, int]:
    """
    Cluster all face embeddings in the DB using DBSCAN (cosine distance).
    Updates `persons` and `faces.person_id` in a single transaction.
    """
    face_ids, det_scores, embeddings = fetch_all_embeddings(db_path=db_path)
    if len(face_ids) == 0:
        with db_session(db_path) as conn:
            conn.execute("DELETE FROM persons WHERE person_id != ?", (UNKNOWN_PERSON_ID,))
        return {"total_faces": 0, "num_persons": 0, "unknown_faces": 0}

    # Run DBSCAN on normalized 512D embeddings
    model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    labels = model.fit_predict(embeddings)

    # Group indices by cluster label
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        groups[int(label)].append(idx)

    with db_session(db_path) as conn:
        # Reset faces to -1 first so we can safely rebuild persons table
        conn.execute("UPDATE faces SET person_id = ?", (UNKNOWN_PERSON_ID,))
        conn.execute("DELETE FROM persons WHERE person_id != ?", (UNKNOWN_PERSON_ID,))

        # Insert each real cluster (label >= 0) with a computed cover avatar
        for label, indices in sorted(groups.items()):
            if label == UNKNOWN_PERSON_ID:
                continue

            cluster_face_ids = [face_ids[i] for i in indices]
            cluster_scores = [det_scores[i] for i in indices]
            cluster_embs = embeddings[indices]

            cover_face_id = _pick_cover_face_id(
                cluster_face_ids, cluster_scores, cluster_embs
            )

            conn.execute(
                "INSERT INTO persons (person_id, name, cover_face_id) VALUES (?, ?, ?)",
                (label, f"Person {label}", cover_face_id),
            )
            conn.executemany(
                "UPDATE faces SET person_id = ? WHERE face_id = ?",
                [(label, fid) for fid in cluster_face_ids],
            )

    num_persons = sum(1 for k in groups if k != UNKNOWN_PERSON_ID)
    unknown_faces = len(groups.get(UNKNOWN_PERSON_ID, []))
    return {
        "total_faces": len(face_ids),
        "num_persons": num_persons,
        "unknown_faces": unknown_faces,
    }