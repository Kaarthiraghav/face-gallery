"""Read-only diagnostic script to audit face clusters in data/gallery.db.

Run with:
    uv run python -m scripts.audit_clusters
"""

from __future__ import annotations

import html
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
from sklearn.cluster import DBSCAN

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "gallery.db"
REPORT_PATH = DATA_DIR / "cluster_audit.html"

UNKNOWN_PERSON_ID = -1
CURRENT_EPS = 0.45
MIN_SAMPLES = 2
EPS_SWEEP_VALUES = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
ALERT_DISTANCE_THRESHOLD = 0.60


@dataclass(frozen=True)
class FaceRecord:
    face_id: int
    image_id: int
    image_filename: str
    person_id: int
    person_name: str
    det_score: float
    crop_filename: str
    embedding: np.ndarray  # L2-normalized float32 (512,)
    is_cover: bool


@dataclass(frozen=True)
class ClusterSummary:
    person_id: int
    name: str
    face_count: int
    unique_image_count: int
    avg_cos_sim: float
    min_cos_sim: float
    centroid: np.ndarray
    cover_crop_filename: str | None


@dataclass(frozen=True)
class PotentialSplit:
    person_a: int
    name_a: str
    person_b: int
    name_b: str
    cosine_distance: float
    cosine_similarity: float


@dataclass(frozen=True)
class PotentialMissedMatch:
    face: FaceRecord
    closest_person_id: int
    closest_person_name: str
    cosine_distance: float
    cosine_similarity: float


@dataclass(frozen=True)
class EpsSweepRow:
    eps: float
    num_persons: int
    unknown_faces: int
    cluster_sizes: list[int]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        return (vec / norm).astype(np.float32)
    return vec.astype(np.float32)


def _compute_centroid(embeddings: np.ndarray) -> np.ndarray:
    mean_vec = embeddings.mean(axis=0)
    return _l2_normalize(mean_vec)


def _open_readonly_db(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at {db_path}")
    uri = f"file:{quote(db_path.resolve().as_posix(), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def load_data(db_path: Path) -> tuple[list[FaceRecord], dict[int, tuple[str, int | None]], int]:
    """Load faces, persons, and total image count in strict read-only mode."""
    conn = _open_readonly_db(db_path)
    try:
        total_images = int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])

        person_rows = conn.execute(
            "SELECT person_id, name, cover_face_id FROM persons ORDER BY person_id ASC"
        ).fetchall()
        persons: dict[int, tuple[str, int | None]] = {}
        for row in person_rows:
            pid = int(row["person_id"])
            name = row["name"] or (f"Unknown" if pid == UNKNOWN_PERSON_ID else f"Person {pid}")
            cover_id = int(row["cover_face_id"]) if row["cover_face_id"] is not None else None
            persons[pid] = (name, cover_id)

        face_rows = conn.execute(
            """
            SELECT
                f.face_id,
                f.image_id,
                i.file_path,
                f.person_id,
                p.name AS person_name,
                p.cover_face_id,
                f.det_score,
                f.crop_path,
                f.embedding
            FROM faces f
            JOIN images i ON f.image_id = i.image_id
            LEFT JOIN persons p ON f.person_id = p.person_id
            ORDER BY f.face_id ASC
            """
        ).fetchall()

        faces: list[FaceRecord] = []
        for row in face_rows:
            pid = int(row["person_id"])
            pname = row["person_name"] or (
                "Unknown" if pid == UNKNOWN_PERSON_ID else f"Person {pid}"
            )
            emb = _l2_normalize(np.frombuffer(row["embedding"], dtype=np.float32).copy())
            cover_face_id = row["cover_face_id"]
            face_id = int(row["face_id"])
            faces.append(
                FaceRecord(
                    face_id=face_id,
                    image_id=int(row["image_id"]),
                    image_filename=Path(row["file_path"]).name,
                    person_id=pid,
                    person_name=pname,
                    det_score=float(row["det_score"]),
                    crop_filename=Path(row["crop_path"]).name,
                    embedding=emb,
                    is_cover=(cover_face_id is not None and int(cover_face_id) == face_id),
                )
            )

        return faces, persons, total_images
    finally:
        conn.close()


def analyze_clusters(
    faces: list[FaceRecord],
    persons: dict[int, tuple[str, int | None]],
) -> tuple[
    list[ClusterSummary],
    dict[int, list[FaceRecord]],
    dict[int, float],
    list[PotentialSplit],
    list[PotentialMissedMatch],
    dict[int, tuple[int, str, float]],
]:
    grouped: dict[int, list[FaceRecord]] = defaultdict(list)
    for face in faces:
        grouped[face.person_id].append(face)

    # Sort real clusters ascending (0, 1, ...), then Unknown (-1) last
    ordered_pids = sorted(
        grouped.keys(), key=lambda pid: (1 if pid == UNKNOWN_PERSON_ID else 0, pid)
    )

    summaries: list[ClusterSummary] = []
    face_dist_to_centroid: dict[int, float] = {}
    real_centroids: dict[int, tuple[str, np.ndarray]] = {}

    for pid in ordered_pids:
        cluster_faces = grouped[pid]
        name = persons.get(pid, (cluster_faces[0].person_name, None))[0]
        embs = np.vstack([f.embedding for f in cluster_faces])
        centroid = _compute_centroid(embs)

        sims = np.clip(embs @ centroid, -1.0, 1.0)
        dists = 1.0 - sims
        for face, dist in zip(cluster_faces, dists):
            face_dist_to_centroid[face.face_id] = float(dist)

        cover_crop = next((f.crop_filename for f in cluster_faces if f.is_cover), None)
        if cover_crop is None and cluster_faces:
            best_idx = int(np.argmax(sims))
            cover_crop = cluster_faces[best_idx].crop_filename

        summaries.append(
            ClusterSummary(
                person_id=pid,
                name=name,
                face_count=len(cluster_faces),
                unique_image_count=len({f.image_id for f in cluster_faces}),
                avg_cos_sim=float(np.mean(sims)),
                min_cos_sim=float(np.min(sims)),
                centroid=centroid,
                cover_crop_filename=cover_crop,
            )
        )

        if pid >= 0:
            real_centroids[pid] = (name, centroid)

    # Check all pairs of real clusters (person_id >= 0) for potential splits
    real_pids = sorted(real_centroids.keys())
    potential_splits: list[PotentialSplit] = []
    for i in range(len(real_pids)):
        for j in range(i + 1, len(real_pids)):
            pid_a, pid_b = real_pids[i], real_pids[j]
            name_a, cent_a = real_centroids[pid_a]
            name_b, cent_b = real_centroids[pid_b]
            cos_sim = float(np.clip(cent_a @ cent_b, -1.0, 1.0))
            cos_dist = 1.0 - cos_sim
            if cos_dist < ALERT_DISTANCE_THRESHOLD:
                potential_splits.append(
                    PotentialSplit(
                        person_a=pid_a,
                        name_a=name_a,
                        person_b=pid_b,
                        name_b=name_b,
                        cosine_distance=cos_dist,
                        cosine_similarity=cos_sim,
                    )
                )
    potential_splits.sort(key=lambda item: item.cosine_distance)

    # Check Unknown (-1) faces against all real cluster centroids
    unknown_closest: dict[int, tuple[int, str, float]] = {}
    potential_missed: list[PotentialMissedMatch] = []
    if real_pids and UNKNOWN_PERSON_ID in grouped:
        centroid_matrix = np.vstack([real_centroids[pid][1] for pid in real_pids])
        for face in grouped[UNKNOWN_PERSON_ID]:
            sims = np.clip(centroid_matrix @ face.embedding, -1.0, 1.0)
            dists = 1.0 - sims
            best_idx = int(np.argmin(dists))
            best_pid = real_pids[best_idx]
            best_name = real_centroids[best_pid][0]
            best_dist = float(dists[best_idx])
            best_sim = float(sims[best_idx])
            unknown_closest[face.face_id] = (best_pid, best_name, best_dist)
            if best_dist < ALERT_DISTANCE_THRESHOLD:
                potential_missed.append(
                    PotentialMissedMatch(
                        face=face,
                        closest_person_id=best_pid,
                        closest_person_name=best_name,
                        cosine_distance=best_dist,
                        cosine_similarity=best_sim,
                    )
                )
    potential_missed.sort(key=lambda item: item.cosine_distance)

    return (
        summaries,
        grouped,
        face_dist_to_centroid,
        potential_splits,
        potential_missed,
        unknown_closest,
    )


def run_eps_sweep(faces: list[FaceRecord]) -> list[EpsSweepRow]:
    if not faces:
        return [EpsSweepRow(eps=e, num_persons=0, unknown_faces=0, cluster_sizes=[]) for e in EPS_SWEEP_VALUES]

    embeddings = np.vstack([f.embedding for f in faces])
    rows: list[EpsSweepRow] = []
    for eps in EPS_SWEEP_VALUES:
        labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES, metric="cosine").fit_predict(embeddings)
        counts: dict[int, int] = defaultdict(int)
        for label in labels:
            counts[int(label)] += 1
        unknown = counts.pop(UNKNOWN_PERSON_ID, 0)
        cluster_sizes = sorted(counts.values(), reverse=True)
        rows.append(
            EpsSweepRow(
                eps=eps,
                num_persons=len(cluster_sizes),
                unknown_faces=unknown,
                cluster_sizes=cluster_sizes,
            )
        )
    return rows


def print_console_report(
    summaries: list[ClusterSummary],
    eps_rows: list[EpsSweepRow],
    potential_splits: list[PotentialSplit],
    potential_missed: list[PotentialMissedMatch],
    total_faces: int,
    total_images: int,
) -> None:
    real_clusters = sum(1 for s in summaries if s.person_id >= 0)
    unknown_faces = sum(s.face_count for s in summaries if s.person_id == UNKNOWN_PERSON_ID)

    print("=" * 78)
    print("FACE GALLERY CLUSTER AUDIT (READ-ONLY)")
    print("=" * 78)
    print(
        f"Database: {DB_PATH}\n"
        f"Images: {total_images} | Faces: {total_faces} | "
        f"Real Clusters: {real_clusters} | Unknown Faces: {unknown_faces}"
    )
    print()

    print("1. CLUSTER SUMMARY")
    header = (
        f"{'person_id':>9}  {'name':<14}  {'faces':>5}  {'images':>6}  "
        f"{'avg_cos_sim':>11}  {'min_cos_sim':>11}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.person_id:>9}  {s.name:<14}  {s.face_count:>5}  {s.unique_image_count:>6}  "
            f"{s.avg_cos_sim:>11.4f}  {s.min_cos_sim:>11.4f}"
        )
    print()

    print(f"2. DBSCAN EPS SWEEP (metric='cosine', min_samples={MIN_SAMPLES})")
    eps_header = f"{'eps':>6}  {'num_persons':>11}  {'unknown_faces':>13}  {'cluster_sizes'}"
    print(eps_header)
    print("-" * (len(eps_header) + 16))
    for r in eps_rows:
        marker = "  <-- current" if abs(r.eps - CURRENT_EPS) < 1e-9 else ""
        sizes_str = ", ".join(str(sz) for sz in r.cluster_sizes) if r.cluster_sizes else "-"
        print(f"{r.eps:>6.2f}  {r.num_persons:>11}  {r.unknown_faces:>13}  [{sizes_str}]{marker}")
    print()

    print(
        f"3. POTENTIAL SPLITS (Real cluster centroid cosine distance < {ALERT_DISTANCE_THRESHOLD:.2f})"
    )
    if potential_splits:
        split_header = (
            f"{'cluster_a':<16}  {'cluster_b':<16}  {'cos_dist':>8}  {'cos_sim':>8}"
        )
        print(split_header)
        print("-" * len(split_header))
        for sp in potential_splits:
            a_lbl = f"{sp.person_a} ({sp.name_a})"
            b_lbl = f"{sp.person_b} ({sp.name_b})"
            print(
                f"{a_lbl:<16}  {b_lbl:<16}  {sp.cosine_distance:>8.4f}  {sp.cosine_similarity:>8.4f}"
            )
    else:
        print("  None found.")
    print()

    print(
        f"4. POTENTIAL MISSED MATCHES IN UNKNOWN (closest centroid distance < {ALERT_DISTANCE_THRESHOLD:.2f})"
    )
    if potential_missed:
        miss_header = (
            f"{'face_id':>7}  {'image':<22}  {'det_score':>9}  "
            f"{'closest_cluster':<16}  {'cos_dist':>8}  {'cos_sim':>8}"
        )
        print(miss_header)
        print("-" * len(miss_header))
        for mm in potential_missed:
            c_lbl = f"{mm.closest_person_id} ({mm.closest_person_name})"
            print(
                f"{mm.face.face_id:>7}  {mm.face.image_filename:<22}  {mm.face.det_score:>9.3f}  "
                f"{c_lbl:<16}  {mm.cosine_distance:>8.4f}  {mm.cosine_similarity:>8.4f}"
            )
    else:
        print("  None found.")
    print()


def _thumb_src(filename: str) -> str:
    return f"../data/thumbnails/{quote(filename)}"


def build_html_report(
    summaries: list[ClusterSummary],
    grouped: dict[int, list[FaceRecord]],
    face_dist_to_centroid: dict[int, float],
    potential_splits: list[PotentialSplit],
    potential_missed: list[PotentialMissedMatch],
    unknown_closest: dict[int, tuple[int, str, float]],
    eps_rows: list[EpsSweepRow],
    total_faces: int,
    total_images: int,
) -> str:
    summary_by_pid = {s.person_id: s for s in summaries}
    split_pids = {sp.person_a for sp in potential_splits} | {sp.person_b for sp in potential_splits}
    missed_face_ids = {mm.face.face_id for mm in potential_missed}

    real_clusters = sum(1 for s in summaries if s.person_id >= 0)
    unknown_count = sum(s.face_count for s in summaries if s.person_id == UNKNOWN_PERSON_ID)

    # Summary table rows
    summary_rows_html = []
    for s in summaries:
        row_cls = "unknown-row" if s.person_id == UNKNOWN_PERSON_ID else ""
        badge = ' <span class="badge warn">potential split</span>' if s.person_id in split_pids else ""
        summary_rows_html.append(
            f'<tr class="{row_cls}">'
            f'<td><a href="#person-{s.person_id}">{s.person_id}</a></td>'
            f'<td><a href="#person-{s.person_id}">{html.escape(s.name)}</a>{badge}</td>'
            f'<td class="num">{s.face_count}</td>'
            f'<td class="num">{s.unique_image_count}</td>'
            f'<td class="num">{s.avg_cos_sim:.4f}</td>'
            f'<td class="num">{s.min_cos_sim:.4f}</td>'
            f"</tr>"
        )

    # Eps sweep table rows
    eps_rows_html = []
    for r in eps_rows:
        row_cls = "current-eps" if abs(r.eps - CURRENT_EPS) < 1e-9 else ""
        cur_tag = ' <span class="badge info">current</span>' if row_cls else ""
        sizes = ", ".join(str(sz) for sz in r.cluster_sizes) if r.cluster_sizes else "-"
        eps_rows_html.append(
            f'<tr class="{row_cls}">'
            f'<td class="num">{r.eps:.2f}{cur_tag}</td>'
            f'<td class="num">{r.num_persons}</td>'
            f'<td class="num">{r.unknown_faces}</td>'
            f"<td><code>[{sizes}]</code></td>"
            f"</tr>"
        )

    # Potential splits HTML
    if potential_splits:
        split_items = []
        for sp in potential_splits:
            cov_a = summary_by_pid[sp.person_a].cover_crop_filename
            cov_b = summary_by_pid[sp.person_b].cover_crop_filename
            img_a = f'<img src="{_thumb_src(cov_a)}" alt="{html.escape(sp.name_a)}">' if cov_a else ""
            img_b = f'<img src="{_thumb_src(cov_b)}" alt="{html.escape(sp.name_b)}">' if cov_b else ""
            split_items.append(
                f"""
                <div class="alert-card warn-card">
                  <div class="pair-thumbs">
                    <a href="#person-{sp.person_a}">{img_a}</a>
                    <span class="vs">↔</span>
                    <a href="#person-{sp.person_b}">{img_b}</a>
                  </div>
                  <div class="alert-meta">
                    <div>
                      <a href="#person-{sp.person_a}"><strong>{html.escape(sp.name_a)}</strong> (id={sp.person_a})</a>
                      vs
                      <a href="#person-{sp.person_b}"><strong>{html.escape(sp.name_b)}</strong> (id={sp.person_b})</a>
                    </div>
                    <div class="metrics">
                      centroid cos dist: <strong>{sp.cosine_distance:.4f}</strong>
                      · cos sim: {sp.cosine_similarity:.4f}
                    </div>
                  </div>
                </div>
                """
            )
        splits_html = '<div class="alert-grid">' + "\n".join(split_items) + "</div>"
    else:
        splits_html = (
            f'<p class="muted">No real cluster pairs have centroid cosine distance &lt; '
            f"{ALERT_DISTANCE_THRESHOLD:.2f}.</p>"
        )

    # Potential missed matches HTML
    if potential_missed:
        missed_items = []
        for mm in potential_missed:
            cov = summary_by_pid[mm.closest_person_id].cover_crop_filename
            cov_img = f'<img src="{_thumb_src(cov)}" alt="{html.escape(mm.closest_person_name)}">' if cov else ""
            missed_items.append(
                f"""
                <div class="alert-card miss-card">
                  <div class="pair-thumbs">
                    <a href="#face-{mm.face.face_id}"><img src="{_thumb_src(mm.face.crop_filename)}" alt="face {mm.face.face_id}"></a>
                    <span class="vs">→</span>
                    <a href="#person-{mm.closest_person_id}">{cov_img}</a>
                  </div>
                  <div class="alert-meta">
                    <div>
                      <a href="#face-{mm.face.face_id}"><strong>face #{mm.face.face_id}</strong></a>
                      ({html.escape(mm.face.image_filename)})
                      → <a href="#person-{mm.closest_person_id}"><strong>{html.escape(mm.closest_person_name)}</strong> (id={mm.closest_person_id})</a>
                    </div>
                    <div class="metrics">
                      dist to centroid: <strong>{mm.cosine_distance:.4f}</strong>
                      · cos sim: {mm.cosine_similarity:.4f}
                      · det_score: {mm.face.det_score:.3f}
                    </div>
                  </div>
                </div>
                """
            )
        missed_html = '<div class="alert-grid">' + "\n".join(missed_items) + "</div>"
    else:
        missed_html = (
            f'<p class="muted">No Unknown faces have distance &lt; '
            f"{ALERT_DISTANCE_THRESHOLD:.2f} to any real cluster centroid.</p>"
        )

    # Cluster sections HTML
    sections_html = []
    for s in summaries:
        cluster_faces = grouped[s.person_id]
        # Order faces inside real clusters by ascending distance to centroid;
        # inside Unknown, order by ascending distance to closest real cluster.
        if s.person_id == UNKNOWN_PERSON_ID and unknown_closest:
            ordered_faces = sorted(
                cluster_faces,
                key=lambda f: unknown_closest.get(f.face_id, (-1, "", 999.0))[2],
            )
        else:
            ordered_faces = sorted(
                cluster_faces, key=lambda f: face_dist_to_centroid[f.face_id]
            )

        cards_html = []
        for f in ordered_faces:
            dist = face_dist_to_centroid[f.face_id]
            extra_cls = []
            badges = []
            if f.is_cover:
                badges.append('<span class="badge info">cover</span>')
            if f.face_id in missed_face_ids:
                extra_cls.append("highlight-miss")
                badges.append('<span class="badge miss">potential match</span>')

            closest_line = ""
            if s.person_id == UNKNOWN_PERSON_ID and f.face_id in unknown_closest:
                cpid, cname, cdist = unknown_closest[f.face_id]
                closest_line = (
                    f'<div class="meta-row closest">'
                    f'closest: <a href="#person-{cpid}">{html.escape(cname)}</a> '
                    f'(dist {cdist:.4f})</div>'
                )

            cards_html.append(
                f"""
                <div class="face-card {' '.join(extra_cls)}" id="face-{f.face_id}">
                  <div class="thumb-wrap">
                    <img src="{_thumb_src(f.crop_filename)}" loading="lazy" alt="face {f.face_id}">
                    <div class="card-badges">{''.join(badges)}</div>
                  </div>
                  <div class="face-meta">
                    <div class="meta-row"><strong>face_id: {f.face_id}</strong></div>
                    <div class="meta-row filename" title="{html.escape(f.image_filename)}">{html.escape(f.image_filename)}</div>
                    <div class="meta-row">det_score: <code>{f.det_score:.3f}</code></div>
                    <div class="meta-row">dist to centroid: <code>{dist:.4f}</code></div>
                    {closest_line}
                  </div>
                </div>
                """
            )

        split_notes = []
        for sp in potential_splits:
            if sp.person_a == s.person_id:
                split_notes.append(
                    f'<a href="#person-{sp.person_b}">{html.escape(sp.name_b)} (id={sp.person_b}, dist={sp.cosine_distance:.4f})</a>'
                )
            elif sp.person_b == s.person_id:
                split_notes.append(
                    f'<a href="#person-{sp.person_a}">{html.escape(sp.name_a)} (id={sp.person_a}, dist={sp.cosine_distance:.4f})</a>'
                )
        split_banner = (
            f'<div class="section-alert">⚠ Potential split — close centroid to: {", ".join(split_notes)}</div>'
            if split_notes
            else ""
        )

        sections_html.append(
            f"""
            <section class="cluster-section" id="person-{s.person_id}">
              <div class="section-header">
                <h2>{html.escape(s.name)} <span class="pid-tag">person_id = {s.person_id}</span></h2>
                <div class="section-stats">
                  <span><strong>{s.face_count}</strong> faces</span>
                  <span><strong>{s.unique_image_count}</strong> unique images</span>
                  <span>avg cos sim: <strong>{s.avg_cos_sim:.4f}</strong></span>
                  <span>min cos sim: <strong>{s.min_cos_sim:.4f}</strong></span>
                </div>
              </div>
              {split_banner}
              <div class="face-grid">
                {''.join(cards_html)}
              </div>
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Face Gallery — Cluster Audit Report</title>
  <style>
    :root {{
      --bg: #0f1117;
      --surface: #171a23;
      --surface-2: #1f2430;
      --border: #2c3344;
      --text: #e6ebf5;
      --muted: #98a2b3;
      --accent: #60a5fa;
      --warn: #f59e0b;
      --warn-bg: rgba(245, 158, 11, 0.12);
      --miss: #f43f5e;
      --miss-bg: rgba(244, 63, 94, 0.12);
      --info-bg: rgba(96, 165, 250, 0.16);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px 32px 64px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    h2 {{ margin: 0; font-size: 18px; }}
    h3 {{ margin: 0 0 10px; font-size: 15px; color: var(--text); }}
    .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
    .top-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 20px;
      margin-bottom: 24px;
    }}
    .panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      margin-bottom: 20px;
    }}
    .top-grid .panel {{ margin-bottom: 0; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 7px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr.unknown-row {{ background: rgba(255, 255, 255, 0.03); }}
    tr.current-eps {{ background: var(--info-bg); }}
    .badge {{
      display: inline-block;
      padding: 1px 6px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      vertical-align: middle;
    }}
    .badge.info {{ background: var(--info-bg); color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.35); }}
    .badge.warn {{ background: var(--warn-bg); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.4); }}
    .badge.miss {{ background: var(--miss-bg); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.45); }}
    .alert-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
      gap: 12px;
    }}
    .alert-card {{
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      font-size: 13px;
    }}
    .warn-card {{ border-color: rgba(245, 158, 11, 0.55); background: var(--warn-bg); }}
    .miss-card {{ border-color: rgba(244, 63, 94, 0.55); background: var(--miss-bg); }}
    .pair-thumbs {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
    .pair-thumbs img {{ width: 52px; height: 52px; object-fit: cover; border-radius: 6px; border: 1px solid var(--border); display: block; }}
    .vs {{ color: var(--muted); font-weight: 700; font-size: 14px; }}
    .alert-meta .metrics {{ color: var(--muted); font-size: 12px; margin-top: 3px; }}
    .muted {{ color: var(--muted); font-size: 13px; margin: 4px 0 0; }}
    .cluster-section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px 20px;
      margin-bottom: 22px;
    }}
    .section-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 14px;
    }}
    .pid-tag {{ font-size: 13px; font-weight: 500; color: var(--muted); margin-left: 6px; }}
    .section-stats {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--muted); }}
    .section-stats strong {{ color: var(--text); }}
    .section-alert {{
      margin-bottom: 14px;
      padding: 8px 12px;
      border-radius: 6px;
      background: var(--warn-bg);
      border: 1px solid rgba(245, 158, 11, 0.45);
      color: #fde68a;
      font-size: 13px;
    }}
    .face-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
      gap: 12px;
    }}
    .face-card {{
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      font-size: 12px;
    }}
    .face-card.highlight-miss {{
      border: 2px solid var(--miss);
      box-shadow: 0 0 0 1px rgba(244, 63, 94, 0.25);
    }}
    .thumb-wrap {{
      position: relative;
      width: 100%;
      aspect-ratio: 1 / 1;
      background: #0b0d12;
    }}
    .thumb-wrap img {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }}
    .card-badges {{
      position: absolute;
      top: 6px;
      left: 6px;
      display: flex;
      gap: 4px;
      flex-wrap: wrap;
    }}
    .face-meta {{ padding: 8px 10px; }}
    .meta-row {{ margin-bottom: 2px; color: var(--muted); }}
    .meta-row strong {{ color: var(--text); }}
    .meta-row.filename {{
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .meta-row.closest {{
      margin-top: 5px;
      padding-top: 5px;
      border-top: 1px solid var(--border);
      color: #fda4af;
    }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; color: var(--text); }}
  </style>
</head>
<body>
  <h1>Face Gallery — Cluster Audit Contact Sheet</h1>
  <div class="subtitle">
    Read-only snapshot of <code>data/gallery.db</code> ·
    <strong>{total_images}</strong> images ·
    <strong>{total_faces}</strong> faces ·
    <strong>{real_clusters}</strong> clusters + <strong>{unknown_count}</strong> Unknown faces
  </div>

  <div class="top-grid">
    <div class="panel">
      <h3>Cluster Summary</h3>
      <table>
        <thead>
          <tr>
            <th>person_id</th>
            <th>name</th>
            <th class="num">faces</th>
            <th class="num">images</th>
            <th class="num">avg cos sim</th>
            <th class="num">min cos sim</th>
          </tr>
        </thead>
        <tbody>
          {''.join(summary_rows_html)}
        </tbody>
      </table>
    </div>

    <div class="panel">
      <h3>DBSCAN Eps Sweep (metric="cosine", min_samples={MIN_SAMPLES})</h3>
      <table>
        <thead>
          <tr>
            <th class="num">eps</th>
            <th class="num">num_persons</th>
            <th class="num">unknown_faces</th>
            <th>cluster_sizes</th>
          </tr>
        </thead>
        <tbody>
          {''.join(eps_rows_html)}
        </tbody>
      </table>
    </div>
  </div>

  <div class="panel" style="margin-top: 20px;">
    <h3>Potential Splits (Real Cluster Pairs with Centroid Cosine Distance &lt; {ALERT_DISTANCE_THRESHOLD:.2f})</h3>
    {splits_html}
  </div>

  <div class="panel">
    <h3>Potential Missed Matches (Unknown Faces with Closest Cluster Centroid Distance &lt; {ALERT_DISTANCE_THRESHOLD:.2f})</h3>
    {missed_html}
  </div>

  {''.join(sections_html)}
</body>
</html>
"""


def main() -> None:
    faces, persons, total_images = load_data(DB_PATH)
    (
        summaries,
        grouped,
        face_dist_to_centroid,
        potential_splits,
        potential_missed,
        unknown_closest,
    ) = analyze_clusters(faces, persons)
    eps_rows = run_eps_sweep(faces)

    print_console_report(
        summaries=summaries,
        eps_rows=eps_rows,
        potential_splits=potential_splits,
        potential_missed=potential_missed,
        total_faces=len(faces),
        total_images=total_images,
    )

    html_doc = build_html_report(
        summaries=summaries,
        grouped=grouped,
        face_dist_to_centroid=face_dist_to_centroid,
        potential_splits=potential_splits,
        potential_missed=potential_missed,
        unknown_closest=unknown_closest,
        eps_rows=eps_rows,
        total_faces=len(faces),
        total_images=total_images,
    )
    REPORT_PATH.write_text(html_doc, encoding="utf-8")
    print(f"HTML contact sheet written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
