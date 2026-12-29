from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.clusterer import cluster_faces
from src.config import DBSCAN_EPS, THUMBNAILS_DIR, UPLOADS_DIR, UNKNOWN_PERSON_ID
from src.db import db_session, get_images_for_person, init_db
from src.pipeline import SUPPORTED_EXTENSIONS, ingest_images

app = FastAPI(title="Face Gallery")

# Serve uploaded images and cropped face avatars directly
app.mount("/media/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/media/thumbnails", StaticFiles(directory=str(THUMBNAILS_DIR)), name="thumbnails")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


class RenameRequest(BaseModel):
    name: str


class MergeRequest(BaseModel):
    source_person_id: int
    target_person_id: int


def _to_media_url(path_str: str | None, mount_prefix: str) -> str | None:
    if not path_str:
        return None
    return f"{mount_prefix}/{Path(path_str).name}"


@app.get("/api/persons")
def list_persons():
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT
                p.person_id,
                p.name,
                p.cover_face_id,
                COUNT(DISTINCT f.image_id) AS image_count,
                COUNT(f.face_id) AS face_count,
                cf.crop_path AS cover_crop_path
            FROM persons p
            LEFT JOIN faces f ON p.person_id = f.person_id
            LEFT JOIN faces cf ON p.cover_face_id = cf.face_id
            GROUP BY p.person_id
            HAVING face_count > 0
            ORDER BY CASE WHEN p.person_id = ? THEN 1 ELSE 0 END, image_count DESC, p.person_id ASC
            """,
            (UNKNOWN_PERSON_ID,),
        ).fetchall()

        results = []
        for r in rows:
            cover_url = _to_media_url(r["cover_crop_path"], "/media/thumbnails")
            # For Unknown (-1), grab any face crop as a fallback preview
            if cover_url is None and r["face_count"] > 0:
                sample = conn.execute(
                    "SELECT crop_path FROM faces WHERE person_id = ? LIMIT 1",
                    (r["person_id"],),
                ).fetchone()
                if sample:
                    cover_url = _to_media_url(sample["crop_path"], "/media/thumbnails")

            results.append(
                {
                    "person_id": r["person_id"],
                    "name": r["name"] or f"Person {r['person_id']}",
                    "image_count": r["image_count"],
                    "face_count": r["face_count"],
                    "cover_url": cover_url,
                }
            )
    return results


@app.get("/api/persons/{person_id}/images")
def person_images(person_id: int):
    rows = get_images_for_person(person_id)
    return [
        {
            "image_id": r["image_id"],
            "url": _to_media_url(r["file_path"], "/media/uploads"),
            "filename": Path(r["file_path"]).name,
            "width": r["width"],
            "height": r["height"],
        }
        for r in rows
    ]


@app.get("/api/images")
def all_images():
    with db_session() as conn:
        rows = conn.execute(
            "SELECT image_id, file_path, width, height FROM images ORDER BY created_at DESC"
        ).fetchall()
    return [
        {
            "image_id": r["image_id"],
            "url": _to_media_url(r["file_path"], "/media/uploads"),
            "filename": Path(r["file_path"]).name,
            "width": r["width"],
            "height": r["height"],
        }
        for r in rows
    ]


@app.patch("/api/persons/{person_id}")
def rename_person(person_id: int, body: RenameRequest):
    if person_id == UNKNOWN_PERSON_ID:
        raise HTTPException(status_code=400, detail="Cannot rename the Unknown bucket.")
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Name cannot be empty.")
    with db_session() as conn:
        cur = conn.execute(
            "UPDATE persons SET name = ? WHERE person_id = ?", (name, person_id)
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Person not found.")
    return {"ok": True, "person_id": person_id, "name": name}


@app.post("/api/persons/merge")
def merge_persons(body: MergeRequest):
    src_id = body.source_person_id
    dst_id = body.target_person_id
    if src_id == dst_id:
        raise HTTPException(status_code=400, detail="Source and target must be different.")
    if src_id == UNKNOWN_PERSON_ID or dst_id == UNKNOWN_PERSON_ID:
        raise HTTPException(status_code=400, detail="Cannot merge with Unknown (-1).")

    with db_session() as conn:
        exists_src = conn.execute(
            "SELECT 1 FROM persons WHERE person_id = ?", (src_id,)
        ).fetchone()
        exists_dst = conn.execute(
            "SELECT 1 FROM persons WHERE person_id = ?", (dst_id,)
        ).fetchone()
        if not exists_src or not exists_dst:
            raise HTTPException(status_code=404, detail="One or both persons not found.")

        conn.execute(
            "UPDATE faces SET person_id = ? WHERE person_id = ?", (dst_id, src_id)
        )
        conn.execute("DELETE FROM persons WHERE person_id = ?", (src_id,))
    return {"ok": True, "merged_into": dst_id}


@app.post("/api/recluster")
def recluster(eps: float = Query(default=DBSCAN_EPS, ge=0.1, le=0.9)):
    stats = cluster_faces(eps=eps)
    return {"eps": eps, "clustering": stats}


@app.post("/api/upload")
async def upload_photos(files: list[UploadFile] = File(...)):
    saved_paths: list[Path] = []
    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            continue
        dest = UPLOADS_DIR / f"{uuid.uuid4().hex}{suffix}"
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved_paths.append(dest)

    summary = ingest_images(saved_paths, run_clustering=True)
    return summary


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Face Gallery</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-zinc-950 text-zinc-100 min-h-screen">
  <header class="border-b border-zinc-800 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
    <div>
      <h1 class="text-xl font-semibold tracking-tight">Face Gallery</h1>
      <p class="text-xs text-zinc-400">InsightFace (ArcFace 512D) + DBSCAN Cosine Clustering</p>
    </div>

    <div class="flex flex-wrap items-center gap-3">
      <div class="flex items-center gap-2 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs">
        <label for="epsInput" class="text-zinc-400">eps:</label>
        <input id="epsInput" type="number" step="0.02" min="0.1" max="0.9" value="0.45"
               class="w-16 bg-zinc-950 border border-zinc-700 rounded px-1.5 py-0.5 text-zinc-100" />
        <button onclick="recluster()" class="bg-indigo-600 hover:bg-indigo-500 px-2.5 py-1 rounded font-medium">
          Re-cluster
        </button>
      </div>

      <label class="cursor-pointer bg-zinc-800 hover:bg-zinc-700 border border-zinc-700 px-3 py-1.5 rounded-lg text-xs font-medium">
        Upload Photos
        <input id="fileInput" type="file" multiple accept="image/*" class="hidden" onchange="uploadFiles(this.files)" />
      </label>
    </div>
  </header>

  <main class="max-w-7xl mx-auto px-6 py-6 space-y-8">
    <section>
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-sm font-medium text-zinc-300 uppercase tracking-wider">People</h2>
        <button onclick="showAll()" class="text-xs text-indigo-400 hover:text-indigo-300">Show all photos</button>
      </div>
      <div id="personsBar" class="flex gap-4 overflow-x-auto pb-2"></div>
    </section>

    <section>
      <div class="flex items-center justify-between mb-3">
        <h2 id="galleryTitle" class="text-sm font-medium text-zinc-300 uppercase tracking-wider">All Photos</h2>
        <div id="personActions" class="hidden flex items-center gap-2">
          <button onclick="renameActive()" class="text-xs bg-zinc-800 hover:bg-zinc-700 px-2.5 py-1 rounded">Rename</button>
          <button onclick="mergeActive()" class="text-xs bg-zinc-800 hover:bg-zinc-700 px-2.5 py-1 rounded">Merge into…</button>
        </div>
      </div>
      <div id="photoGrid" class="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3"></div>
    </section>
  </main>

  <script>
    let personsCache = [];
    let activePersonId = null;

    async function loadPersons() {
      const res = await fetch('/api/persons');
      personsCache = await res.json();
      const bar = document.getElementById('personsBar');
      bar.innerHTML = '';

      personsCache.forEach(p => {
        const isActive = activePersonId === p.person_id;
        const card = document.createElement('button');
        card.className = `flex flex-col items-center gap-1.5 shrink-0 p-2 rounded-xl border transition ${
          isActive ? 'border-indigo-500 bg-zinc-900' : 'border-transparent hover:bg-zinc-900'
        }`;
        card.onclick = () => selectPerson(p.person_id, p.name);
        card.innerHTML = `
          <img src="${p.cover_url || ''}" class="w-20 h-20 rounded-full object-cover bg-zinc-800 border border-zinc-700" />
          <span class="text-xs font-medium max-w-[88px] truncate">${p.name}</span>
          <span class="text-[11px] text-zinc-400">${p.image_count} photo${p.image_count === 1 ? '' : 's'}</span>
        `;
        bar.appendChild(card);
      });
    }

    function renderGrid(images) {
      const grid = document.getElementById('photoGrid');
      grid.innerHTML = '';
      images.forEach(img => {
        const a = document.createElement('a');
        a.href = img.url;
        a.target = '_blank';
        a.className = 'block aspect-[4/5] rounded-lg overflow-hidden bg-zinc-900 border border-zinc-800 hover:border-zinc-600 transition';
        a.innerHTML = `<img src="${img.url}" loading="lazy" class="w-full h-full object-cover" />`;
        grid.appendChild(a);
      });
    }

    async function showAll() {
      activePersonId = null;
      document.getElementById('galleryTitle').textContent = 'All Photos';
      document.getElementById('personActions').classList.add('hidden');
      const res = await fetch('/api/images');
      renderGrid(await res.json());
      await loadPersons();
    }

    async function selectPerson(personId, name) {
      activePersonId = personId;
      document.getElementById('galleryTitle').textContent = `${name}`;
      const actions = document.getElementById('personActions');
      if (personId === -1) actions.classList.add('hidden');
      else actions.classList.remove('hidden');

      const res = await fetch(`/api/persons/${personId}/images`);
      renderGrid(await res.json());
      await loadPersons();
    }

    async function renameActive() {
      if (activePersonId === null || activePersonId === -1) return;
      const name = prompt('Enter new name for this person:');
      if (!name) return;
      await fetch(`/api/persons/${activePersonId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name })
      });
      await selectPerson(activePersonId, name);
    }

    async function mergeActive() {
      if (activePersonId === null || activePersonId === -1) return;
      const targetStr = prompt('Enter target Person ID to merge into (e.g., 0):');
      if (targetStr === null) return;
      const targetId = parseInt(targetStr, 10);
      if (isNaN(targetId)) return;
      const res = await fetch('/api/persons/merge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source_person_id: activePersonId, target_person_id: targetId })
      });
      if (!res.ok) {
        alert((await res.json()).detail || 'Merge failed');
        return;
      }
      await showAll();
    }

    async function recluster() {
      const eps = parseFloat(document.getElementById('epsInput').value);
      await fetch(`/api/recluster?eps=${eps}`, { method: 'POST' });
      await showAll();
    }

    async function uploadFiles(files) {
      if (!files.length) return;
      const form = new FormData();
      for (const f of files) form.append('files', f);
      document.getElementById('galleryTitle').textContent = 'Processing uploads...';
      await fetch('/api/upload', { method: 'POST', body: form });
      document.getElementById('fileInput').value = '';
      await showAll();
    }

    showAll();
  </script>
</body>
</html>
"""