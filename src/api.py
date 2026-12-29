from pathlib import Path
import subprocess

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.clusterer import cluster_faces
from src.config import DBSCAN_EPS, THUMBNAILS_DIR, UNKNOWN_PERSON_ID
from src.db import db_session, get_image_by_id, get_images_for_person, init_db
from src.pipeline import ingest_directory

app = FastAPI(title="Face Gallery")

# Serve cropped face avatars from data/thumbnails
app.mount("/media/thumbnails", StaticFiles(directory=str(THUMBNAILS_DIR)), name="thumbnails")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


class RenameRequest(BaseModel):
    name: str


class MergeRequest(BaseModel):
    source_person_id: int
    target_person_id: int


class ScanRequest(BaseModel):
    folder_path: str
    recursive: bool = True


def _to_media_url(path_str: str | None, mount_prefix: str) -> str | None:
    if not path_str:
        return None
    return f"{mount_prefix}/{Path(path_str).name}"


def _image_file_url(image_id: int, sha256: str | None = None) -> str:
    if sha256:
        return f"/api/images/{image_id}/file?v={sha256[:12]}"
    return f"/api/images/{image_id}/file"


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
            "url": _image_file_url(r["image_id"], r.get("sha256")),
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
            "SELECT image_id, file_path, sha256, width, height FROM images ORDER BY created_at DESC"
        ).fetchall()
    return [
        {
            "image_id": r["image_id"],
            "url": _image_file_url(r["image_id"], r["sha256"]),
            "filename": Path(r["file_path"]).name,
            "width": r["width"],
            "height": r["height"],
        }
        for r in rows
    ]


@app.get("/api/images/{image_id}/file")
def get_image_file(image_id: int):
    row = get_image_by_id(image_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Image not found.")

    file_path = Path(row["file_path"])
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Image file missing on disk.")

    return FileResponse(path=file_path, headers={"Cache-Control": "no-cache"})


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


@app.get("/api/pick-folder")
def pick_folder():
    try:
        proc = subprocess.run(
            [
                "osascript",
                "-e",
                'POSIX path of (choose folder with prompt "Select a photo folder to scan")',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=501,
            detail="Native folder picker (osascript) is only available on macOS.",
        )

    if proc.returncode != 0:
        return {"folder_path": None, "cancelled": True}

    folder_path = proc.stdout.strip()
    if not folder_path:
        return {"folder_path": None, "cancelled": True}
    if len(folder_path) > 1:
        folder_path = folder_path.rstrip("/")

    return {"folder_path": folder_path, "cancelled": False}


@app.post("/api/scan")
def scan_folder(body: ScanRequest):
    raw_path = body.folder_path.strip()
    if not raw_path:
        raise HTTPException(status_code=400, detail="folder_path cannot be empty.")

    folder = Path(raw_path).expanduser().resolve()
    if not folder.exists():
        raise HTTPException(
            status_code=400, detail=f"Folder does not exist: {raw_path}"
        )
    if not folder.is_dir():
        raise HTTPException(
            status_code=400, detail=f"Path is not a directory: {raw_path}"
        )

    summary = ingest_directory(folder, recursive=body.recursive)
    clustering = summary.get("clustering")
    if clustering is not None:
        persons_found = clustering["num_persons"]
    else:
        with db_session() as conn:
            persons_found = int(
                conn.execute(
                    "SELECT COUNT(*) FROM persons WHERE person_id != ?",
                    (UNKNOWN_PERSON_ID,),
                ).fetchone()[0]
            )

    return {
        **summary,
        "folder_path": str(folder),
        "recursive": body.recursive,
        "persons_found": persons_found,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    html_template = """<!DOCTYPE html>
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
      <div class="flex flex-wrap items-center gap-2 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs">
        <button id="pickFolderBtn" onclick="pickAndScanFolder()"
                class="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed px-3 py-1 rounded font-medium text-white">
          Upload Folder
        </button>
        <input id="folderPathInput" type="text"
               placeholder="/Volumes/Black Hole/my-shoot"
               onkeydown="if (event.key === 'Enter') scanFolder()"
               class="w-60 sm:w-72 bg-zinc-950 border border-zinc-700 rounded px-2 py-1 text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-indigo-500" />
        <label class="flex items-center gap-1.5 text-zinc-300 select-none cursor-pointer">
          <input id="recursiveCheckbox" type="checkbox" checked class="accent-indigo-500 rounded" />
          <span>Scan Subfolders</span>
        </label>
        <button id="scanBtn" onclick="scanFolder()"
                class="bg-zinc-800 hover:bg-zinc-700 border border-zinc-700 disabled:opacity-50 disabled:cursor-not-allowed px-3 py-1 rounded font-medium">
          Scan Folder
        </button>
      </div>

      <div class="flex items-center gap-2 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs">
        <label for="epsInput" class="text-zinc-400">eps:</label>
        <input id="epsInput" type="number" step="0.01" min="0.1" max="0.9" value="__DEFAULT_EPS__"
               class="w-16 bg-zinc-950 border border-zinc-700 rounded px-1.5 py-0.5 text-zinc-100" />
        <button onclick="recluster()" class="bg-indigo-600 hover:bg-indigo-500 px-2.5 py-1 rounded font-medium">
          Re-cluster
        </button>
      </div>
    </div>
  </header>

  <main class="max-w-7xl mx-auto px-6 py-6 space-y-8">
    <div id="scanStatus" class="hidden rounded-lg border px-4 py-2.5 text-xs flex items-center justify-between gap-4">
      <span id="scanStatusText"></span>
      <button onclick="hideScanStatus()" class="text-zinc-400 hover:text-zinc-200">✕</button>
    </div>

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

    function showScanStatus(message, variant = 'info') {
      const box = document.getElementById('scanStatus');
      const text = document.getElementById('scanStatusText');
      box.className = 'rounded-lg border px-4 py-2.5 text-xs flex items-center justify-between gap-4 ';
      if (variant === 'error') {
        box.className += 'bg-rose-950/60 border-rose-800 text-rose-200';
      } else if (variant === 'success') {
        box.className += 'bg-emerald-950/50 border-emerald-800 text-emerald-200';
      } else {
        box.className += 'bg-zinc-900 border-zinc-700 text-zinc-200';
      }
      text.textContent = message;
    }

    function hideScanStatus() {
      document.getElementById('scanStatus').classList.add('hidden');
    }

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

        const img = document.createElement('img');
        img.src = p.cover_url || '';
        img.className = 'w-20 h-20 rounded-full object-cover bg-zinc-800 border border-zinc-700';

        const nameSpan = document.createElement('span');
        nameSpan.className = 'text-xs font-medium max-w-[88px] truncate';
        nameSpan.textContent = p.name;

        const countSpan = document.createElement('span');
        countSpan.className = 'text-[11px] text-zinc-400';
        countSpan.textContent = `${p.image_count} photo${p.image_count === 1 ? '' : 's'}`;

        card.appendChild(img);
        card.appendChild(nameSpan);
        card.appendChild(countSpan);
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
        a.title = img.filename;
        a.className = 'block aspect-[4/5] rounded-lg overflow-hidden bg-zinc-900 border border-zinc-800 hover:border-zinc-600 transition';

        const el = document.createElement('img');
        el.src = img.url;
        el.alt = img.filename;
        el.loading = 'lazy';
        el.className = 'w-full h-full object-cover';

        a.appendChild(el);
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

    function setFolderControlsBusy(busy, pickLabel = 'Upload Folder', scanLabel = 'Scan Folder') {
      const pickBtn = document.getElementById('pickFolderBtn');
      const scanBtn = document.getElementById('scanBtn');
      const input = document.getElementById('folderPathInput');
      pickBtn.disabled = busy;
      scanBtn.disabled = busy;
      input.disabled = busy;
      pickBtn.textContent = pickLabel;
      scanBtn.textContent = scanLabel;
    }

    async function pickAndScanFolder() {
      setFolderControlsBusy(true, 'Waiting…', 'Scan Folder');
      showScanStatus('Waiting for folder selection…', 'info');

      let pickedPath = null;
      try {
        const res = await fetch('/api/pick-folder');
        const data = await res.json();
        if (!res.ok) {
          showScanStatus(data.detail || 'Failed to open folder picker.', 'error');
          setFolderControlsBusy(false);
          return;
        }
        if (data.cancelled || !data.folder_path) {
          showScanStatus('Folder selection cancelled.', 'info');
          setFolderControlsBusy(false);
          return;
        }
        pickedPath = data.folder_path;
        document.getElementById('folderPathInput').value = pickedPath;
      } catch (err) {
        showScanStatus(`Failed to open folder picker: ${err.message}`, 'error');
        setFolderControlsBusy(false);
        return;
      }

      await scanFolder();
    }

    async function scanFolder() {
      const input = document.getElementById('folderPathInput');
      const recursive = document.getElementById('recursiveCheckbox').checked;
      const folderPath = input.value.trim();

      if (!folderPath) {
        showScanStatus('Please select or enter a local folder path to scan.', 'error');
        input.focus();
        return;
      }

      setFolderControlsBusy(true, 'Upload Folder', 'Scanning…');
      showScanStatus(`Scanning folder: ${folderPath}${recursive ? ' (including subfolders)' : ''}…`, 'info');

      try {
        const res = await fetch('/api/scan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ folder_path: folderPath, recursive })
        });
        const data = await res.json();
        if (!res.ok) {
          showScanStatus(data.detail || 'Scan failed.', 'error');
          return;
        }

        const personsFound = data.persons_found ?? (data.clustering ? data.clustering.num_persons : 0);
        showScanStatus(
          `Scan complete — Ingested: ${data.ingested_images}, Skipped duplicates: ${data.skipped_duplicates}, Faces detected: ${data.faces_detected}, Persons found: ${personsFound}`,
          'success'
        );
        await showAll();
      } catch (err) {
        showScanStatus(`Scan failed: ${err.message}`, 'error');
      } finally {
        setFolderControlsBusy(false);
      }
    }

    showAll();
  </script>
</body>
</html>
"""
    return html_template.replace("__DEFAULT_EPS__", f"{DBSCAN_EPS:.2f}")
