from pathlib import Path
import subprocess

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.clusterer import cluster_faces
from src.config import DBSCAN_EPS, THUMBNAILS_DIR, UNKNOWN_PERSON_ID
from src.db import (
    db_session,
    delete_album,
    get_image_by_id,
    get_images_for_person,
    init_db,
    list_albums,
    rename_album,
)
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


@app.get("/api/albums")
def get_albums():
    rows = list_albums()
    return [
        {
            "album_id": r["album_id"],
            "name": r["name"],
            "folder_path": r["folder_path"],
            "image_count": r["image_count"],
            "created_at": r["created_at"],
            "cover_url": (
                _image_file_url(r["cover_image_id"], r["cover_sha256"])
                if r["cover_image_id"] is not None
                else None
            ),
        }
        for r in rows
    ]


@app.patch("/api/albums/{album_id}")
def patch_album(album_id: int, body: RenameRequest):
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Album name cannot be empty.")
    if not rename_album(album_id, name):
        raise HTTPException(status_code=404, detail="Album not found.")
    return {"ok": True, "album_id": album_id, "name": name}


@app.delete("/api/albums/{album_id}")
def remove_album(album_id: int):
    deleted, deleted_thumbnails = delete_album(album_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Album not found.")
    clustering = cluster_faces()
    return {
        "ok": True,
        "deleted_album_id": album_id,
        "deleted_thumbnails": deleted_thumbnails,
        "clustering": clustering,
    }


@app.get("/api/persons")
def list_persons(album_id: int | None = Query(default=None)):
    with db_session() as conn:
        if album_id is not None:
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
                JOIN faces f ON p.person_id = f.person_id
                JOIN images i ON f.image_id = i.image_id
                LEFT JOIN faces cf ON p.cover_face_id = cf.face_id
                WHERE i.album_id = ?
                GROUP BY p.person_id
                HAVING face_count > 0
                ORDER BY CASE WHEN p.person_id = ? THEN 1 ELSE 0 END, image_count DESC, p.person_id ASC
                """,
                (album_id, UNKNOWN_PERSON_ID),
            ).fetchall()
        else:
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
            # For Unknown (-1) or missing cover, grab any face crop in scope as fallback preview
            if cover_url is None and r["face_count"] > 0:
                if album_id is not None:
                    sample = conn.execute(
                        """
                        SELECT f.crop_path
                        FROM faces f
                        JOIN images i ON f.image_id = i.image_id
                        WHERE f.person_id = ? AND i.album_id = ?
                        LIMIT 1
                        """,
                        (r["person_id"], album_id),
                    ).fetchone()
                else:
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
def person_images(person_id: int, album_id: int | None = Query(default=None)):
    rows = get_images_for_person(person_id, album_id=album_id)
    return [
        {
            "image_id": r["image_id"],
            "album_id": r["album_id"],
            "url": _image_file_url(r["image_id"], r.get("sha256")),
            "filename": Path(r["file_path"]).name,
            "width": r["width"],
            "height": r["height"],
        }
        for r in rows
    ]


@app.get("/api/images")
def all_images(album_id: int | None = Query(default=None)):
    with db_session() as conn:
        if album_id is not None:
            rows = conn.execute(
                """
                SELECT image_id, album_id, file_path, sha256, width, height
                FROM images
                WHERE album_id = ?
                ORDER BY created_at DESC
                """,
                (album_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT image_id, album_id, file_path, sha256, width, height
                FROM images
                ORDER BY created_at DESC
                """
            ).fetchall()
    return [
        {
            "image_id": r["image_id"],
            "album_id": r["album_id"],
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
        <h2 class="text-sm font-medium text-zinc-300 uppercase tracking-wider">Albums</h2>
        <div id="albumActions" class="hidden flex items-center gap-2">
          <button onclick="renameActiveAlbum()" class="text-xs bg-zinc-800 hover:bg-zinc-700 px-2.5 py-1 rounded">Rename Album</button>
          <button onclick="deleteActiveAlbum()" class="text-xs bg-rose-900/70 hover:bg-rose-800 text-rose-100 border border-rose-700/60 px-2.5 py-1 rounded">Delete Album</button>
        </div>
      </div>
      <div id="albumsBar" class="flex gap-3 overflow-x-auto pb-2"></div>
    </section>

    <section>
      <div class="flex items-center justify-between mb-3">
        <h2 class="text-sm font-medium text-zinc-300 uppercase tracking-wider">People</h2>
        <button onclick="clearPersonFilter()" class="text-xs text-indigo-400 hover:text-indigo-300">Show all photos</button>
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
    let albumsCache = [];
    let personsCache = [];
    let activeAlbumId = null;
    let activePersonId = null;

    function getActiveAlbum() {
      if (activeAlbumId === null) return null;
      return albumsCache.find(a => a.album_id === activeAlbumId) || null;
    }

    function albumQuerySuffix() {
      return activeAlbumId !== null ? `?album_id=${activeAlbumId}` : '';
    }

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

    async function loadAlbums() {
      const res = await fetch('/api/albums');
      albumsCache = await res.json();
      if (activeAlbumId !== null && !albumsCache.some(a => a.album_id === activeAlbumId)) {
        activeAlbumId = null;
      }

      const bar = document.getElementById('albumsBar');
      bar.innerHTML = '';

      const totalCount = albumsCache.reduce((acc, a) => acc + (a.image_count || 0), 0);

      // "All Albums" card
      const allCard = document.createElement('button');
      allCard.className = `flex items-center gap-3 shrink-0 p-2 pr-3.5 rounded-xl border transition text-left ${
        activeAlbumId === null
          ? 'border-indigo-500 bg-zinc-900'
          : 'border-zinc-800 bg-zinc-900/40 hover:bg-zinc-900'
      }`;
      allCard.onclick = () => selectAlbum(null);

      const allThumb = document.createElement('div');
      allThumb.className = 'w-14 h-14 rounded-lg bg-zinc-800 border border-zinc-700 flex items-center justify-center text-zinc-300 text-xs font-semibold shrink-0';
      allThumb.textContent = 'ALL';

      const allMeta = document.createElement('div');
      allMeta.className = 'min-w-0';
      const allTitle = document.createElement('div');
      allTitle.className = 'text-xs font-medium text-zinc-100';
      allTitle.textContent = 'All Albums';
      const allSub = document.createElement('div');
      allSub.className = 'text-[11px] text-zinc-400';
      allSub.textContent = `${totalCount} photo${totalCount === 1 ? '' : 's'}`;
      allMeta.appendChild(allTitle);
      allMeta.appendChild(allSub);

      allCard.appendChild(allThumb);
      allCard.appendChild(allMeta);
      bar.appendChild(allCard);

      // Individual album cards
      albumsCache.forEach(a => {
        const isActive = activeAlbumId === a.album_id;
        const card = document.createElement('button');
        card.title = a.folder_path;
        card.className = `flex items-center gap-3 shrink-0 p-2 pr-3.5 rounded-xl border transition text-left ${
          isActive
            ? 'border-indigo-500 bg-zinc-900'
            : 'border-zinc-800 bg-zinc-900/40 hover:bg-zinc-900'
        }`;
        card.onclick = () => selectAlbum(a.album_id);

        if (a.cover_url) {
          const img = document.createElement('img');
          img.src = a.cover_url;
          img.alt = a.name;
          img.className = 'w-14 h-14 rounded-lg object-cover bg-zinc-800 border border-zinc-700 shrink-0';
          card.appendChild(img);
        } else {
          const placeholder = document.createElement('div');
          placeholder.className = 'w-14 h-14 rounded-lg bg-zinc-800 border border-zinc-700 flex items-center justify-center text-zinc-500 text-[11px] shrink-0';
          placeholder.textContent = 'Empty';
          card.appendChild(placeholder);
        }

        const meta = document.createElement('div');
        meta.className = 'min-w-0 max-w-[160px]';
        const nameEl = document.createElement('div');
        nameEl.className = 'text-xs font-medium text-zinc-100 truncate';
        nameEl.textContent = a.name;
        const countEl = document.createElement('div');
        countEl.className = 'text-[11px] text-zinc-400';
        countEl.textContent = `${a.image_count} photo${a.image_count === 1 ? '' : 's'}`;
        meta.appendChild(nameEl);
        meta.appendChild(countEl);

        card.appendChild(meta);
        bar.appendChild(card);
      });

      const albumActions = document.getElementById('albumActions');
      if (activeAlbumId === null) albumActions.classList.add('hidden');
      else albumActions.classList.remove('hidden');
    }

    async function loadPersons() {
      const res = await fetch(`/api/persons${albumQuerySuffix()}`);
      personsCache = await res.json();
      const bar = document.getElementById('personsBar');
      bar.innerHTML = '';

      if (personsCache.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'text-xs text-zinc-500 py-2';
        empty.textContent = 'No detected faces in this view.';
        bar.appendChild(empty);
        return;
      }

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
      if (images.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'col-span-full text-xs text-zinc-500 py-8 text-center border border-dashed border-zinc-800 rounded-lg';
        empty.textContent = 'No photos in this view.';
        grid.appendChild(empty);
        return;
      }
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

    function updateGalleryHeader(personName = null) {
      const album = getActiveAlbum();
      const titleEl = document.getElementById('galleryTitle');
      if (personName) {
        titleEl.textContent = album ? `${personName} — ${album.name}` : personName;
      } else {
        titleEl.textContent = album ? `All Photos — ${album.name}` : 'All Photos';
      }
      const actions = document.getElementById('personActions');
      if (activePersonId === null || activePersonId === -1) actions.classList.add('hidden');
      else actions.classList.remove('hidden');
    }

    async function refreshView() {
      await loadAlbums();
      await loadPersons();

      if (activePersonId !== null) {
        const activePerson = personsCache.find(p => p.person_id === activePersonId);
        if (!activePerson) {
          activePersonId = null;
        }
      }

      if (activePersonId !== null) {
        const activePerson = personsCache.find(p => p.person_id === activePersonId);
        updateGalleryHeader(activePerson ? activePerson.name : `Person ${activePersonId}`);
        const res = await fetch(`/api/persons/${activePersonId}/images${albumQuerySuffix()}`);
        renderGrid(await res.json());
      } else {
        updateGalleryHeader(null);
        const res = await fetch(`/api/images${albumQuerySuffix()}`);
        renderGrid(await res.json());
      }
    }

    async function selectAlbum(albumId) {
      activeAlbumId = albumId;
      activePersonId = null;
      await refreshView();
    }

    async function clearPersonFilter() {
      activePersonId = null;
      await refreshView();
    }

    async function selectPerson(personId, name) {
      activePersonId = personId;
      updateGalleryHeader(name);
      const res = await fetch(`/api/persons/${personId}/images${albumQuerySuffix()}`);
      renderGrid(await res.json());
      await loadPersons();
    }

    async function renameActiveAlbum() {
      const album = getActiveAlbum();
      if (!album) return;
      const name = prompt('Enter new name for this album:', album.name);
      if (!name || !name.trim()) return;
      const res = await fetch(`/api/albums/${album.album_id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name.trim() })
      });
      if (!res.ok) {
        showScanStatus((await res.json()).detail || 'Failed to rename album.', 'error');
        return;
      }
      await refreshView();
    }

    async function deleteActiveAlbum() {
      const album = getActiveAlbum();
      if (!album) return;
      const confirmed = confirm(
        `Delete album "${album.name}" from Face Gallery?\n\n` +
        `This removes the album, its indexed records, and generated face thumbnails from the app database.\n` +
        `Your original photo files on disk will NOT be deleted.`
      );
      if (!confirmed) return;

      const res = await fetch(`/api/albums/${album.album_id}`, { method: 'DELETE' });
      const data = await res.json();
      if (!res.ok) {
        showScanStatus(data.detail || 'Failed to delete album.', 'error');
        return;
      }

      activeAlbumId = null;
      activePersonId = null;
      showScanStatus(
        `Deleted album "${album.name}" (${data.deleted_thumbnails} thumbnails cleaned up; original photos on disk untouched).`,
        'success'
      );
      await refreshView();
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
      await refreshView();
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
      activePersonId = null;
      await refreshView();
    }

    async function recluster() {
      const eps = parseFloat(document.getElementById('epsInput').value);
      await fetch(`/api/recluster?eps=${eps}`, { method: 'POST' });
      activePersonId = null;
      await refreshView();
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
        const albumInfo = data.album_name ? `Album "${data.album_name}" — ` : '';
        showScanStatus(
          `${albumInfo}Ingested: ${data.ingested_images}, Skipped duplicates: ${data.skipped_duplicates}, Faces detected: ${data.faces_detected}, Persons found: ${personsFound}`,
          'success'
        );
        activeAlbumId = data.album_id ?? null;
        activePersonId = null;
        await refreshView();
      } catch (err) {
        showScanStatus(`Scan failed: ${err.message}`, 'error');
      } finally {
        setFolderControlsBusy(false);
      }
    }

    refreshView();
  </script>
</body>
</html>
"""
    return html_template.replace("__DEFAULT_EPS__", f"{DBSCAN_EPS:.2f}")
