from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
DB_PATH = DATA_DIR / "gallery.db"

# Ensure runtime directories exist automatically
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)

# InsightFace settings (buffalo_l outputs 512-dim float32 embeddings)
INSIGHTFACE_MODEL = "buffalo_l"
DETECTION_SIZE = (640, 640)
DETECTION_THRESHOLD = 0.50
MIN_FACE_SIZE_PX = 40          # Ignore tiny/distant background faces
MAX_IMAGE_SIDE_PX = 1600       # Downscale huge photos in memory for speed

# DBSCAN clustering settings (cosine distance = 1 - cosine similarity)
# eps=0.45 requires cosine similarity >= 0.55 to link two faces together
DBSCAN_EPS = 0.45
DBSCAN_MIN_SAMPLES = 2
UNKNOWN_PERSON_ID = -1