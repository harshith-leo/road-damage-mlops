# SPDX-License-Identifier: AGPL-3.0-only
"""SQLite prediction and review metadata, with opt-in content-addressed retention."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from PIL import Image

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
 id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, model_version TEXT NOT NULL,
 image_hash TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
 brightness REAL NOT NULL, contrast REAL NOT NULL, blur REAL NOT NULL,
 n_detections INTEGER NOT NULL, mode TEXT NOT NULL, thresholds TEXT NOT NULL,
 confidence_override REAL, image_retained INTEGER NOT NULL CHECK(image_retained IN (0,1)),
 is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1))
);
CREATE TABLE IF NOT EXISTS detections (
 id TEXT PRIMARY KEY, prediction_id TEXT NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
 class_code TEXT NOT NULL, confidence REAL NOT NULL, box_pixels TEXT NOT NULL,
 box_normalized TEXT NOT NULL, severity TEXT NOT NULL, lat REAL, lon REAL,
 review_status TEXT NOT NULL DEFAULT 'pending' CHECK(review_status IN ('pending','confirmed','rejected','relabelled')),
 reviewed_class TEXT, reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS detections_prediction ON detections(prediction_id);
CREATE INDEX IF NOT EXISTS detections_review ON detections(review_status,severity);
CREATE INDEX IF NOT EXISTS predictions_time ON predictions(timestamp);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, database, retained_images=None):
        self.database = Path(database)
        self.retained_images = Path(retained_images) if retained_images is not None else None
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if "is_demo" not in {row[1] for row in db.execute("PRAGMA table_info(predictions)")}:
                db.execute("ALTER TABLE predictions ADD COLUMN is_demo INTEGER NOT NULL DEFAULT 0 CHECK(is_demo IN (0,1))")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def log(self, prediction, image_hash, stats, image):
        retained = self.retained_images is not None
        location = prediction.location
        new_file = None
        try:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                if retained:
                    self.retained_images.mkdir(parents=True, exist_ok=True)
                    path = self.retained_images / f"{image_hash}.png"
                    if not path.exists():
                        # Store the exact oriented pixels used by the detector; strip EXIF.
                        with NamedTemporaryFile(dir=self.retained_images, suffix=".png", delete=False) as stream:
                            temporary = Path(stream.name)
                        try:
                            Image.fromarray(image[:, :, ::-1]).save(temporary, format="PNG")
                            temporary.replace(path)
                            new_file = path
                        finally:
                            temporary.unlink(missing_ok=True)
                db.execute("""INSERT INTO predictions (id,timestamp,model_version,image_hash,width,height,brightness,contrast,blur,n_detections,mode,thresholds,confidence_override,image_retained) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                           (prediction.id, now(), prediction.model_version, image_hash, stats["width"], stats["height"],
                            stats["brightness"], stats["contrast"], stats["blur"], len(prediction.detections), prediction.mode,
                            json.dumps(prediction.thresholds), prediction.confidence_override, int(retained)))
                db.executemany("""INSERT INTO detections
                    (id,prediction_id,class_code,confidence,box_pixels,box_normalized,severity,lat,lon)
                    VALUES (?,?,?,?,?,?,?,?,?)""", [(d.id, prediction.id, d.class_code, d.confidence,
                    d.box_pixels.model_dump_json(), d.box_normalized.model_dump_json(), d.severity,
                    location.latitude if location else None, location.longitude if location else None)
                    for d in prediction.detections])
        except Exception:
            # Transaction failure leaves metadata unchanged. Keep a retained file if a concurrent
            # successful prediction now references it, otherwise remove a newly created orphan.
            if new_file is not None:
                with self.connect() as db:
                    db.execute("BEGIN IMMEDIATE")
                    if not db.execute("SELECT 1 FROM predictions WHERE image_hash=? AND image_retained=1", (image_hash,)).fetchone():
                        new_file.unlink(missing_ok=True)
            raise

    @staticmethod
    def detection_row(row):
        result = dict(row)
        for name in ("box_pixels", "box_normalized"):
            result[name] = json.loads(result[name])
        result["image_retained"] = bool(result["image_retained"])
        result["is_demo"] = bool(result["is_demo"])
        result["severity_method"] = "heuristic"
        return result

    def list_detections(self, bbox=None, severity=None, status=None, limit=100, offset=0, demo_only=False):
        filters, params = (["p.is_demo=1"] if demo_only else []), []
        if bbox is not None:
            west, south, east, north = bbox
            filters.append("d.lon BETWEEN ? AND ? AND d.lat BETWEEN ? AND ?")
            params.extend((west, east, south, north))
        if severity:
            filters.append("d.severity=?")
            params.append(severity)
        if status:
            filters.append("d.review_status=?")
            params.append(status)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        join = " FROM detections d JOIN predictions p ON p.id=d.prediction_id"
        with self.connect() as db:
            db.execute("BEGIN")
            total = db.execute("SELECT COUNT(*)" + join + where, params).fetchone()[0]
            rows = db.execute("SELECT d.*,p.timestamp,p.model_version,p.image_retained,p.is_demo" + join + where +
                              " ORDER BY p.timestamp DESC,d.id LIMIT ? OFFSET ?", [*params, limit, offset]).fetchall()
        return {"total": total, "items": [self.detection_row(row) for row in rows]}

    def review(self, detection_id, status, reviewed_class, demo_only=False):
        with self.connect() as db:
            condition = " AND prediction_id IN (SELECT id FROM predictions WHERE is_demo=1)" if demo_only else ""
            cursor = db.execute("UPDATE detections SET review_status=?,reviewed_class=?,reviewed_at=? WHERE id=?" + condition,
                                (status, reviewed_class, None if status == "pending" else now(), detection_id))
            if cursor.rowcount == 0:
                return None
            row = db.execute("SELECT d.*,p.timestamp,p.model_version,p.image_retained,p.is_demo FROM detections d JOIN predictions p ON p.id=d.prediction_id WHERE d.id=?", (detection_id,)).fetchone()
            return self.detection_row(row)
