# SPDX-License-Identifier: AGPL-3.0-only
"""Seed only clearly synthetic, capped map rows. No uploaded or dataset images."""
import argparse
import json
from pathlib import Path
import yaml
from src.storage.store import Store, now

# Fictional locations near a Mumbai map center, no claims about road conditions.
POINTS = [(19.076,72.8777,"D40","high",.82),(19.086,72.890,"D00","medium",.75),
          (19.065,72.855,"D20","high",.68),(19.095,72.866,"D40","medium",.61),
          (19.056,72.836,"D10","low",.45),(19.110,72.882,"D20","medium",.71),
          (19.040,72.869,"D00","low",.53),(19.102,72.854,"D40","high",.78),
          (19.070,72.908,"D20","medium",.64),(19.045,72.830,"D00","medium",.59),
          (19.120,72.910,"D40","low",.48),(19.090,72.920,"D20","low",.57)]


def seed(store, cap):
    box = json.dumps({"x1":.1,"y1":.2,"x2":.3,"y2":.4})
    pixels = json.dumps({"x1":64,"y1":128,"x2":192,"y2":256})
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT COUNT(*) FROM detections d JOIN predictions p ON p.id=d.prediction_id WHERE p.is_demo=1").fetchone()[0]
        missing = sum(db.execute("SELECT 1 FROM detections WHERE id=?",(f"demo-detection-{i}",)).fetchone() is None for i in range(len(POINTS)))
        if existing + missing > cap:
            raise ValueError("Synthetic demo row cap exceeded")
        for i,(lat,lon,code,severity,confidence) in enumerate(POINTS):
            pred=f"demo-prediction-{i}"
            db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (pred,now(),"synthetic-demo",f"demo-{i}",640,640,0,0,0,1,"balanced","{}",None,0,1))
            db.execute("INSERT OR IGNORE INTO detections (id,prediction_id,class_code,confidence,box_pixels,box_normalized,severity,lat,lon) VALUES (?,?,?,?,?,?,?,?,?)",
                       (f"demo-detection-{i}",pred,code,confidence,pixels,box,severity,lat,lon))
    return existing + missing


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local",action="store_true",help="Seed the local database rather than the public sandbox")
    args=parser.parse_args()
    cfg=yaml.safe_load(Path("configs/api.yaml").read_text())
    database=Path(cfg["database_path" if args.local else "demo_database_path"])
    if not args.local and database.resolve()==Path(cfg["database_path"]).resolve():
        raise ValueError("Demo database must be separate")
    print(f"{seed(Store(database),cfg['demo_max_rows'])} synthetic DEMO DATA detections")
