# SPDX-License-Identifier: AGPL-3.0-only
"""Reset only the separate public-demo SQLite database."""
from pathlib import Path
import yaml
from src.storage.store import Store


def reset_demo(config):
    database = Path(config["demo_database_path"]).resolve()
    if database == Path(config["database_path"]).resolve():
        raise ValueError("Demo database must differ from local database")
    with Store(database).connect() as db:
        count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        db.execute("DELETE FROM predictions")
    return count


if __name__ == "__main__":
    config = yaml.safe_load(Path("configs/api.yaml").read_text())
    print(f"Deleted {reset_demo(config)} demo predictions and their detections.")
