# SPDX-License-Identifier: AGPL-3.0-only
"""Container entry point: seed demo metadata and use one CPU API worker."""
import os
from pathlib import Path
import uvicorn
import yaml
from src.storage.seed_demo import seed
from src.storage.store import Store


def main():
    config=yaml.safe_load(Path('configs/api.yaml').read_text())
    if config['public_demo'] or os.environ.get('ROAD_DAMAGE_PUBLIC_DEMO')=='1':
        demo=Path(config['demo_database_path']).resolve()
        if demo==Path(config['database_path']).resolve():
            raise RuntimeError('Demo database must be separate')
        seed(Store(demo),config['demo_max_rows'])
    uvicorn.run('src.api.app:app',host='0.0.0.0',port=int(os.environ.get('PORT','7860')),workers=1)


if __name__=='__main__':
    main()
