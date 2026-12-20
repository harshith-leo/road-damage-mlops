# SPDX-License-Identifier: AGPL-3.0-only
"""Extract selected countries from the RDD2022 archive (a zip containing per-country zips)."""
import zipfile
from pathlib import Path

OUTER_ZIP = Path("data/raw/zips/RDD2022.zip")
COUNTRY_ZIP_DIR = Path("data/raw/zips/countries")
OUT_DIR = Path("data/raw/RDD2022")
COUNTRIES = ["India", "Japan", "Czech"]  # add "Norway", "United_States", ... later if wanted


def main() -> None:
    COUNTRY_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: pull the per-country zips out of the big archive
    with zipfile.ZipFile(OUTER_ZIP) as outer:
        names = {Path(i.filename).name: i for i in outer.infolist() if not i.is_dir()}
        for country in COUNTRIES:
            member = names.get(f"{country}.zip")
            if member is None:
                raise SystemExit(f"{country}.zip not found. Available: {sorted(names)}")
            target = COUNTRY_ZIP_DIR / f"{country}.zip"
            if target.exists() and target.stat().st_size == member.file_size:
                print(f"{country}.zip already extracted, skipping")
                continue
            print(f"Extracting {country}.zip ({member.file_size / 1e6:.0f} MB) ...")
            with outer.open(member) as src, open(target, "wb") as dst:
                while chunk := src.read(1024 * 1024 * 16):
                    dst.write(chunk)

    # Step 2: unpack each country zip into data/raw/RDD2022/<Country>/
    for country in COUNTRIES:
        with zipfile.ZipFile(COUNTRY_ZIP_DIR / f"{country}.zip") as z:
            members = [i for i in z.infolist() if not i.is_dir()]
            first = members[0].filename.replace("\\", "/")
            print(f"\n{country}: {len(members)} files; example entry: {first!r}")
            top = first.split("/")[0]
            dest = OUT_DIR if top == country else OUT_DIR / country
            print(f"  unpacking into {dest}")
            z.extractall(dest)

    print(f"\nDone. Data is under {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()