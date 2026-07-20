from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

from harvard_spep_common import EXT, RAW

PERSISTENT_ID = "doi:10.7910/DVN/FG9NXZ"
API = "https://dataverse.harvard.edu/api"


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(destination)


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe ZIP member: {member.filename}")
        zipped.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--force", action="store_true"); parser.add_argument("--extract", action="store_true")
    args = parser.parse_args(); EXT.mkdir(parents=True, exist_ok=True)
    metadata_url = f"{API}/datasets/:persistentId/?persistentId={PERSISTENT_ID}"
    metadata_path = EXT / "dataverse_metadata.json"
    if args.force or not metadata_path.exists(): download(metadata_url, metadata_path)
    metadata = json.loads(metadata_path.read_text())
    version = metadata["data"]["latestVersion"]
    license_name = version.get("license", {}).get("name", "")
    if "CC0" not in license_name.upper():
        raise RuntimeError(f"Expected CC0 dataset; metadata currently reports: {license_name!r}")
    for item in version["files"]:
        data_file = item["dataFile"]; name = data_file["filename"]; file_id = data_file["id"]
        destination = EXT / name
        if args.force or not destination.exists():
            print(f"Downloading {name} ({data_file.get('filesize', 0):,} bytes)")
            download(f"{API}/access/datafile/{file_id}", destination)
    archive = EXT / "EPAI_dataset.zip"
    if args.extract and archive.exists(): safe_extract(archive, RAW)
    print(f"Dataset version {version.get('versionNumber')} · {license_name} · {EXT}")


if __name__ == "__main__":
    main()
