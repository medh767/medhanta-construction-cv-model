#!/usr/bin/env python3
"""Download a direct-URL source (GitHub release, Dataverse, figshare, Google Drive).

sources.yaml:
  download: {method: url, urls: ["https://.../construction-ppe.zip"], sha256: optional}
  download: {method: gdrive, ids: ["<google drive file id>"]}       # uses gdown

Archives are unpacked into data/raw/<id>/ and deleted.

  python scripts/download_url.py --source ultralytics_construction_ppe
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_sources  # noqa: E402
from eaacs_ppe.download import extract_all, write_provenance  # noqa: E402


def fetch(url: str, dest_dir: Path, name: str | None = None) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120, allow_redirects=True,
                      headers={"User-Agent": "eaacs-ppe-downloader"}) as r:
        r.raise_for_status()
        if name is None:
            cd = r.headers.get("content-disposition", "")
            name = cd.split("filename=")[-1].strip('"; ') if "filename=" in cd else Path(urlparse(url).path).name
        out = dest_dir / (name or "download.bin")
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(out, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {out.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
        print()
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(source: dict, raw_root: Path) -> Path:
    dl = source["download"]
    dest = raw_root / source["id"]
    files = []
    if dl["method"] == "url":
        for i, url in enumerate(dl["urls"]):
            names = dl.get("filenames") or []
            files.append(fetch(url, dest, names[i] if i < len(names) else None))
    elif dl["method"] == "gdrive":
        import gdown

        dest.mkdir(parents=True, exist_ok=True)
        for fid in dl["ids"]:
            files.append(Path(gdown.download(id=fid, output=str(dest) + "/", quiet=False)))
    else:
        raise SystemExit(f"{source['id']}: method {dl['method']} is not url/gdrive")
    if dl.get("sha256") and len(files) == 1:
        got = sha256(files[0])
        if got != dl["sha256"]:
            raise SystemExit(f"{files[0]}: sha256 mismatch")
    extract_all(dest)
    write_provenance(dest, source, {"files": [f.name for f in files]})
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, action="append")
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    sources = load_sources()
    for sid in args.source:
        print(f"{sid}: done -> {download(sources[sid], Path(args.raw_root))}")


if __name__ == "__main__":
    main()
