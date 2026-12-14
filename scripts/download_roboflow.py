#!/usr/bin/env python3
"""Download a Roboflow Universe source (COCO export) into data/raw/<id>/.

Needs a free Roboflow account: put the key in ROBOFLOW_API_KEY (never on the
command line). Before the first download, open the project page in a browser
and check the licence shown there; write it into sources.yaml.

sources.yaml:
  download: {method: roboflow, workspace: roboflow-universe-projects,
             project: construction-site-safety, version: latest}   # or a number

  python scripts/download_roboflow.py --source roboflow_css
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eaacs_ppe.config import load_sources  # noqa: E402
from eaacs_ppe.download import require_env, write_provenance  # noqa: E402


def latest_version(workspace: str, project: str, api_key: str) -> int:
    """Highest version number, from the Roboflow REST API (GET /<workspace>/<project>)."""
    r = requests.get(f"https://api.roboflow.com/{workspace}/{project}", params={"api_key": api_key}, timeout=60)
    r.raise_for_status()
    versions = r.json().get("versions", [])
    nums = [int(str(v["id"]).rsplit("/", 1)[-1]) for v in versions if "id" in v]
    if not nums:
        raise SystemExit(f"{workspace}/{project}: no versions found (is the project public?)")
    return max(nums)


def download(source: dict, raw_root: Path, fmt: str = "coco") -> Path:
    from roboflow import Roboflow

    require_env("ROBOFLOW_API_KEY")
    key = os.environ["ROBOFLOW_API_KEY"]
    dl = source["download"]
    version = dl.get("version", "latest")
    if version in (None, "latest"):
        version = latest_version(dl["workspace"], dl["project"], key)
    dest = raw_root / source["id"]
    rf = Roboflow(api_key=key)
    project = rf.workspace(dl["workspace"]).project(dl["project"])
    project.version(int(version)).download(fmt, location=str(dest), overwrite=True)
    # the resolved number is what to pin in sources.yaml (preflight collects it: runs/preflight/roboflow_versions.json)
    write_provenance(dest, source, {"roboflow": f"{dl['workspace']}/{dl['project']}/{version}", "format": fmt,
                                    "roboflow_version": int(version),
                                    "version_requested": str(dl.get("version", "latest"))})
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, action="append")
    ap.add_argument("--raw-root", default="data/raw")
    args = ap.parse_args()
    sources = load_sources()
    for sid in args.source:
        s = sources[sid]
        assert s["download"]["method"] == "roboflow", f"{sid} is not a Roboflow source"
        print(f"{sid}: done -> {download(s, Path(args.raw_root))}")


if __name__ == "__main__":
    main()
