"""Shared helpers for scripts/download_*.py: archive extraction and provenance."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path


def require_env(*names: str) -> None:
    """Exit with a clear message if a credential env var is missing. Never prints values."""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"missing environment variable(s): {', '.join(missing)} "
                         "(see README: 'Accounts and keys'). Values are never printed.")


def _safe_members(names: list[str], dest: Path) -> None:
    root = dest.resolve()
    for n in names:
        target = (dest / n).resolve()
        if root not in target.parents and target != root:
            raise SystemExit(f"unsafe path in archive: {n}")


def extract(archive: Path, dest: Path, remove: bool = True) -> None:
    """Extract zip / tar(.gz) / rar / 7z into dest, refusing paths outside dest."""
    dest.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            _safe_members(z.namelist(), dest)
            z.extractall(dest)
    elif name.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive) as t:
            _safe_members(t.getnames(), dest)
            t.extractall(dest, filter="data")
    elif name.endswith((".rar", ".7z")):
        # Ubuntu's 7z has no RAR codec, so try every tool we know until one works:
        # unrar (multiverse), bsdtar (libarchive-tools: RAR4/RAR5 + 7z), then 7z.
        tries = []
        if shutil.which("unrar") and name.endswith(".rar"):
            tries.append(["unrar", "x", "-o+", str(archive), str(dest) + "/"])
        if shutil.which("bsdtar"):
            tries.append(["bsdtar", "-xf", str(archive), "-C", str(dest)])
        if shutil.which("7z"):
            tries.append(["7z", "x", "-y", f"-o{dest}", str(archive)])
        if not tries:
            raise SystemExit("need bsdtar (apt install libarchive-tools), unrar or 7z to extract " + archive.name)
        for i, cmd in enumerate(tries):
            if subprocess.run(cmd).returncode == 0:
                break
            print(f"  {cmd[0]} could not extract {archive.name}"
                  + ("; trying the next tool" if i + 1 < len(tries) else ""))
        else:
            raise SystemExit(f"could not extract {archive.name} with {', '.join(c[0] for c in tries)}")
    else:
        return
    if remove:
        archive.unlink()


def extract_all(folder: Path) -> None:
    """Extract every archive found under folder (one level of nesting), in place."""
    for _ in range(2):
        archives = [p for p in folder.rglob("*")
                    if p.is_file() and p.name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".rar", ".7z"))]
        if not archives:
            return
        for a in archives:
            # data/train.zip -> data/train/
            sub = a.parent / a.name.split(".")[0]
            print(f"  extracting {a.relative_to(folder)} -> {sub.relative_to(folder)}/")
            extract(a, sub)


def write_provenance(folder: Path, source: dict, extra: dict | None = None) -> None:
    """Record where the data came from and under which licence (kept with the data)."""
    info = {
        "id": source["id"],
        "name": source.get("name"),
        "url": source.get("url"),
        "licence": source.get("licence"),
        "commercial_use_ok": source.get("commercial_use_ok"),
        "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    info.update(extra or {})
    (folder / "SOURCE.json").write_text(json.dumps(info, indent=2))
