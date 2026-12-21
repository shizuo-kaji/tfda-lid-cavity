"""Write-once run directories and inspectable input/code/environment fingerprints."""

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from . import __version__


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_run(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_manifest(outdir, *, inputs, settings, results):
    versions = {}
    for name in ["numpy", "pandas", "scipy", "networkx", "pyEDM"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    manifest = {
        "schema_version": 1,
        "package_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "dependencies": versions,
        "inputs": [{"path": str(p.resolve()), "sha256": sha256(p)} for p in sorted(set(inputs))],
        "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "settings": settings,
        "results": results,
    }
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
