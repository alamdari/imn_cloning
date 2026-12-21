"""Write checksums, seeds, resolved configuration, and runtime statistics."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional


def sha256_file(path: Path, *, limit_bytes: Optional[int] = None) -> Dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if limit_bytes is None or size <= limit_bytes:
                digest.update(chunk)
            else:
                digest.update(chunk)
                break
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    }


def file_record(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "present": False}
    if path.is_dir():
        return {"path": str(path), "present": True, "kind": "directory"}
    record = sha256_file(path)
    record["present"] = True
    record["kind"] = "file"
    return record


def collect_input_records(paths: Iterable[Path]) -> list[Dict[str, Any]]:
    return [file_record(Path(path)) for path in paths]


def write_provenance(
    output_path: Path,
    *,
    stage: str,
    seed: Optional[int],
    resolved_config: Optional[Mapping[str, Any]],
    inputs: Iterable[Path],
    runtime_s: Optional[float],
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    payload: Dict[str, Any] = {
        "stage": stage,
        "written_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": seed,
        "python": sys.version.split()[0],
        "platform": platform.system() + " " + platform.release(),
        "runtime_s": runtime_s,
        "resolved_config": resolved_config,
        "inputs": collect_input_records(inputs),
    }
    if extra:
        payload["extra"] = dict(extra)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return output_path
