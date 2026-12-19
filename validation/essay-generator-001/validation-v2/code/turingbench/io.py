"""Small strict serialization and artifact boundary helpers."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


class Invalid(ValueError):
    """Invalid evidence, rather than an unsuccessful agent attempt."""


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise Invalid(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def loads(text: str) -> Any:
    def reject(value: str) -> None:
        raise Invalid(f"Non-finite JSON value: {value}")
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=reject)
    except (ValueError, TypeError) as exc:
        raise Invalid(str(exc)) from exc


def read(path: Path) -> Any:
    try:
        return loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        raise Invalid(f"Cannot read JSON file: {path.name}") from exc


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(content, encoding="utf-8")


def digest(value: Any) -> str:
    content = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def local_file(root: Path, name: str) -> Path:
    """Accept only regular, contained, non-symlink relative artifact files."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise Invalid("Artifact path must be a portable relative path")
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise Invalid("Artifact path escapes its root")
    root = root.resolve()
    cursor = root
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise Invalid("Symlink artifacts are not accepted")
    path = cursor.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise Invalid(f"Missing or escaped artifact: {name}")
    if path.stat().st_size > 512 * 1024 * 1024:
        raise Invalid("Single artifact exceeds 512 MiB limit")
    return path


def fields(obj: Any, required: set[str], optional: set[str] | None = None) -> None:
    if not isinstance(obj, dict):
        raise Invalid("Expected an object")
    if missing := required - obj.keys():
        raise Invalid(f"Missing fields: {sorted(missing)}")
    if extra := obj.keys() - required - (optional or set()):
        raise Invalid(f"Unknown fields: {sorted(extra)}")


def unit(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Invalid(f"{name} must be numeric")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise Invalid(f"{name} must be finite and between 0 and 1")
    return float(value)
