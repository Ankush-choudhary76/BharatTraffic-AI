"""File system utilities including atomic writes and hashing."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, List, Set

IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(directory: Path, recursive: bool = True) -> List[Path]:
    """List all supported image files in a directory sorted by path.

    Args:
        directory: Directory to search.
        recursive: Whether to search subdirectories.

    Returns:
        Sorted list of image file paths.
    """
    if not directory.exists():
        return []
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in directory.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def compute_file_hash(file_path: Path, algorithm: str = "sha256") -> str:
    """Compute cryptographic hash of a file for duplicate detection.

    Args:
        file_path: Path to the file.
        algorithm: Hash algorithm name (default: sha256).

    Returns:
        Hexadecimal digest string.
    """
    hasher = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text to a file using a temporary file and os.replace.

    Args:
        path: Target file path.
        content: Text content to write.
        encoding: File encoding.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as tmp_file:
            tmp_file.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Atomically write JSON-serializable data to a file.

    Args:
        path: Target JSON file path.
        data: JSON-serializable object.
        indent: JSON indentation level.
    """
    atomic_write_text(path, json.dumps(data, indent=indent, ensure_ascii=False))


def load_json(path: Path) -> Any:
    """Load JSON data from a file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
