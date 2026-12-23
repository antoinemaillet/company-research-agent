"""A tiny disk cache for tool results: one JSON file per call, in .cache/.

Avoids asking Yahoo Finance the same thing twice, within a run and across runs.
"""

import json
import re
import time
from pathlib import Path

CACHE_DIR = Path(".cache")
MAX_AGE_SECONDS = 6 * 3600  # after 6 hours, market data is considered stale


def _path_for(key: str) -> Path:
    """Turn a key like 'price_D05.SI' into a safe file name inside .cache/."""
    safe_key = re.sub(r"[^A-Za-z0-9._-]", "_", key)  # replace any odd character by '_'
    return CACHE_DIR / f"{safe_key}.json"


def load_from_cache(key: str):
    """Return the cached value for `key`, or None if missing or too old."""
    path = _path_for(key)
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime  # seconds since the file was last written
    if age > MAX_AGE_SECONDS:
        return None
    return json.loads(path.read_text())


def save_to_cache(key: str, value) -> None:
    """Store `value` (anything JSON can hold: dict, list, str, numbers) under `key`."""
    CACHE_DIR.mkdir(exist_ok=True)  # create .cache/ the first time
    _path_for(key).write_text(json.dumps(value, indent=2))
