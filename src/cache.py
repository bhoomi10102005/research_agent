"""JSON file cache helpers for expensive research pipeline stages."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Generic, TypeVar

from src.config import PROJECT_ROOT


CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"
MAX_SLUG_LENGTH = 80

T = TypeVar("T")


class CacheError(RuntimeError):
    """Raised when a cache file cannot be read or written."""


@dataclass(frozen=True)
class CacheHit(Generic[T]):
    """A successfully loaded cache value and its source metadata."""

    value: T
    path: Path
    created_at: str


def cache_slug(value: str, *, max_length: int = MAX_SLUG_LENGTH) -> str:
    """Return a filename-safe slug for a company name or cache stage."""

    clean_value = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    clean_value = clean_value[:max_length].strip("-")
    return clean_value or "cache"


def make_cache_key(*parts: object) -> str:
    """Build a stable content hash for cache lookup inputs."""

    payload = json.dumps(
        parts,
        sort_keys=True,
        default=str,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _cache_pattern(stage: str, company_name: str, cache_key: str) -> str:
    company_slug = cache_slug(company_name)
    stage_slug = cache_slug(stage)
    return f"{company_slug}--{stage_slug}--{cache_key}--*.json"


def _cache_path(
    stage: str,
    company_name: str,
    cache_key: str,
    *,
    cache_dir: Path,
    created_at: str,
) -> Path:
    company_slug = cache_slug(company_name)
    stage_slug = cache_slug(stage)
    filename = f"{company_slug}--{stage_slug}--{cache_key}--{created_at}.json"
    return cache_dir / filename


def _load_cache_payload(path: Path, stage: str, cache_key: str) -> tuple[object, str]:
    raw_payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, dict):
        raise CacheError("Cache payload must be a JSON object.")

    if raw_payload.get("stage") != stage or raw_payload.get("cache_key") != cache_key:
        raise CacheError("Cache metadata does not match the requested key.")

    if "data" not in raw_payload:
        raise CacheError("Cache payload is missing data.")

    created_at = str(raw_payload.get("created_at") or "")
    return raw_payload["data"], created_at


def read_latest_cache(
    stage: str,
    company_name: str,
    cache_key: str,
    loader: Callable[[object], T],
    *,
    cache_dir: Path = CACHE_DIR,
) -> CacheHit[T] | None:
    """Load the newest valid cache entry for a stage and key."""

    pattern = _cache_pattern(stage, company_name, cache_key)
    for path in sorted(cache_dir.glob(pattern), reverse=True):
        try:
            payload, created_at = _load_cache_payload(path, stage, cache_key)
            return CacheHit(
                value=loader(payload),
                path=path,
                created_at=created_at or path.stem.rsplit("--", 1)[-1],
            )
        except Exception:
            continue

    return None


def write_cache_entry(
    stage: str,
    company_name: str,
    cache_key: str,
    data: object,
    *,
    cache_dir: Path = CACHE_DIR,
) -> Path:
    """Write one timestamped JSON cache entry and return its path."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).strftime(CACHE_TIMESTAMP_FORMAT)
    path = _cache_path(
        stage,
        company_name,
        cache_key,
        cache_dir=cache_dir,
        created_at=created_at,
    )
    payload = {
        "stage": stage,
        "company_name": company_name,
        "cache_key": cache_key,
        "created_at": created_at,
        "data": data,
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


__all__ = [
    "CACHE_DIR",
    "CacheError",
    "CacheHit",
    "cache_slug",
    "make_cache_key",
    "read_latest_cache",
    "write_cache_entry",
]
