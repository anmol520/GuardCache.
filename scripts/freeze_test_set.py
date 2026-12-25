"""Freeze and verify data/test.jsonl via SHA-256 lockfile before tuning."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_TEST_PATH = Path("data/test.jsonl")
DEFAULT_LOCK_PATH = Path("data/test.sha256")


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def freeze_test_set(
    test_path: Path = DEFAULT_TEST_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
    *,
    force: bool = False,
) -> dict[str, object]:
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")
    if lock_path.exists() and not force:
        raise FileExistsError(
            f"Lockfile {lock_path} already exists! Refusing to re-freeze test set (use --force only intentionally)."
        )
    metadata: dict[str, object] = {
        "file": str(test_path.as_posix()),
        "sha256": compute_sha256(test_path),
        "count": count_jsonl(test_path),
        "frozen_at": datetime.now(UTC).isoformat(),
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def verify_test_set(
    test_path: Path = DEFAULT_TEST_PATH,
    lock_path: Path = DEFAULT_LOCK_PATH,
) -> dict[str, object]:
    if not lock_path.exists():
        raise FileNotFoundError(f"Freeze lockfile missing: {lock_path}. Run scripts.freeze_test_set freeze first.")
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset missing: {test_path}")
    expected = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_hash = compute_sha256(test_path)
    if actual_hash != expected["sha256"]:
        raise ValueError(
            f"Test set integrity check FAILED! Expected {expected['sha256']}, got {actual_hash}."
        )
    return expected


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or verify the held-out test dataset.")
    parser.add_argument("action", choices=["freeze", "verify"])
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        if args.action == "freeze":
            meta = freeze_test_set(args.test_path, args.lock_path, force=args.force)
            print(f"FROZEN: {meta['file']} ({meta['count']} rows) sha256={meta['sha256']}")
        else:
            meta = verify_test_set(args.test_path, args.lock_path)
            print(f"VERIFIED: {meta['file']} ({meta['count']} rows) sha256={meta['sha256']}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
