"""Crash-recoverable evidence staging shared by both retention jobs.

A durable private manifest precedes every move. A PII-free batch marker is
committed in the SAME SQLite transaction as record deletion. Recovery restores
uncommitted batches and removes committed staged files. Reports contain counts
only; manifests remain private under the upload root until fully reconciled.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Callable
from uuid import uuid4

QUARANTINE = ".privacy-retention-quarantine"
_BATCH = re.compile(r"^[0-9a-f]{32}$")


@contextmanager
def retention_file_lock(root: Path):
    """Serialize both cron jobs before they acquire database locks."""
    if not root.exists():
        yield
        return
    lock = root / ".privacy-retention.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(lock, flags, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _sync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def mark_batch(execute: Callable, batch_id: str) -> None:
    execute("CREATE TABLE IF NOT EXISTS privacy_retention_batches (batch_id TEXT PRIMARY KEY, committed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    execute("INSERT INTO privacy_retention_batches (batch_id) VALUES (?)", (batch_id,))


def batch_committed(execute: Callable, batch_id: str) -> bool:
    if execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='privacy_retention_batches'").fetchone() is None:
        return False
    return execute("SELECT 1 FROM privacy_retention_batches WHERE batch_id = ?", (batch_id,)).fetchone() is not None


def pending_file_batches(root: Path) -> int:
    directory = root / QUARANTINE
    if not directory.is_dir() or directory.is_symlink():
        return 0
    try:
        return sum(child.is_dir() and not child.is_symlink() and _BATCH.fullmatch(child.name) is not None
                   for child in directory.iterdir())
    except OSError:
        return -1  # Unknown, never report a failed inspection as no pending work.


class EvidenceFileBatch:
    def __init__(self, root: Path, *, batch_id: str | None = None):
        self.root = root.resolve()
        self.batch_id = batch_id or uuid4().hex
        self.directory = self.root / QUARANTINE / self.batch_id
        self.entries: list[dict[str, str]] = []

    def stage(self, paths: list[Path]) -> int:
        from privacy_retention import safe_evidence_path

        selected = sorted({path for path in paths if path.is_file()})
        if not selected:
            return 0
        parent = self.root / QUARANTINE
        if parent.is_symlink():
            raise ValueError("Unsafe quarantine directory")
        parent.mkdir(mode=0o700, exist_ok=True)
        os.chmod(parent, 0o700)
        self.directory.mkdir(mode=0o700)
        for index, path in enumerate(selected):
            if safe_evidence_path(str(path), self.root) != path:
                raise ValueError("Unsafe evidence path")
            self.entries.append({"original": str(path.relative_to(self.root)), "staged": f"{index:08d}"})
        manifest = self.directory / "manifest.json"
        descriptor = os.open(manifest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            json.dump({"version": 1, "batch_id": self.batch_id, "files": self.entries}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_dir(self.directory)
        _sync_dir(parent)
        _sync_dir(self.root)
        for entry in self.entries:
            original = self.root / entry["original"]
            os.replace(original, self.directory / entry["staged"])
            _sync_dir(original.parent)
            _sync_dir(self.directory)
        return len(selected)

    @classmethod
    def load(cls, root: Path, directory: Path):
        if directory.is_symlink() or not _BATCH.fullmatch(directory.name):
            raise ValueError("Unsafe quarantine batch")
        batch = cls(root, batch_id=directory.name)
        manifest = directory / "manifest.json"
        if manifest.is_symlink() or manifest.stat().st_size > 2_000_000:
            raise ValueError("Unsafe recovery manifest")
        value = json.loads(manifest.read_text())
        if not isinstance(value, dict) or value.get("version") != 1 or value.get("batch_id") != batch.batch_id or not isinstance(value.get("files"), list):
            raise ValueError("Invalid recovery manifest")
        batch.entries = value["files"]
        from privacy_retention import safe_evidence_path

        for entry in batch.entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("original"), str) or not re.fullmatch(r"[0-9]{8}", str(entry.get("staged", ""))):
                raise ValueError("Invalid recovery file")
            original = batch.root / entry["original"]
            if Path(entry["original"]).is_absolute() or safe_evidence_path(str(original), batch.root) != original:
                raise ValueError("Unsafe recovery destination")
            staged = directory / entry["staged"]
            if staged.is_symlink() or (staged.exists() and not staged.is_file()):
                raise ValueError("Unsafe recovery source")
        return batch

    def resolve(self, *, committed: bool, allow_delete: bool) -> dict[str, int]:
        result = {"restored_files": 0, "deleted_files": 0, "errors": 0}
        if not self.directory.exists():
            return result
        if committed and not allow_delete:
            return result
        from privacy_retention import safe_evidence_path

        for entry in self.entries:
            staged, original = self.directory / entry["staged"], self.root / entry["original"]
            try:
                if safe_evidence_path(str(original), self.root) != original or staged.is_symlink():
                    result["errors"] += 1
                    continue
                if committed:
                    if staged.exists():
                        staged.unlink()
                        result["deleted_files"] += 1
                elif staged.exists():
                    if original.exists():
                        result["errors"] += 1  # Never overwrite a recreated upload.
                        continue
                    original.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, original)
                    _sync_dir(original.parent)
                    result["restored_files"] += 1
                elif not original.exists():
                    result["errors"] += 1
            except OSError:
                result["errors"] += 1
        if not result["errors"]:
            try:
                (self.directory / "manifest.json").unlink()
                self.directory.rmdir()
                _sync_dir(self.directory.parent)
            except OSError:
                result["errors"] += 1
        return result


def recover_file_batches(root: Path, execute: Callable, *, allow_delete: bool) -> dict[str, int]:
    result = {"restored_files": 0, "deleted_files": 0, "errors": 0}
    parent = root / QUARANTINE
    if not parent.exists():
        return result
    if parent.is_symlink():
        result["errors"] += 1
        return result
    for directory in sorted(parent.iterdir()):
        try:
            if (directory.is_dir() and not directory.is_symlink() and _BATCH.fullmatch(directory.name)
                    and not any(directory.iterdir())):
                directory.rmdir()  # Crash before manifest write or after cleanup.
                _sync_dir(parent)
                continue
            batch = EvidenceFileBatch.load(root, directory)
            counts = batch.resolve(committed=batch_committed(execute, batch.batch_id), allow_delete=allow_delete)
            for key in result:
                result[key] += counts[key]
        except (OSError, ValueError, TypeError, KeyError):
            result["errors"] += 1
    return result
