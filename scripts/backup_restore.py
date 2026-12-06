"""Operational backup, verification, and point-in-time restore CLI for SeqVisionX DB and user datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.core.config import get_settings
from api.core.db import backup_database, check_db_health


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def create_backup(output_dir: Path | None = None, *, include_user_storage: bool = True) -> dict:
    """Create verified snapshot archive containing SQLite hot backup and user storage tree."""
    cfg = get_settings()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest_root = (output_dir or cfg.backup_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    snap_dir = dest_root / f"backup_{stamp}"
    snap_dir.mkdir(parents=True, exist_ok=True)

    db_backup_path = snap_dir / "seqvisionx.sqlite3"
    backup_database(db_backup_path, source_path=cfg.database_path)

    artifacts: dict[str, str] = {"seqvisionx.sqlite3": _sha256_file(db_backup_path)}
    users_root = cfg.storage_root / "users"
    if include_user_storage and users_root.exists():
        archive_path = snap_dir / "users_storage.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in users_root.rglob("*"):
                if item.is_file():
                    zf.write(item, item.relative_to(users_root))
        artifacts["users_storage.zip"] = _sha256_file(archive_path)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": cfg.env,
        "database_source": str(cfg.database_path),
        "artifacts": artifacts,
    }
    manifest_path = snap_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"snapshot_dir": str(snap_dir), "manifest": manifest}


def verify_backup(snapshot_dir: Path) -> dict:
    """Verify SHA-256 checksums of all artifacts listed in backup manifest.json."""
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Backup manifest missing at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, expected_sha in manifest["artifacts"].items():
        target = snapshot_dir / filename
        if not target.is_file():
            raise FileNotFoundError(f"Missing backup artifact: {target}")
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(f"Checksum mismatch for {filename}: expected {expected_sha}, got {actual_sha}")
    return {"verified": True, "snapshot_dir": str(snapshot_dir), "artifacts_checked": len(manifest["artifacts"])}


def restore_backup(snapshot_dir: Path, *, target_db: Path | None = None, target_storage_root: Path | None = None) -> dict:
    """Verify checksums and restore SQLite DB and user dataset storage from snapshot."""
    verify_backup(snapshot_dir)
    cfg = get_settings()
    db_dest = (target_db or cfg.database_path).resolve()
    storage_dest = (target_storage_root or cfg.storage_root).resolve()

    db_dest.parent.mkdir(parents=True, exist_ok=True)
    # Remove lingering WAL/SHM files before restoring clean snapshot
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_dest}{suffix}")
        if sidecar.exists():
            sidecar.unlink()
    shutil.copy2(snapshot_dir / "seqvisionx.sqlite3", db_dest)

    users_zip = snapshot_dir / "users_storage.zip"
    restored_files = 0
    if users_zip.is_file():
        users_dest = storage_dest / "users"
        if users_dest.exists():
            shutil.rmtree(users_dest)
        users_dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(users_zip, "r") as zf:
            # Safe member path extraction preventing zip-slip
            for member in zf.infolist():
                member_path = (users_dest / member.filename).resolve()
                member_path.relative_to(users_dest.resolve())
                if not member.is_dir():
                    member_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, member_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    restored_files += 1

    health = check_db_health() if db_dest == cfg.database_path else {"ok": db_dest.exists()}
    return {
        "restored": True,
        "database_path": str(db_dest),
        "restored_storage_files": restored_files,
        "db_health": health,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SeqVisionX Backup, Verification, and Restore Tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bak = sub.add_parser("backup", help="Create hot SQLite + user storage backup snapshot")
    p_bak.add_argument("--output-dir", type=Path, default=None)
    p_bak.add_argument("--db-only", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify backup snapshot SHA-256 manifest")
    p_ver.add_argument("snapshot_dir", type=Path)

    p_res = sub.add_parser("restore", help="Verify and restore snapshot to target paths")
    p_res.add_argument("snapshot_dir", type=Path)

    args = parser.parse_args()
    if args.command == "backup":
        print(json.dumps(create_backup(args.output_dir, include_user_storage=not args.db_only), indent=2))
    elif args.command == "verify":
        print(json.dumps(verify_backup(args.snapshot_dir), indent=2))
    elif args.command == "restore":
        print(json.dumps(restore_backup(args.snapshot_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
