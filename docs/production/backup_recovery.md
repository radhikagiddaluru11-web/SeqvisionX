# Backup & Recovery Guide (`scripts/backup_restore.py`)

## What Is Backed Up
- **SQLite Database (`seqvisionx.sqlite3`):** Users, preferences, refresh-token revocation state, dataset ownership metadata, prediction metadata, monitoring snapshots, and audit events. Taken via online consistent `sqlite3.Connection.backup()`.
- **User Storage (`users_storage.zip`):** All files under `storage/users/`.
- **Manifest (`manifest.json`):** UTC timestamp, environment, and SHA-256 digests of every archive artifact.

## Commands
- Create backup snapshot:
  ```bash
  python scripts/backup_restore.py backup
  ```
- Verify snapshot checksum integrity before restoring:
  ```bash
  python scripts/backup_restore.py verify backups/backup_<TIMESTAMP>
  ```
- Restore verified snapshot (cleans lingering `-wal`/`-shm` sidecars, guards against zip-slip paths, validates DB health):
  ```bash
  python scripts/backup_restore.py restore backups/backup_<TIMESTAMP>
  ```
- **Model Checkpoints (`checkpoints/`):** Static research weights mounted read-only; back up alongside repository releases separately from mutable tenant storage.
