# -*- coding: utf-8 -*-
"""
Archive CountLog records older than KEEP_DAYS into monthly SQLite files.

Safety:
  - Verifies row count in archive matches source before deleting from store.db
  - All archive writes use a transaction; DELETE only runs after verification
  - Appends a log entry to archives/archive.log on every run

Usage:
    python archive.py                # archive records older than 90 days
    python archive.py --days 60      # custom threshold
    python archive.py --dry-run      # preview only, no changes
"""
import argparse
import os
import sqlite3
from datetime import date, timedelta, datetime

DB_PATH     = 'store.db'
ARCHIVE_DIR = 'archives'
LOG_FILE    = os.path.join(ARCHIVE_DIR, 'archive.log')
KEEP_DAYS   = 90


# ── helpers ───────────────────────────────────────────────────────────────────

def _log(msg: str):
    """Print msg to stdout and append to LOG_FILE with a timestamp."""
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line)
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def _ensure_table(conn: sqlite3.Connection):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS countlog (
            id        INTEGER PRIMARY KEY,
            timestamp TEXT,
            in_count  INTEGER,
            out_count INTEGER,
            camera_id INTEGER,
            gender    TEXT DEFAULT 'unknown'
        )
    """)
    conn.execute('CREATE INDEX IF NOT EXISTS idx_ts ON countlog(timestamp)')
    conn.commit()


# ── main ──────────────────────────────────────────────────────────────────────

def run(keep_days: int = KEEP_DAYS, dry_run: bool = False):
    cutoff = (date.today() - timedelta(days=keep_days)).isoformat()
    _log(f'START  keep_days={keep_days}  cutoff={cutoff}  dry_run={dry_run}')

    src = sqlite3.connect(DB_PATH)
    src.row_factory = sqlite3.Row

    rows = src.execute(
        "SELECT id, timestamp, in_count, out_count, camera_id, gender "
        "FROM countlog WHERE DATE(timestamp) < ?",
        (cutoff,)
    ).fetchall()

    if not rows:
        _log('SKIP   nothing to archive')
        src.close()
        return

    # Group by YYYY_MM
    by_month: dict[str, list] = {}
    for row in rows:
        month = str(row['timestamp'])[:7].replace('-', '_')
        by_month.setdefault(month, []).append(row)

    _log(f'FOUND  {len(rows)} records across {len(by_month)} month(s)')
    for month, month_rows in sorted(by_month.items()):
        _log(f'       {month}: {len(month_rows)} records')

    if dry_run:
        _log('DRY-RUN  no changes made')
        src.close()
        return

    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    total_archived = 0
    ids_to_delete  = []

    for month, month_rows in sorted(by_month.items()):
        archive_path = os.path.join(ARCHIVE_DIR, f'archive_{month}.db')
        dst = sqlite3.connect(archive_path)
        _ensure_table(dst)

        tuples = [
            (r['id'], r['timestamp'], r['in_count'],
             r['out_count'], r['camera_id'], r['gender'])
            for r in month_rows
        ]
        dst.executemany(
            "INSERT OR IGNORE INTO countlog VALUES (?,?,?,?,?,?)", tuples
        )
        dst.commit()

        # Verify: rows in archive must equal what we tried to insert
        written = dst.execute(
            "SELECT COUNT(*) FROM countlog WHERE id IN ({})".format(
                ','.join('?' * len(month_rows))
            ),
            [r['id'] for r in month_rows]
        ).fetchone()[0]

        dst.close()

        expected = len(month_rows)
        if written < expected:
            _log(f'ERROR  {archive_path}: wrote {written}/{expected} — aborting DELETE')
            src.close()
            return

        total_archived += expected
        ids_to_delete.extend(r['id'] for r in month_rows)
        _log(f'OK     {archive_path}  ({expected} records verified)')

    # All months archived and verified — now delete from main DB
    chunk = 500
    deleted = 0
    for i in range(0, len(ids_to_delete), chunk):
        batch = ids_to_delete[i:i + chunk]
        deleted += src.execute(
            "DELETE FROM countlog WHERE id IN ({})".format(
                ','.join('?' * len(batch))
            ),
            batch
        ).rowcount
    src.execute('VACUUM')   # reclaim space after bulk delete
    src.commit()
    src.close()

    _log(f'DONE   archived={total_archived}  deleted={deleted}  from={DB_PATH}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Archive old CountLog records.')
    parser.add_argument('--days',    type=int, default=KEEP_DAYS,
                        help=f'Keep this many recent days in store.db (default: {KEEP_DAYS})')
    parser.add_argument('--dry-run', action='store_true',
                        help='Preview without making any changes')
    args = parser.parse_args()
    run(keep_days=args.days, dry_run=args.dry_run)
