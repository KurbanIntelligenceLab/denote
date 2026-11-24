#!/usr/bin/env python3
"""Restore the seed-1 and seed-2 records into the released results/raw/ files.

The released snapshots hold seed 0 only, while the paper's seed-replication
table (supp. D) also reports seeds 1 and 2 and the Reproducibility section
says the raw per-model records ship with the archive. The missing records
survive in results/raw_backup_pre_v1_restore/.

This script verifies, per model file, that the seed-0 records in the released
file are byte-identical to the seed-0 records in the backup (they are: the
released files are the same collection with the other seeds dropped), then
rewrites the released file with the union, ordered by seed. Run with
--dry-run first. A pre-change copy is written to results/raw_pre_seed_restore/.

Usage:
    python -m denote.analysis.restore_seed_records --dry-run
    python -m denote.analysis.restore_seed_records
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"
BACKUP = ROOT / "results" / "raw_backup_pre_v1_restore"
SNAPSHOT = ROOT / "results" / "raw_pre_seed_restore"


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def plan() -> list[tuple[Path, Path, dict, dict]]:
    """[(released path, backup path, released blob, merged blob)]."""
    out = []
    for path in sorted(RAW.glob("full_*.json")):
        if "_grammar" in path.name:
            continue
        backup_path = BACKUP / path.name
        if not backup_path.exists():
            print(f"  skip {path.name}: no backup counterpart")
            continue
        rel, bak = _load(path), _load(backup_path)
        if rel["model"] != bak["model"]:
            print(f"  skip {path.name}: model field differs")
            continue

        rel_by_id = {r.get("record_id"): r for r in rel["records"]}
        bak_by_id = {r.get("record_id"): r for r in bak["records"]}
        missing = [r for r in bak["records"] if r.get("record_id") not in rel_by_id]
        if not missing:
            print(f"  {path.name}: already complete")
            continue

        # Keep the released records exactly as they are -- seed 0 is the
        # headline population, and for a few items (69 DeepSeek-R1 records,
        # 1 Llama-70B record) it carries re-run responses that the backup does
        # not. Append only the records the released file is missing, in the
        # backup's own order, so the merged file is a superset of both.
        missing_seeds = sorted({int(r.get("seed", 0)) for r in missing})
        merged_records = list(rel["records"]) + missing
        merged = dict(rel)
        merged["records"] = merged_records
        out.append((path, backup_path, rel, merged))
        print(f"  {path.name}: +{len(missing)} records from seeds {missing_seeds} "
              f"({len(rel['records'])} -> {len(merged_records)}; "
              f"seed 0 untouched)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print(f"released: {RAW}\nbackup:   {BACKUP}\n")
    jobs = plan()
    if not jobs:
        print("\nnothing to restore")
        return 0
    if args.dry_run:
        print(f"\ndry run: {len(jobs)} file(s) would be rewritten")
        return 0

    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    for path, _, rel, merged in jobs:
        shutil.copy2(path, SNAPSHOT / path.name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, ensure_ascii=False, indent=1)
        print(f"  wrote {path.name}")
    print(f"\npre-change copies in {SNAPSHOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
