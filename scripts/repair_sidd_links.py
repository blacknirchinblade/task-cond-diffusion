#!/usr/bin/env python3
"""
Repair broken SIDD *_clean symlinks that were created with machine-specific
absolute paths.

Typical broken links point to an old workspace root, for example:
  /old/machine/path/.../datasets/denoise/SIDD/val/<scene>/<file>.PNG

This script remaps those links to the current workspace's
  datasets/denoise/SIDD/... path
and rewrites symlinks as relative links (portable across machines).

Usage:
  python scripts/repair_sidd_links.py
  python scripts/repair_sidd_links.py --dry-run
  python scripts/repair_sidd_links.py --copy
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIDD_ROOT = PROJECT_ROOT / "datasets" / "denoise" / "SIDD"
SPLITS = ("train", "val", "test")
TOKEN = "/datasets/denoise/SIDD/"


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _safe_is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def remap_target(raw_target: str) -> Path | None:
    """Map an old absolute SIDD target to this workspace's SIDD root."""
    normalized = raw_target.replace("\\", "/")
    token_idx = normalized.find(TOKEN)
    if token_idx < 0:
        return None
    suffix = normalized[token_idx + len(TOKEN):]
    return SIDD_ROOT / Path(suffix)


def repair_split(split: str, dry_run: bool = False, copy_mode: bool = False) -> dict[str, int]:
    alias_dir = SIDD_ROOT / f"{split}_clean"
    stats = {
        "entries": 0,
        "already_valid": 0,
        "repaired": 0,
        "regular": 0,
        "unresolved": 0,
        "inaccessible": 0,
        "missing_alias_dir": 0,
    }

    if not _safe_exists(alias_dir):
        stats["missing_alias_dir"] = 1
        return stats

    try:
        entries = sorted(alias_dir.iterdir())
    except OSError:
        stats["missing_alias_dir"] = 1
        return stats

    for entry in entries:
        stats["entries"] += 1

        if _safe_is_symlink(entry):
            if _safe_exists(entry):
                stats["already_valid"] += 1
                continue

            try:
                raw_target = os.readlink(entry)
            except OSError:
                stats["inaccessible"] += 1
                continue
            remapped = remap_target(raw_target)
            if remapped is None or not _safe_exists(remapped):
                stats["unresolved"] += 1
                continue

            stats["repaired"] += 1
            if dry_run:
                continue

            try:
                entry.unlink()
                if copy_mode:
                    shutil.copy2(remapped, entry)
                else:
                    rel_target = os.path.relpath(remapped, start=entry.parent)
                    entry.symlink_to(rel_target)
            except OSError:
                stats["inaccessible"] += 1
            continue

        if _safe_is_file(entry):
            stats["regular"] += 1
            continue

        if _safe_exists(entry):
            stats["unresolved"] += 1
            continue

        stats["inaccessible"] += 1

    return stats


def _print_split_stats(split: str, stats: dict[str, int]) -> None:
    print(
        f"{split:>5}: entries={stats['entries']:4d}  "
        f"valid={stats['already_valid']:4d}  "
        f"repaired={stats['repaired']:4d}  "
        f"regular={stats['regular']:4d}  "
        f"unresolved={stats['unresolved']:4d}  "
        f"inaccessible={stats['inaccessible']:4d}"
    )


def _print_summary(total: dict[str, int]) -> None:
    print("\nSummary:")
    print(
        f"entries={total['entries']}  valid={total['already_valid']}  "
        f"repaired={total['repaired']}  regular={total['regular']}  "
        f"unresolved={total['unresolved']}  inaccessible={total['inaccessible']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Repair broken SIDD *_clean symlinks")
    parser.add_argument("--dry-run", action="store_true", help="Report repairs without modifying files")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy resolved targets instead of recreating symlinks",
    )
    args = parser.parse_args()

    if not _safe_exists(SIDD_ROOT):
        print(f"SIDD root not found: {SIDD_ROOT}")
        return 1

    print(f"SIDD root: {SIDD_ROOT}")
    print(f"Mode: {'dry-run' if args.dry_run else ('copy' if args.copy else 'symlink')}\n")

    total = {
        "entries": 0,
        "already_valid": 0,
        "repaired": 0,
        "regular": 0,
        "unresolved": 0,
        "inaccessible": 0,
        "missing_alias_dir": 0,
    }

    for split in SPLITS:
        stats = repair_split(split, dry_run=args.dry_run, copy_mode=args.copy)
        for key, value in stats.items():
            total[key] += value

        _print_split_stats(split, stats)

    _print_summary(total)

    if total["missing_alias_dir"] > 0:
        print("Note: one or more *_clean directories are missing.")

    if total["inaccessible"] > 0:
        print(
            "Some entries were inaccessible on this OS/runtime. "
            "They were skipped to avoid aborting the repair process."
        )

    if total["unresolved"] > 0:
        print("Some links could not be repaired automatically.")
        return 2

    if total["repaired"] > 0 and args.dry_run:
        print("Dry-run complete. Re-run without --dry-run to apply repairs.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
