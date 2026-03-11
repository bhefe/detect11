"""
Scan YOLO-format label folders and move files containing polygon/segment data
(lines with more than 5 tokens) into a backup directory: zzz/removed_segment_labels

Usage:
  python removes.py [--roots train valid test] [--backup zzz/removed_segment_labels] [--dry-run]

This script is destructive by default (moves files). Use --dry-run to preview.
"""
import argparse
import glob
import json
import os
import shutil
from pathlib import Path


def find_and_move(roots, backup_root, dry_run=False):
	cwd = Path.cwd()
	backup_root = Path(backup_root)
	report = {"moved": [], "counts": {r: 0 for r in roots}}
	backup_root.mkdir(parents=True, exist_ok=True)

	for r in roots:
		labels_dir = cwd / r / "labels"
		if not labels_dir.exists():
			report["counts"][r] = "missing"
			continue
		for fp in labels_dir.glob("*.txt"):
			try:
				with fp.open("r", encoding="utf-8") as f:
					lines = [ln.strip() for ln in f if ln.strip()]
			except Exception as e:
				report["moved"].append({"file": str(fp), "reason": "read_error", "error": str(e)})
				continue

			has_poly = any(len(ln.split()) > 5 for ln in lines)
			if has_poly:
				rel = fp.relative_to(cwd)
				dest = backup_root / rel
				dest.parent.mkdir(parents=True, exist_ok=True)
				if dry_run:
					report["moved"].append({"file": str(fp), "would_move_to": str(dest)})
				else:
					shutil.move(str(fp), str(dest))
					report["moved"].append({"file": str(fp), "moved_to": str(dest)})
					report["counts"][r] += 1

	return report


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--roots", nargs='+', default=["train", "valid", "test"], help="Root folders to scan")
	p.add_argument("--backup", type=str, default="zzz/removed_segment_labels", help="Backup destination")
	p.add_argument("--dry-run", action="store_true", help="Don't move files, just report")
	args = p.parse_args()

	report = find_and_move(args.roots, args.backup, dry_run=args.dry_run)
	print(json.dumps(report, indent=2))


if __name__ == "__main__":
	main()

