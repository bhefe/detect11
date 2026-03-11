#!/usr/bin/env python3
import argparse
from pathlib import Path

def replace_class_in_file(p: Path, from_cls: int, to_cls: int) -> bool:
    changed = False
    lines_out = []
    text = p.read_text(encoding="utf-8")
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            lines_out.append(ln)
            continue
        parts = s.split()
        try:
            cls = int(float(parts[0]))
        except Exception:
            lines_out.append(ln)
            continue
        if cls == from_cls:
            parts[0] = str(to_cls)
            changed = True
        lines_out.append(" ".join(parts))
    if changed:
        p.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
    return changed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."), help="repo root containing train/ valid/ test")
    p.add_argument("--from-class", type=int, default=3, help="class id to replace")
    p.add_argument("--to-class", type=int, default=0, help="class id to replace with")
    args = p.parse_args()

    total_changed = 0
    for split in ("train", "valid", "test"):
        lbl_dir = args.root / split / "labels"
        if not lbl_dir.exists():
            continue
        for f in lbl_dir.glob("*.txt"):
            if replace_class_in_file(f, args.from_class, args.to_class):
                total_changed += 1
                print("changed:", f)
    print("Total files changed:", total_changed)

if __name__ == "__main__":
    main()