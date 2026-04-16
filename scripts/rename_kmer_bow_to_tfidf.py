"""Rename 'kmer_bow' -> 'tfidf' in existing result CSV/JSONL files.

Run once after the config rename so that old LR/FastMLP results line up
with fresh BNN-only runs in the benchmark merge.

Usage:
    python scripts/rename_kmer_bow_to_tfidf.py data/results/predictions_epitope_disjoint
    python scripts/rename_kmer_bow_to_tfidf.py data/results/predictions_random
"""

from __future__ import annotations

import sys
from pathlib import Path


def patch_file(p: Path) -> int:
    text = p.read_text()
    if "kmer_bow" not in text:
        return 0
    new = text.replace("kmer_bow", "tfidf")
    p.write_text(new)
    return new.count("tfidf") - text.count("tfidf")


def main(root: Path) -> None:
    if not root.exists():
        print(f"not found: {root}")
        sys.exit(1)

    targets = list(root.glob("*.csv")) + list(root.glob("*.jsonl")) + list(root.glob("*.json"))
    if not targets:
        print(f"no CSV/JSONL/JSON files under {root}")
        return

    for f in targets:
        n = patch_file(f)
        print(f"  {f.name}: {n} replacements")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/results/predictions_epitope_disjoint"))
