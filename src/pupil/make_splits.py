import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="splits_pupil/manifest.csv")
    ap.add_argument("--out-dir", default="splits_pupil")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    args = ap.parse_args()

    with open(args.manifest, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    by_source_subj = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_source_subj[r["source"]][r["subject"]].append(r)

    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}
    split_subjects = {"train": set(), "val": set(), "test": set()}

    # Stratify subject-wise within each source dataset so all 3 domains appear in train/val/test
    for source, subj_map in sorted(by_source_subj.items()):
        subjs = sorted(subj_map.keys())
        rng.shuffle(subjs)
        n = len(subjs)
        n_train = max(1, int(round(n * args.train_frac)))
        n_val = max(1, int(round(n * args.val_frac)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        assign = {
            "train": subjs[:n_train],
            "val": subjs[n_train:n_train + n_val],
            "test": subjs[n_train + n_val:],
        }
        for sp, s_list in assign.items():
            for s in s_list:
                splits[sp].extend(subj_map[s])
                split_subjects[sp].add(s)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, sp_rows in splits.items():
        with open(out_dir / f"{sp}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sp_rows)

    overlap_tv = sorted(split_subjects["train"] & split_subjects["val"])
    overlap_tt = sorted(split_subjects["train"] & split_subjects["test"])
    overlap_vt = sorted(split_subjects["val"] & split_subjects["test"])
    if overlap_tv or overlap_tt or overlap_vt:
        raise RuntimeError("Subject leakage detected!")

    summary = {
        "seed": args.seed,
        "images": {k: len(v) for k, v in splits.items()},
        "subjects": {k: len(v) for k, v in split_subjects.items()},
        "by_source": {
            sp: {
                src: sum(1 for r in sp_rows if r["source"] == src)
                for src in sorted(by_source_subj.keys())
            }
            for sp, sp_rows in splits.items()
        },
        "subject_overlap": {"train_val": overlap_tv, "train_test": overlap_tt, "val_test": overlap_vt},
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
