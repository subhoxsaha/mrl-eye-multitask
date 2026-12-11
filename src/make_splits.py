import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

TASKS = ["gender", "glasses", "eye_state", "reflection", "lighting", "sensor"]
SPLIT_NAMES = ("train", "validation", "test")


def _score_assignment(assign, subject_ids, subj_counts, subj_task_counts, total_images, global_task_counts, target_fracs, task_values):
    """Score a subject->split assignment by image fraction error, class balance, and class coverage."""
    split_img = [0, 0, 0]
    split_task = [{t: Counter() for t in TASKS} for _ in range(3)]
    for s_idx, sp in enumerate(assign):
        split_img[sp] += subj_counts[s_idx]
        for t in TASKS:
            split_task[sp][t].update(subj_task_counts[s_idx][t])

    # 1. Empty split guard
    if any(c == 0 for c in split_img):
        return 1e9

    # 2. Image count fraction deviation from target (70 / 15 / 15)
    size_err = sum(abs(split_img[sp] / total_images - target_fracs[sp]) for sp in range(3))

    # 3. Class distribution (L1 proportion error) + heavy missing-class penalty
    dist_err = 0.0
    missing_pen = 0.0
    for t in TASKS:
        vals = task_values[t]
        g_tot = sum(global_task_counts[t].values())
        # Count how many distinct subjects contain each class
        for v in vals:
            g_prop = global_task_counts[t][v] / max(g_tot, 1)
            present_splits = [sp for sp in range(3) if split_task[sp][t][v] > 0]
            subj_with_v = sum(1 for s_idx in range(len(subject_ids)) if subj_task_counts[s_idx][t][v] > 0)

            for sp in range(3):
                sp_prop = split_task[sp][t][v] / split_img[sp]
                dist_err += abs(sp_prop - g_prop)

            if subj_with_v >= 3 and len(present_splits) < 3:
                # Any class appearing in >=3 subjects must appear in train, val, and test
                missing_pen += 50.0 * (3 - len(present_splits))
            elif subj_with_v == 2:
                # If only 2 subjects have this class (e.g., sensor=3), put 1 in train and 1 in test
                if split_task[0][t][v] == 0 or split_task[2][t][v] == 0:
                    missing_pen += 25.0
            elif subj_with_v == 1 and split_task[0][t][v] == 0:
                missing_pen += 25.0

    # Extra focus on eye_state and gender balance across val/test
    return size_err * 8.0 + dist_err * 1.5 + missing_pen


def optimize_subject_splits(rows, target_fracs, seed, restarts=40):
    by_subj = defaultdict(list)
    for r in rows:
        by_subj[str(r["subject"])].append(r)

    subject_ids = sorted(by_subj.keys())
    n_subj = len(subject_ids)
    if n_subj < 3:
        raise ValueError(f"Need at least 3 subjects to form train/validation/test splits, found {n_subj}.")

    subj_counts = [len(by_subj[s]) for s in subject_ids]
    subj_task_counts = []
    for s in subject_ids:
        tc = {t: Counter(int(r[t]) for r in by_subj[s]) for t in TASKS}
        subj_task_counts.append(tc)

    total_images = len(rows)
    global_task_counts = {t: Counter(int(r[t]) for r in rows) for t in TASKS}
    task_values = {t: sorted(global_task_counts[t].keys()) for t in TASKS}

    for t in TASKS:
        if len(task_values[t]) < 2:
            raise ValueError(f"Task {t} has fewer than two classes in the complete manifest.")

    rng = random.Random(seed)
    best_assign = None
    best_score = float("inf")

    for _ in range(restarts):
        # Greedy randomized initialization: shuffle subjects and place into split minimizing current score
        order = list(range(n_subj))
        rng.shuffle(order)
        assign = [0] * n_subj
        # Seed one subject into each split first
        assign[order[0]] = 0
        assign[order[1]] = 1
        assign[order[2]] = 2

        split_img = [subj_counts[order[0]], subj_counts[order[1]], subj_counts[order[2]]]
        for idx in order[3:]:
            # Pick split furthest below its target image share with slight randomness
            deficits = [target_fracs[sp] - split_img[sp] / total_images for sp in range(3)]
            best_sp = max(range(3), key=lambda sp: deficits[sp] + rng.uniform(-0.02, 0.02))
            assign[idx] = best_sp
            split_img[best_sp] += subj_counts[idx]

        cur_score = _score_assignment(
            assign, subject_ids, subj_counts, subj_task_counts,
            total_images, global_task_counts, target_fracs, task_values,
        )

        # Hill-climbing with single moves and pairwise swaps
        improved = True
        while improved:
            improved = False
            indices = list(range(n_subj))
            rng.shuffle(indices)
            for i in indices:
                orig_sp = assign[i]
                for new_sp in range(3):
                    if new_sp == orig_sp:
                        continue
                    assign[i] = new_sp
                    cand = _score_assignment(
                        assign, subject_ids, subj_counts, subj_task_counts,
                        total_images, global_task_counts, target_fracs, task_values,
                    )
                    if cand < cur_score - 1e-9:
                        cur_score = cand
                        orig_sp = new_sp
                        improved = True
                    else:
                        assign[i] = orig_sp

            # Pairwise swaps between splits
            for a_idx in range(n_subj):
                for b_idx in range(a_idx + 1, n_subj):
                    if assign[a_idx] == assign[b_idx]:
                        continue
                    assign[a_idx], assign[b_idx] = assign[b_idx], assign[a_idx]
                    cand = _score_assignment(
                        assign, subject_ids, subj_counts, subj_task_counts,
                        total_images, global_task_counts, target_fracs, task_values,
                    )
                    if cand < cur_score - 1e-9:
                        cur_score = cand
                        improved = True
                    else:
                        assign[a_idx], assign[b_idx] = assign[b_idx], assign[a_idx]

        if cur_score < best_score:
            best_score = cur_score
            best_assign = list(assign)

    split_rows = {name: [] for name in SPLIT_NAMES}
    for s_idx, sp in enumerate(best_assign):
        split_rows[SPLIT_NAMES[sp]].extend(by_subj[subject_ids[s_idx]])

    return split_rows, task_values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", default="splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--restarts", type=int, default=40)
    args = ap.parse_args()

    if args.train_frac <= 0 or args.val_frac <= 0 or args.train_frac + args.val_frac >= 1:
        raise ValueError("train-frac and val-frac must be positive and sum to less than 1")

    test_frac = 1.0 - args.train_frac - args.val_frac
    target_fracs = (args.train_frac, args.val_frac, test_frac)

    with open(args.manifest, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        needed = ["subject", "path"] + TASKS
        missing_cols = [c for c in needed if c not in fieldnames]
        if missing_cols:
            raise ValueError(f"Manifest must contain: {needed} (missing: {missing_cols})")
        rows = list(reader)

    for i, r in enumerate(rows):
        if any(r.get(c, "") == "" for c in needed):
            raise ValueError(f"Manifest contains missing required values at row {i + 2}.")

    split_rows, task_values = optimize_subject_splits(rows, target_fracs, args.seed, restarts=args.restarts)

    maps = {
        task: {str(v): idx for idx, v in enumerate(task_values[task])}
        for task in TASKS
    }

    split_subjects = {
        name: sorted({str(r["subject"]) for r in split_rows[name]})
        for name in SPLIT_NAMES
    }
    distributions = {
        name: {
            task: {
                str(v): sum(1 for r in split_rows[name] if int(r[task]) == v)
                for v in task_values[task]
            }
            for task in TASKS
        }
        for name in SPLIT_NAMES
    }

    for task in TASKS:
        for name in SPLIT_NAMES:
            absent = [v for v in task_values[task] if distributions[name][task][str(v)] == 0]
            if absent:
                subj_with_absent = {
                    v: len({str(r["subject"]) for r in rows if int(r[task]) == v})
                    for v in absent
                }
                print(
                    f"NOTE: {task} classes {absent} absent from {name} "
                    f"(subjects in full dataset: {subj_with_absent})."
                )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_map = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}
    for name, fname in csv_map.items():
        with open(out / fname, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows[name])

    with open(out / "label_maps.json", "w") as f:
        json.dump(maps, f, indent=2)

    total = len(rows)
    summary = {
        "seed": args.seed,
        "target_fractions": {"train": args.train_frac, "validation": args.val_frac, "test": round(test_frac, 4)},
        "images": {name: len(split_rows[name]) for name in SPLIT_NAMES},
        "image_fractions": {name: round(len(split_rows[name]) / total, 4) for name in SPLIT_NAMES},
        "subjects": {name: len(split_subjects[name]) for name in SPLIT_NAMES},
        "subject_ids": split_subjects,
        "subject_overlap": {
            "train_val": sorted(set(split_subjects["train"]) & set(split_subjects["validation"])),
            "train_test": sorted(set(split_subjects["train"]) & set(split_subjects["test"])),
            "val_test": sorted(set(split_subjects["validation"]) & set(split_subjects["test"])),
        },
        "class_counts": distributions,
        "label_maps": maps,
    }
    with open(out / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if any(summary["subject_overlap"].values()):
        raise RuntimeError("Subject leakage detected; refusing to proceed.")


if __name__ == "__main__":
    main()
