import argparse
import re
from pathlib import Path
import pandas as pd

PATTERN = re.compile(
    r"^(s\d+)_(\d+)_([01])_([01])_([01])_([0-2])_([01])_(\d+)\.png$",
    re.IGNORECASE,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="manifest.csv")
    parser.add_argument(
        "--absolute",
        action="store_true",
        help="Write absolute image paths instead of paths relative to --data-dir",
    )
    args = parser.parse_args()

    root = Path(args.data_dir).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory not found: {root}")

    rows = []
    bad = []

    for path in sorted(root.rglob("*.png")):
        match = PATTERN.match(path.name)
        if not match:
            bad.append(path.name)
            continue

        subject, image_id, gender, glasses, eye_state, reflection, lighting, sensor = match.groups()
        stored_path = str(path.resolve()) if args.absolute else path.relative_to(root).as_posix()

        rows.append({
            "subject": subject,
            "image": image_id,
            "path": stored_path,
            "gender": int(gender),
            "glasses": int(glasses),
            "eye_state": int(eye_state),
            "reflection": int(reflection),
            "lighting": int(lighting),
            "sensor": int(sensor),
        })

    if not rows:
        raise SystemExit("No matching PNG files found.")

    df = pd.DataFrame(rows)
    if df["path"].duplicated().any():
        raise SystemExit("Duplicate image paths detected.")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("\nMANIFEST REPORT")
    print("---------------------------")
    print(f"Total matched images: {len(df):,}")
    print(f"Subjects: {df.subject.nunique()}")
    print(f"Unexpected filenames: {len(bad)}")
    print(f"Output: {output.resolve()}")

    print("\nLABEL DISTRIBUTIONS")
    print(df[["gender", "glasses", "eye_state", "reflection", "lighting", "sensor"]].describe())

    print("\nUNIQUE VALUES")
    for col in ["gender", "glasses", "eye_state", "reflection", "lighting", "sensor"]:
        print(col, sorted(df[col].unique()))

    if bad:
        print("\nUnexpected filename examples:")
        for name in bad[:10]:
            print(name)


if __name__ == "__main__":
    main()
