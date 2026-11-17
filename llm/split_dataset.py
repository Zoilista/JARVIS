
"""
split_dataset.py
================
Deterministic train/validation split for JARVIS instruction data.
"""

import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

SOURCE_FILE = DATA_DIR / "jarvis_turkish.jsonl"
TRAIN_FILE = DATA_DIR / "jarvis_train.jsonl"
VAL_FILE = DATA_DIR / "jarvis_val.jsonl"

SEED = 42
VALIDATION_RATIO = 0.10


def load_dataset(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            required = {"instruction", "input", "output"}

            if not required.issubset(row):
                raise ValueError(
                    f"Missing fields at line {line_number}"
                )

            rows.append(row)

    if len(rows) < 2:
        raise ValueError("Dataset must contain at least 2 examples.")

    return rows


def save_dataset(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def main() -> None:
    print("[split] Loading dataset...")

    rows = load_dataset(SOURCE_FILE)
    original_count = len(rows)

    print(f"[split] Total examples: {original_count}")

    rng = random.Random(SEED)
    rng.shuffle(rows)

    val_count = max(1, round(original_count * VALIDATION_RATIO))

    val_rows = rows[:val_count]
    train_rows = rows[val_count:]

    save_dataset(train_rows, TRAIN_FILE)
    save_dataset(val_rows, VAL_FILE)

    # Verify saved files.
    saved_train = load_dataset(TRAIN_FILE)
    saved_val = load_dataset(VAL_FILE)

    train_set = {
        json.dumps(row, ensure_ascii=False, sort_keys=True)
        for row in saved_train
    }

    val_set = {
        json.dumps(row, ensure_ascii=False, sort_keys=True)
        for row in saved_val
    }

    assert len(saved_train) + len(saved_val) == original_count
    assert train_set.isdisjoint(val_set)

    print("\n" + "=" * 55)
    print("JARVIS DATASET SPLIT")
    print("=" * 55)
    print(f"Original examples : {original_count}")
    print(f"Training examples : {len(saved_train)}")
    print(f"Validation examples: {len(saved_val)}")
    print(f"Random seed       : {SEED}")
    print(f"Validation ratio  : {VALIDATION_RATIO:.0%}")
    print(f"Data leakage      : None detected")
    print(f"Data loss         : None")
    print("\nSaved files:")
    print(f"  {TRAIN_FILE}")
    print(f"  {VAL_FILE}")
    print("\nDATASET SPLIT PASSED")


if __name__ == "__main__":
    main()
