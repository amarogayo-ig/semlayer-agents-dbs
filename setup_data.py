"""
Download BIRD-SQL dataset and prepare the 1,000-query evaluation sample.
Downloads the dev set and databases from the official BIRD-SQL repository.
"""

import json
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path

from config import BIRD_DB_DIR, BIRD_DEV_JSON, NUM_EVAL_QUERIES, RANDOM_SEED

# --- Download URLs ---
# BIRD-SQL dev set (questions + evidence)
DEV_URL = "https://bird-bench.github.io/download/dev.zip"
# BIRD-SQL databases
DB_URL = "https://bird-bench.github.io/download/dev_databases.zip"

DATA_DIR = Path("data/bird-sql")
SAMPLE_FILE = DATA_DIR / "dev_sample_1000.json"


def download_file(url: str, dest: Path):
    """Download a file using wget or curl."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    if dest.exists():
        print(f"  Already exists: {dest}")
        return

    print(f"  Downloading {url}...")
    try:
        subprocess.run(
            ["wget", "-q", "--show-progress", "-O", str(dest), url],
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fall back to curl
        subprocess.run(
            ["curl", "-L", "-o", str(dest), url],
            check=True,
        )


def extract_zip(zip_path: Path, extract_to: Path):
    """Extract a zip file."""
    print(f"  Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


def download_bird_sql():
    """Download and extract BIRD-SQL dev set and databases."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Download dev questions
    dev_zip = DATA_DIR / "dev.zip"
    print("\n[1/2] Downloading BIRD-SQL dev set...")
    download_file(DEV_URL, dev_zip)
    if dev_zip.exists():
        extract_zip(dev_zip, DATA_DIR)

    # Download databases
    db_zip = DATA_DIR / "dev_databases.zip"
    print("\n[2/2] Downloading BIRD-SQL databases...")
    download_file(DB_URL, db_zip)
    if db_zip.exists():
        extract_zip(db_zip, DATA_DIR)

    # Locate the dev.json file (may be nested)
    dev_json_path = Path(BIRD_DEV_JSON)
    if not dev_json_path.exists():
        # Search for it
        for candidate in DATA_DIR.rglob("dev.json"):
            print(f"  Found dev.json at: {candidate}")
            if not dev_json_path.exists():
                os.makedirs(dev_json_path.parent, exist_ok=True)
                os.symlink(candidate.resolve(), dev_json_path)
            break

    # Locate databases directory
    db_dir_path = Path(BIRD_DB_DIR)
    if not db_dir_path.exists():
        for candidate in DATA_DIR.rglob("*.sqlite"):
            db_parent = candidate.parent.parent
            print(f"  Found databases at: {db_parent}")
            if not db_dir_path.exists():
                os.makedirs(db_dir_path.parent, exist_ok=True)
                os.symlink(db_parent.resolve(), db_dir_path)
            break

    print(f"\n  Dev JSON: {BIRD_DEV_JSON} (exists: {os.path.exists(BIRD_DEV_JSON)})")
    print(f"  DB dir:   {BIRD_DB_DIR} (exists: {os.path.exists(BIRD_DB_DIR)})")


def create_sample(
    num_queries: int = NUM_EVAL_QUERIES,
    seed: int = RANDOM_SEED,
):
    """
    Create a fixed 1,000-query sample from the BIRD-SQL dev set.
    Saves to dev_sample_1000.json for reproducibility.
    """
    dev_json_path = Path(BIRD_DEV_JSON)
    if not dev_json_path.exists():
        print(f"Error: {BIRD_DEV_JSON} not found. Run download first.")
        sys.exit(1)

    with open(dev_json_path) as f:
        data = json.load(f)

    print(f"\nFull dev set: {len(data)} queries")

    # Deterministic sample
    random.seed(seed)
    if len(data) > num_queries:
        sample = random.sample(data, num_queries)
    else:
        sample = data
        print(f"  Warning: dev set has only {len(data)} queries, using all")

    # Save sample
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SAMPLE_FILE, "w") as f:
        json.dump(sample, f, indent=2)

    # Print statistics
    db_ids = set(q["db_id"] for q in sample)
    print(f"  Sampled: {len(sample)} queries across {len(db_ids)} databases")
    print(f"  Saved to: {SAMPLE_FILE}")
    print(f"  Random seed: {seed}")

    # Distribution by database
    from collections import Counter
    db_counts = Counter(q["db_id"] for q in sample)
    print(f"\n  Top 10 databases by query count:")
    for db_id, count in db_counts.most_common(10):
        print(f"    {db_id}: {count}")

    return sample


def verify_setup():
    """Verify that all required files are in place."""
    print("\n=== Verifying setup ===")
    
    checks = [
        (BIRD_DEV_JSON, "Dev JSON"),
        (BIRD_DB_DIR, "Database directory"),
    ]

    all_ok = True
    for path, label in checks:
        exists = os.path.exists(path)
        status = "✓" if exists else "✗"
        print(f"  {status} {label}: {path}")
        if not exists:
            all_ok = False

    if os.path.exists(BIRD_DB_DIR):
        db_count = sum(
            1 for d in os.listdir(BIRD_DB_DIR)
            if os.path.isdir(os.path.join(BIRD_DB_DIR, d))
        )
        print(f"    Found {db_count} database directories")

    if SAMPLE_FILE.exists():
        with open(SAMPLE_FILE) as f:
            sample = json.load(f)
        print(f"  ✓ Sample file: {SAMPLE_FILE} ({len(sample)} queries)")
    else:
        print(f"  ✗ Sample file: {SAMPLE_FILE} (run create_sample)")
        all_ok = False

    if all_ok:
        print("\n  All checks passed. Ready to run evaluation.")
    else:
        print("\n  Some checks failed. Run: python setup_data.py")

    return all_ok


def main():
    print("=" * 60)
    print("BIRD-SQL Dataset Setup")
    print("=" * 60)

    # Step 1: Download
    download_bird_sql()

    # Step 2: Create sample
    create_sample()

    # Step 3: Verify
    verify_setup()


if __name__ == "__main__":
    main()
