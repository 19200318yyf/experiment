"""Check UP-Fall dataset availability and generate minimal synthetic data for pipeline testing."""
import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from config import ALL_SUBJECTS, CAMERA_DIR, DATASET_DIR, EXCLUDED_SUBJECTS, SENSOR_CSV, TIME_STEPS


def dataset_status():
    csv_ok = SENSOR_CSV.exists() and SENSOR_CSV.stat().st_size > 1000
    camera_ok = CAMERA_DIR.exists() and any(CAMERA_DIR.rglob("*.jpg")) or any(CAMERA_DIR.rglob("*.png"))
    return {"sensor_csv": csv_ok, "camera_frames": camera_ok, "ready": csv_ok and camera_ok}


def print_download_instructions():
    print(
        """
UP-Fall dataset is NOT bundled with the GitHub repo.

Manual download steps:
1. Open https://github.com/jpnm561/HAR-UP/tree/master/DataBaseDownload
2. Follow the registration / download instructions for UP-Fall (HAR-UP)
3. Place files under:
   dataset/CompleteDataSet.csv
   dataset/camera/...  (Camera1/Camera2 frame folders)

Expected layout (flexible naming, digits encode Subject/Activity/Trial):
  dataset/CompleteDataSet.csv
  dataset/camera/Camera1/Subject01/Activity01/Trial01/*.jpg
  dataset/camera/Camera2/Subject01/Activity01/Trial01/*.jpg

After download, run:
  .venv/bin/python data_processing.py --mode all
  .venv/bin/python build_client_data.py --mode all
"""
    )


def generate_synthetic_data(subjects=None, activities=11, trials=3, frames=TIME_STEPS):
    """Create minimal synthetic UP-Fall-like data to validate the pipeline."""
    subjects = subjects or ALL_SUBJECTS
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    CAMERA_DIR.mkdir(parents=True, exist_ok=True)

    header = "Timestamp,placeholder\n\n"
    rows = []
    start = datetime(2020, 1, 1, 0, 0, 0)
    rng = np.random.default_rng(42)

    for subject in subjects:
        for activity in range(1, activities + 1):
            for trial in range(1, trials + 1):
                folder_c1 = CAMERA_DIR / f"Camera1_Subject{subject}_Activity{activity}_Trial{trial}"
                folder_c2 = CAMERA_DIR / f"Camera2_Subject{subject}_Activity{activity}_Trial{trial}"
                folder_c1.mkdir(parents=True, exist_ok=True)
                folder_c2.mkdir(parents=True, exist_ok=True)

                for frame_idx in range(frames):
                    ts = start + timedelta(milliseconds=55 * frame_idx)
                    # Timestamp + 45 data columns; Subject/Activity/Trial at file indices 43/44/45.
                    data_cols = [float(rng.normal()) for _ in range(42)]
                    data_cols.extend([float(subject), float(activity), float(trial)])
                    row = ts.strftime("%Y-%m-%dT%H:%M:%S.%f") + "," + ",".join(f"{v:.6f}" for v in data_cols)
                    rows.append(row)

                    arr = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
                    Image.fromarray(arr).save(folder_c1 / f"frame_{frame_idx:04d}.jpg")
                    Image.fromarray(arr).save(folder_c2 / f"frame_{frame_idx:04d}.jpg")

    with open(SENSOR_CSV, "w", encoding="utf-8") as f:
        f.write(header)
        f.write("\n".join(rows))

    print(f"Synthetic dataset written to {DATASET_DIR}")
    print(f"Subjects={subjects}, activities={activities}, trials={trials}, frames={frames}")


def main():
    parser = argparse.ArgumentParser(description="UP-Fall dataset helper")
    parser.add_argument("--check", action="store_true", help="Check dataset availability")
    parser.add_argument("--instructions", action="store_true", help="Print manual download steps")
    parser.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Generate minimal synthetic data for pipeline testing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force synthetic generation even if dataset appears present",
    )
    args = parser.parse_args()

    if args.instructions or (not args.check and not args.generate_synthetic):
        print_download_instructions()

    status = dataset_status()
    if args.check or args.generate_synthetic:
        print("Dataset status:", status)

    if args.generate_synthetic:
        if status["ready"] and not args.force:
            print("Real dataset detected; skip synthetic generation (use --force to overwrite).")
        else:
            generate_synthetic_data()
            print("Re-check:", dataset_status())


if __name__ == "__main__":
    main()
