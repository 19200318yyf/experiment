"""Extract Subject1 Activity1 Camera1 zips into dataset/camera/."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CAMERA_DIR, DATASET_DIR


def main():
    for trial in (1, 2, 3):
        zpath = DATASET_DIR / f"Subject1Activity1Trial{trial}Camera1.zip"
        out_dir = CAMERA_DIR / f"Camera1_Subject1_Activity1_Trial{trial}"
        if not zpath.exists():
            print(f"skip missing {zpath.name}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(out_dir)
        n = len(list(out_dir.glob("*.png")))
        print(f"extracted {zpath.name} -> {out_dir} ({n} png)")


if __name__ == "__main__":
    main()
