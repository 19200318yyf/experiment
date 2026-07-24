#!/usr/bin/env python3
"""解压 upfall 目录中的 Camera1.zip，输出到 dataset/camera，解压成功后删除 zip。"""
import argparse
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CAMERA_DIR

ZIP_PATTERN = re.compile(
    r"Subject(\d+)Activity(\d+)Trial(\d+)Camera1\.zip$",
    re.IGNORECASE,
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def log(msg, log_file=None):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def dest_folder(camera_dir, subject, activity, trial):
    return camera_dir / f"Camera1_Subject{subject}_Activity{activity}_Trial{trial}"


def count_images(folder):
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def extract_zip(zip_path, dest, log_file=None):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"损坏的 zip 条目: {bad}")
        members = [m for m in zf.namelist() if not m.endswith("/")]
        zf.extractall(dest)
    extracted = count_images(dest)
    if extracted < 1:
        raise RuntimeError(f"解压后无图片文件: {dest}")
    if extracted < len(members):
        log(f"  警告: zip 内 {len(members)} 个文件，目录内 {extracted} 张图片", log_file)
    return extracted


def find_camera1_zips(upfall_root):
    return sorted(upfall_root.rglob("*Camera1.zip"))


def main():
    parser = argparse.ArgumentParser(description="解压 upfall Camera1 数据并删除 zip")
    parser.add_argument(
        "--upfall-root",
        default="/home/shaokun/upfall",
        help="upfall 数据集根目录",
    )
    parser.add_argument(
        "--camera-dir",
        default=str(CAMERA_DIR),
        help="解压目标目录（FL-FD dataset/camera）",
    )
    parser.add_argument(
        "--log-file",
        default=str(ROOT / "logs" / "unzip_camera1.log"),
        help="日志文件路径",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅列出待处理 zip，不实际解压",
    )
    args = parser.parse_args()

    upfall_root = Path(args.upfall_root)
    camera_dir = Path(args.camera_dir)
    log_file = Path(args.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    if not upfall_root.is_dir():
        log(f"错误: upfall 目录不存在: {upfall_root}", log_file)
        sys.exit(1)

    zips = find_camera1_zips(upfall_root)
    log(f"找到 {len(zips)} 个 Camera1.zip，目标目录: {camera_dir}", log_file)

    ok, skip, fail = 0, 0, 0
    for idx, zip_path in enumerate(zips, start=1):
        match = ZIP_PATTERN.search(zip_path.name)
        if not match:
            log(f"[{idx}/{len(zips)}] 跳过（无法解析文件名）: {zip_path}", log_file)
            fail += 1
            continue

        subject, activity, trial = match.groups()
        dest = dest_folder(camera_dir, subject, activity, trial)
        existing = count_images(dest)

        if existing >= 10:
            log(
                f"[{idx}/{len(zips)}] 已存在 {existing} 张图片，跳过解压: {dest.name}",
                log_file,
            )
            if not args.dry_run and zip_path.exists():
                zip_path.unlink()
                log(f"  已删除 zip: {zip_path}", log_file)
            skip += 1
            continue

        if args.dry_run:
            log(f"[{idx}/{len(zips)}] 待解压: {zip_path} -> {dest}", log_file)
            continue

        try:
            n = extract_zip(zip_path, dest, log_file)
            zip_path.unlink()
            ok += 1
            log(
                f"[{idx}/{len(zips)}] 完成: {zip_path.name} -> {dest.name} ({n} 张)，已删 zip",
                log_file,
            )
        except Exception as exc:
            fail += 1
            log(f"[{idx}/{len(zips)}] 失败: {zip_path} -> {exc}", log_file)

    log(f"解压结束: 成功={ok}, 跳过={skip}, 失败={fail}", log_file)
    if fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
