"""离线提取 Camera1 骨架序列（MediaPipe PoseLandmarker，2D 关节点）。"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import urllib.request
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from constants import ALIGN_STEPS, ALL_SUBJECTS
from paths import DATA_DIR, MANIFEST_DIR, SKELETON_FEATURE_SPEC_VERSION
from sensor_io import list_camera_frame_paths, norm_key
from skeleton_io import NUM_JOINTS, preprocess_pose_sequence, uniform_sample_indices

MODEL_URLS = {
    0: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    1: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    2: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}
# 本地已有模型时可跳过下载（按 complexity 映射 lite/full/heavy 文件名）
LOCAL_MODEL_FALLBACKS = {
    0: [
        Path(__file__).resolve().parents[2] / "data/features/skeleton_mediapipe_pose_v1/models/pose_landmarker_lite.task",
        Path.home() / "mdpi2025/Fall_Multimodal-main/datasets/upfall/pose_landmarker_lite.task",
    ],
    1: [
        Path(__file__).resolve().parents[2] / "data/features/skeleton_mediapipe_pose_v1/models/pose_landmarker_full.task",
        Path.home() / "mdpi2025/Fall_Multimodal-main/datasets/upfall/pose_landmarker_lite.task",
    ],
    2: [
        Path(__file__).resolve().parents[2] / "data/features/skeleton_mediapipe_pose_v1/models/pose_landmarker_heavy.task",
        Path.home() / "mdpi2025/Fall_Multimodal-main/datasets/upfall/pose_landmarker_lite.task",
    ],
}


def get_git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
        return out.decode().strip()[:12]
    except Exception:
        return "unknown"


def load_manifest_events(trials: set[str] | None = None) -> list[dict]:
    events: dict[str, dict] = {}
    for fname in ["events_dev_v1.jsonl", "events_final_v1.jsonl"]:
        path = MANIFEST_DIR / fname
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if trials is not None and str(row.get("trial")) not in trials:
                    continue
                if int(row.get("subject", 0)) not in ALL_SUBJECTS:
                    continue
                events[row["event_id"]] = row
    return list(events.values())


def ensure_pose_model(model_complexity: int, model_dir: Path) -> Path:
    """返回 PoseLandmarker .task 模型路径；优先本地缓存，再尝试下载。"""
    model_dir.mkdir(parents=True, exist_ok=True)
    names = {0: "pose_landmarker_lite.task", 1: "pose_landmarker_full.task", 2: "pose_landmarker_heavy.task"}
    model_path = model_dir / names[model_complexity]
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    for fallback in LOCAL_MODEL_FALLBACKS.get(model_complexity, []):
        if fallback.exists() and fallback.stat().st_size > 0:
            print(f"使用本地模型: {fallback}")
            return fallback
    url = MODEL_URLS[model_complexity]
    print(f"下载姿态模型 complexity={model_complexity} -> {model_path}")
    try:
        import ssl
        from urllib.request import Request, urlopen

        ctx = ssl.create_default_context()
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, context=ctx, timeout=300) as resp:
            model_path.write_bytes(resp.read())
    except Exception as exc:
        raise RuntimeError(
            f"无法下载姿态模型且本地无缓存: {model_path}\n"
            f"请将 pose_landmarker_lite.task 放到 {model_dir}\n"
            f"原始错误: {exc}"
        ) from exc
    return model_path


def create_pose_landmarker(model_path: Path):
    try:
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks.python.core import base_options as base_options_module
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
    except ImportError as exc:
        print(
            "缺少 mediapipe。请先安装：\n"
            f"  {sys.executable} -m pip install mediapipe "
            "-i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    options = PoseLandmarkerOptions(
        base_options=base_options_module.BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return PoseLandmarker.create_from_options(options), Image, ImageFormat


def extract_one_event(landmarker, Image, ImageFormat, frame_paths: list[Path], sample_indices: np.ndarray) -> np.ndarray | None:
    """返回原始关节序列 [T, J, 3]，坐标为归一化图像坐标 + 置信度。"""
    if not frame_paths:
        return None
    joints = np.zeros((len(sample_indices), NUM_JOINTS, 3), dtype=np.float32)
    for t, j in enumerate(sample_indices):
        path = frame_paths[min(int(j), len(frame_paths) - 1)]
        img = imageio.imread(path)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        if img.shape[-1] == 4:
            img = img[..., :3]
        mp_image = Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(img))
        result = landmarker.detect(mp_image)
        if not result.pose_landmarks:
            continue
        landmarks = result.pose_landmarks[0]
        for ji, lm in enumerate(landmarks):
            if ji >= NUM_JOINTS:
                break
            joints[t, ji, 0] = lm.x
            joints[t, ji, 1] = lm.y
            joints[t, ji, 2] = getattr(lm, "visibility", getattr(lm, "presence", 1.0))
    if (joints[..., 2] > 0.01).sum() == 0:
        return None
    return joints


def extract_features(
    output_dir: Path,
    trials: set[str] | None = None,
    model_complexity: int = 1,
):
    model_path = ensure_pose_model(model_complexity, output_dir / "models")
    landmarker, Image, ImageFormat = create_pose_landmarker(model_path)
    spec = {
        "feature_spec_version": SKELETON_FEATURE_SPEC_VERSION,
        "extractor": "mediapipe_pose_landmarker",
        "model_complexity": model_complexity,
        "model_path": str(model_path),
        "num_frames": ALIGN_STEPS,
        "num_joints": NUM_JOINTS,
        "joint_layout": "x,y,confidence",
        "coordinate_space": "normalized_image_2d",
        "git_commit": get_git_commit(),
        "script": str(Path(__file__).resolve()),
        "trials_filter": sorted(trials) if trials else "all",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "feature_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)

    cache: dict[str, dict] = {}
    rows = load_manifest_events(trials=trials)
    failed = 0
    try:
        for i, row in enumerate(rows):
            eid = row["event_id"]
            key = norm_key(row["subject"], row["activity"], row["trial"])
            paths = list_camera_frame_paths(key)
            if not paths:
                failed += 1
                continue
            idx = uniform_sample_indices(len(paths), ALIGN_STEPS)
            raw = extract_one_event(landmarker, Image, ImageFormat, paths, idx)
            if raw is None:
                failed += 1
                continue
            processed = preprocess_pose_sequence(raw)
            cache[eid] = {
                "joints": processed["joints"],
                "velocity": processed["velocity"],
                "engineered": processed["engineered"],
                "valid_ratio": processed["valid_ratio"],
                "interp_ratio": processed["interp_ratio"],
            }
            if (i + 1) % 50 == 0:
                print(f"已处理 {i + 1}/{len(rows)}，成功 {len(cache)}，失败 {failed}")
    finally:
        landmarker.close()

    out_path = output_dir / "skeleton_features.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(cache, f)
    print(f"完成：{len(cache)}/{len(rows)} 事件 -> {out_path}")
    print(f"检测失败事件数：{failed}")


def main():
    parser = argparse.ArgumentParser(description="离线提取 UP-Fall Camera1 骨架特征")
    parser.add_argument(
        "--output-dir",
        default=str(DATA_DIR / "features" / "skeleton_mediapipe_pose_v1"),
    )
    parser.add_argument(
        "--trials",
        default="1,2",
        help="仅处理指定 trial，逗号分隔；默认 1,2（试点阶段）",
    )
    parser.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2])
    args = parser.parse_args()
    trials = None if args.trials.lower() == "all" else {t.strip() for t in args.trials.split(",")}
    extract_features(Path(args.output_dir), trials=trials, model_complexity=args.model_complexity)


if __name__ == "__main__":
    main()
