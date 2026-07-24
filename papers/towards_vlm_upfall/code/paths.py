"""Towards VLM UPFall 工作区路径（自包含，共享只读 dataset/manifest）。"""
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
FLFD_ROOT = WORKSPACE_ROOT.parents[1]
SPECTRAL_ROOT = WORKSPACE_ROOT.parent / "upfall_spectral_fl"
DATASET_DIR = FLFD_ROOT / "dataset"

MANIFEST_DIR = WORKSPACE_ROOT / "manifest"
if not MANIFEST_DIR.exists():
    MANIFEST_DIR = SPECTRAL_ROOT / "manifest"

CODE_DIR = WORKSPACE_ROOT / "code"
DATA_DIR = WORKSPACE_ROOT / "data"
DOCS_DIR = WORKSPACE_ROOT / "docs"
EXPERIMENTS_DIR = WORKSPACE_ROOT / "experiments"

CAPTION_DIR = DATA_DIR / "captions"
SFT_DIR = DATA_DIR / "sft"
GEMINI_CAPTION_V1 = WORKSPACE_ROOT / "upfall_structured_train_gemini_v1.jsonl"

PROTOCOL_DEV_V2 = "protocol_dev_v2_fallpos"
LABEL_SCHEMA_V2 = "fall_positive_v2"
POSITIVE_LABEL_V2 = 1
REPRO_MODE = "adapted_upfall"

EVENTS_DEV_V2 = MANIFEST_DIR / "events_dev_v2_fallpos.jsonl"

PHASE0_RUNS_DIR = EXPERIMENTS_DIR / "phase0_smoke" / "runs"
PHASE1_RUNS_DIR = EXPERIMENTS_DIR / "phase1_zeroshot" / "runs"
PHASE2_RUNS_DIR = EXPERIMENTS_DIR / "phase2_zeroshot_11class" / "runs"
PHASE3_RUNS_DIR = EXPERIMENTS_DIR / "phase3_sft_binary" / "runs"
PHASE4_RUNS_DIR = EXPERIMENTS_DIR / "phase4_sft_11class" / "runs"
CHECKPOINTS_DIR = EXPERIMENTS_DIR / "checkpoints"
LOCAL_QWEN2VL = CHECKPOINTS_DIR / "hf_cache" / "Qwen" / "Qwen2-VL-2B-Instruct"
LOCAL_MINICPM = CHECKPOINTS_DIR / "hf_cache" / "OpenBMB" / "MiniCPM-V-2_6"
SUMMARIES_DIR = EXPERIMENTS_DIR / "summaries"
JOBS_DIR = EXPERIMENTS_DIR / "jobs"
SCRIPTS_DIR = EXPERIMENTS_DIR / "scripts"

ALIGN_STEPS = 32
SEEDS_SFT = (42, 43, 44)


def runs_dir_for_tier(tier: str) -> Path:
    """按实验阶段返回 runs 目录。"""
    mapping = {
        "zeroshot": PHASE1_RUNS_DIR,
        "smoke": PHASE0_RUNS_DIR,
        "adapted_sft": PHASE3_RUNS_DIR,
    }
    return mapping.get(tier, PHASE1_RUNS_DIR)
