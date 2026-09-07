"""本论文工作区路径（自包含，不依赖其他论文目录）。"""
from pathlib import Path

# papers/upfall_spectral_fl/
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
# FL-FD 根目录（仅用于只读 dataset/）
FLFD_ROOT = WORKSPACE_ROOT.parents[1]
DATASET_DIR = FLFD_ROOT / "dataset"

MANIFEST_DIR = WORKSPACE_ROOT / "manifest"
DATA_DIR = WORKSPACE_ROOT / "data"
DOCS_DIR = WORKSPACE_ROOT / "docs"
EXPERIMENTS_DIR = WORKSPACE_ROOT / "experiments"
CODE_DIR = WORKSPACE_ROOT / "code"

PROTOCOL_DEV = "protocol_dev_v1"
PROTOCOL_FINAL = "protocol_final_v1"

# label_schema_v2：Fall=1，独立目录，不覆盖 v1
PROTOCOL_DEV_V2 = "protocol_dev_v2_fallpos"
PROTOCOL_FINAL_V2 = "protocol_final_v2_fallpos"
LABEL_SCHEMA_V2 = "fall_positive_v2"
POSITIVE_LABEL_V2 = 1

PHASE5_DIR = EXPERIMENTS_DIR / "phase5_baselines"
PHASE5_RUNS_DIR = PHASE5_DIR / "runs"
PHASE5_LOGS_DIR = PHASE5_DIR / "logs"
PHASE5_PIDS_DIR = PHASE5_DIR / "pids"
PHASE5_JOBS_DIR = PHASE5_DIR / "jobs"
PHASE5_SUMMARIES_DIR = PHASE5_DIR / "summaries"

# UPU 统一实验协议（UPFall Unified Protocol v1）
PROTOCOL_CANONICAL_DEV = PROTOCOL_DEV_V2
PROTOCOL_CANONICAL_FINAL = PROTOCOL_FINAL_V2
RUN_PROFILE_UNIFIED = "r50lin_v2fp"  # 50 轮 · Linear · dev_v2 · Accuracy 选模
# 修正 q_cv（归一化复交叉频谱）后的 UPU 重跑
RUN_PROFILE_QCV_NORM = "r50lin_qcvnorm_v2fp"
RUN_PROFILE_QCV_NORM_FINAL = "r50lin_qcvnorm_finalv2"

# 实验 6.14 复现：50 轮 + Linear 头 + dev_v1 + 11 类按 Accuracy 选模
PHASE6_614_DIR = EXPERIMENTS_DIR / "phase6_614_replicate"
PHASE6_614_RUNS_DIR = PHASE6_614_DIR / "runs"
PHASE6_614_LOGS_DIR = PHASE6_614_DIR / "logs"
PHASE6_614_PIDS_DIR = PHASE6_614_DIR / "pids"
PHASE6_614_JOBS_DIR = PHASE6_614_DIR / "jobs"
PHASE6_614_SUMMARIES_DIR = PHASE6_614_DIR / "summaries"

PHASE7_UNIFIED_DIR = EXPERIMENTS_DIR / "phase7_unified"
PHASE7_UNIFIED_RUNS_DIR = PHASE7_UNIFIED_DIR / "runs"
PHASE7_UNIFIED_LOGS_DIR = PHASE7_UNIFIED_DIR / "logs"
PHASE7_UNIFIED_JOBS_DIR = PHASE7_UNIFIED_DIR / "jobs"
PHASE7_UNIFIED_SUMMARIES_DIR = PHASE7_UNIFIED_DIR / "summaries"

PHASE8_SUPPLEMENT_DIR = EXPERIMENTS_DIR / "phase8_supplement"
PHASE8_SUPPLEMENT_RUNS_DIR = PHASE8_SUPPLEMENT_DIR / "runs"
PHASE8_SUPPLEMENT_LOGS_DIR = PHASE8_SUPPLEMENT_DIR / "logs"
PHASE8_SUPPLEMENT_JOBS_DIR = PHASE8_SUPPLEMENT_DIR / "jobs"

CORRECTED_CS_DIR = EXPERIMENTS_DIR / "corrected_cross_spectrum"
CORRECTED_CS_RUNS_DIR = CORRECTED_CS_DIR / "runs"
CORRECTED_CS_LOGS_DIR = CORRECTED_CS_DIR / "logs"
CORRECTED_CS_JOBS_DIR = CORRECTED_CS_DIR / "jobs"
CORRECTED_CS_PIDS_DIR = CORRECTED_CS_DIR / "pids"

# 方法凝练：归一化直接注入、频域描述消融与真实单模态对照。
METHOD_REFINEMENT_DIR = EXPERIMENTS_DIR / "phase9_method_refinement"
METHOD_REFINEMENT_RUNS_DIR = METHOD_REFINEMENT_DIR / "runs"
METHOD_REFINEMENT_LOGS_DIR = METHOD_REFINEMENT_DIR / "logs"
METHOD_REFINEMENT_JOBS_DIR = METHOD_REFINEMENT_DIR / "jobs"
METHOD_REFINEMENT_PIDS_DIR = METHOD_REFINEMENT_DIR / "pids"
RUN_PROFILE_METHOD_REFINEMENT = "r50lin_refine_v2fp"

# phase5 默认短训配置标签（用于 run 目录命名，避免与 614 复现混淆）
RUN_PROFILE_R5MLP_V2FP = "r5mlp_v2fp"
RUN_PROFILE_R50LIN_DEVV1 = "r50lin_devv1"

FEATURE_SPEC_VERSION = "mobilenet_v2_imagenet_v1_rgb32_v1"
SKELETON_FEATURE_SPEC_VERSION = "mediapipe_pose_v1_c1_rgb32_v1"


def heldout_protocol_dir(eval_protocol: str, fold: int) -> str:
    """返回 held-out 协议数据目录名。"""
    if eval_protocol == "heldout_b0":
        return f"protocol_heldout_b0_fold{fold}_v2_fallpos"
    if eval_protocol == "heldout_b1":
        return f"protocol_heldout_b1_fold{fold}_v2_fallpos"
    raise ValueError(f"未知 held-out 协议: {eval_protocol}")


def strict_heldout_protocol_dir(fold: int) -> str:
    if fold not in range(5):
        raise ValueError("strict held-out fold must be in 0..4")
    return f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
