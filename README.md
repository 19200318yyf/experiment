# FL-FD experiment repository

## 本论文实验主工作区

本仓库包含多套历史复现与探索代码。当前论文唯一主工作区为
[`papers/upfall_spectral_fl/`](papers/upfall_spectral_fl/)，新实验、协议清单、结果分析和论文作图均以该目录为准。

- 实验与作图规划：[`docs/RESEARCH_AND_EXPERIMENT_PLAN.md`](papers/upfall_spectral_fl/docs/RESEARCH_AND_EXPERIMENT_PLAN.md)
- 代码结构与命名规范：[`docs/CODE_STRUCTURE.md`](papers/upfall_spectral_fl/docs/CODE_STRUCTURE.md)
- 协议说明：[`docs/PROTOCOL.md`](papers/upfall_spectral_fl/docs/PROTOCOL.md)
- 当前新增实验阶段：[`experiments/phase9_method_refinement/`](papers/upfall_spectral_fl/experiments/phase9_method_refinement/)

无需数据即可运行的仓库自检：

```bash
python papers/upfall_spectral_fl/scripts/validate_repository.py
```

根目录下的 `data_processing.py`、`run_experiment.py`、`model.py` 等文件属于下述
FL-FD 历史复现管线，不作为当前论文所提方法的实现入口。

## FL-FD 历史复现

PyTorch reproduction of:

Pian Qi, Diletta Chiaro, and Francesco Piccialli, *FL-FD: Federated learning-based fall detection with multimodal data fusion*, Information Fusion (2023). [Paper](https://www.sciencedirect.com/science/article/pii/S1566253523002063/)

Official repo: [MODAL-UNINA/Federated-Learning-based-Fall-Detection-with-Multimodal-Data-Fusion](https://github.com/MODAL-UNINA/Federated-Learning-based-Fall-Detection-with-Multimodal-Data-Fusion)

## Environment (isolated venv)

All commands use the project virtual environment only (does not modify system Python):

```bash
cd /home/shaokun/FL-FD
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset (UP-Fall)

The GitHub repo does **not** include UP-Fall data. Download manually:

1. Follow [HAR-UP DataBaseDownload](https://github.com/jpnm561/HAR-UP/tree/master/DataBaseDownload/)
2. Place files under:
   - `dataset/CompleteDataSet.csv`
   - `dataset/camera/` (Camera1 / Camera2 frame folders)

Check status:

```bash
.venv/bin/python scripts/download_upfall.py --check --instructions
```

For **pipeline testing only** (not paper numbers), generate synthetic data:

```bash
.venv/bin/python scripts/download_upfall.py --generate-synthetic --force
```

## Reproduction pipeline

```bash
# 1. Preprocess (GAF + camera fusion, 5 input modes)
.venv/bin/python data_processing.py --mode all

# 2. Build 15 FL clients per task/mode
.venv/bin/python build_client_data.py --mode all

# 3. Single experiment (example: 11-class, TS+C1, 10 runs)
.venv/bin/python run_experiment.py --task multiclass --mode TS+C1 --runs 10

# 4. Binary fall detection (100 rounds by default)
.venv/bin/python run_experiment.py --task binary --mode TS+C2 --runs 10
```

### Input modes

| Mode | Description |
|------|-------------|
| `TS+C1` | Sensor GAF + Camera 1 |
| `TS+C2` | Sensor GAF + Camera 2 |
| `TS` | Sensor GAF only (3rd channel zero) |
| `C1` | Camera 1 RGB frame |
| `C2` | Camera 2 RGB frame |

### Background training (long runs)

```bash
# One experiment in background
bash scripts/run_background.sh multiclass TS+C1 10

# Check status / logs
bash scripts/status.sh

# Full paper grid (5 modes × 2 tasks × 10 runs, **one job at a time**)
nohup bash scripts/run_all_experiments.sh 10 > logs/run_all_sequential.log 2>&1 &
echo $! > logs/run_all_sequential.pid
```

Stop a job: `kill $(cat logs/multiclass_TS+C1.pid)`

Results: `outputs/results.csv`, per-run JSON under `outputs/`.

## Project layout

```
FL-FD/
  .venv/                 # virtual environment
  config.py              # constants
  data_processing.py     # UP-Fall → fused 70×70 images
  build_client_data.py   # per-subject FL client datasets
  model.py               # 3-layer CNN
  fedavg.py              # FedAvg server/client
  run_experiment.py      # CLI for binary/multiclass + multi-run stats
  scripts/
    download_upfall.py
    run_background.sh
    run_all_experiments.sh
    status.sh
    prepare_and_run.sh
  dataset/               # UP-Fall data (not in git)
  outputs/processed/     # Train/Test pickles per mode
  logs/                  # background job logs
```

## Paper targets (real UP-Fall data required)

| Task | Best mode | Paper accuracy |
|------|-----------|----------------|
| Binary fall detection | TS+C2 | 99.927% |
| 11-class activity recognition | TS+C1 | 89.769% |

Synthetic data validates the pipeline only; replace with real UP-Fall for paper-level metrics.
