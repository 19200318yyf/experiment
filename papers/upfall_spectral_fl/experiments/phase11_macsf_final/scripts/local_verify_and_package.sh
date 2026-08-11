#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON:-python3}"

$PYTHON_BIN "$SCRIPT_DIR/build_phase11_queues.py"
$PYTHON_BIN "$SCRIPT_DIR/preflight_phase11.py" --write-manifests
$PYTHON_BIN -m py_compile \
  papers/upfall_spectral_fl/code/proposed/fusion_models.py \
  papers/upfall_spectral_fl/code/revision/unified_runner.py \
  "$SCRIPT_DIR"/*.py
if command -v bash >/dev/null 2>&1; then
  for script in "$SCRIPT_DIR"/*.sh; do bash -n "$script"; done
fi

git_cmd=(git -c "safe.directory=$ROOT")
release_id="phase11_macsf_final_$(date +%Y%m%d-%H%M%S)_$(${git_cmd[@]} rev-parse --short HEAD)"
release_dir="$PHASE_DIR/releases/$release_id"
mkdir -p "$release_dir"
tarball="$PHASE_DIR/releases/$release_id.tar.gz"
tar --exclude='*/runs/*' --exclude='*/logs/*' --exclude='*/summaries/*' \
  --exclude='*/figures/*' --exclude='*/state/*' --exclude='*/releases/*' \
  --exclude='*/__pycache__/*' -czf "$tarball" \
  papers/upfall_spectral_fl/code/proposed/fusion_models.py \
  papers/upfall_spectral_fl/code/revision/unified_runner.py \
  papers/upfall_spectral_fl/experiments/phase11_macsf_final
sha256sum "$tarball" > "$tarball.sha256"
cat > "$release_dir/release_manifest.json" <<EOF
{
  "release_id": "$release_id",
  "git_commit": "$(${git_cmd[@]} rev-parse HEAD)",
  "tarball": "$(basename "$tarball")",
  "sha256_file": "$(basename "$tarball.sha256")",
  "formal_training_started_locally": false,
  "training_jobs_in_recommended_profile": 110
}
EOF
echo "$tarball"
echo "$tarball.sha256"
echo "$release_dir/release_manifest.json"
