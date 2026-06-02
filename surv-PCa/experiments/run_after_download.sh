#!/bin/bash
# 下载完成后执行：重提取ResNet50特征（n=50）并重跑H1/H2消融
# 用法: conda run -n pca4 bash experiments/run_after_download.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/../logs"
mkdir -p "$LOG_DIR"

echo "========================================================"
echo "  Post-download pipeline: expand to n=50"
echo "  Started: $(date)"
echo "========================================================"

# ── Step 1: 提取ResNet50特征 (覆盖wsi_features.npz, n≈50) ──────
echo ""
echo "[1/3] Running ResNet50 feature extraction on all selected patients..."
cd "$SCRIPT_DIR/.."
python experiments/phase2_wsi_preprocessing.py 2>&1 | tee "$LOG_DIR/resnet50_n50.log"

# ── Step 2: 重跑 H1 (modality ablation) ────────────────────────
echo ""
echo "[2/3] Running H1 modality ablation (n=50, 10×5-fold)..."
python experiments/phase2_wsi_experiments.py 2>&1 | tee "$LOG_DIR/h1_repeated_n50.log"

# ── Step 3: 重跑 H2 (fusion ablation) ──────────────────────────
echo ""
echo "[3/3] Running H2 fusion ablation (n=50, 10×5-fold)..."
python experiments/phase4_h2_fusion_ablation.py 2>&1 | tee "$LOG_DIR/h2_repeated_n50.log"

echo ""
echo "========================================================"
echo "  All done. Results in experiments/results/"
echo "  Finished: $(date)"
echo "========================================================"
