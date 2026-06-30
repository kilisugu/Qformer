#!/bin/bash
# Setup script for Loss Ablation Studies
set -e
cd "$(dirname "$0")"

echo "=== Loss Ablation Studies Setup ==="

# 1. Create virtual environment (optional)
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Tip: Consider using a virtual environment: python -m venv venv && source venv/bin/activate"
fi

# 2. Install Python dependencies
echo "[1/2] Installing Python dependencies..."
pip install -r requirements.txt

# 3. Build deformable attention ops (optional, for faster training)
echo "[2/2] Building deformable attention ops (optional)..."
if python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    cd models/ops && pip install -e . 2>/dev/null || echo "  (Ops build skipped - will use standard attention fallback)"
    cd ../..
else
    echo "  (CUDA not available - skipping ops build, using standard attention)"
fi

echo ""
echo "=== Setup complete ==="
echo "Run: python train.py --data_root /path/to/dataset"
echo "Or:  ./run_ablation.sh"
