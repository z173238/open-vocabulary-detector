#!/bin/bash
set -e
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate s2p5090cu128

echo "=== Installing required pip packages ==="

# Install mmcv from pre-built wheels (CUDA 12.1 wheels work with CUDA 12.8)
python -m pip install mmcv==2.2.0 -f "https://download.openmmlab.com/mmcv/dist/cu121/torch2.5/index.html" 2>&1 | tail -5

echo "=== Installing huggingface_hub ==="
python -m pip install huggingface_hub 2>&1 | tail -5

echo "=== Installing mmdet requirements ==="
cd /home/ubuntu/workspace/LAE-DINO-main/mmdetection_lae
python -m pip install -r requirements/runtime.txt 2>&1 | tail -5
python -m pip install -r requirements/multimodal.txt 2>&1 | tail -5
python -m pip install -r requirements/optional.txt 2>&1 | tail -5
python -m pip install emoji ddd-dataset 2>&1 | tail -5

echo "=== Installing mmdetection_lae ==="
python -m pip install -v -e . 2>&1 | tail -15

echo "=== DONE ==="
python -c "import mmcv; print('mmcv:', mmcv.__version__)"
python -c "import mmengine; print('mmengine:', mmengine.__version__)"
python -c "import mmdet; print('mmdet:', mmdet.__version__)"
python -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.version.cuda)"
