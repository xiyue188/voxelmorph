#!/bin/bash
# AutoDL 上配置本项目的 VoxelMorph 复现实验环境。
#
# 推荐镜像：PyTorch 2.x + CUDA 12.x。AutoDL 镜像通常已预装 GPU 版
# torch，因此默认不重装 torch，避免把 CUDA 版覆盖成 CPU 版。
#
# 用法：
#   cd /root/autodl-tmp/voxelmorph
#   bash setup_autodl.sh

set -e

echo "==> Python / CUDA check"
python -V
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY

echo "==> Install scientific and image dependencies"
pip install -U pip
pip install scikit-image h5py scipy nibabel matplotlib tqdm tensorboard ipywidgets jupyter

echo "==> Install neurite dev branch and local package"
pip install "git+https://github.com/adalca/neurite.git@dev"
pip install -e . --no-deps

echo "==> Import check"
python - <<'PY'
import torch
import voxelmorph as vxm
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
print("voxelmorph:", getattr(vxm, "__version__", "unknown"))
PY

echo "==> OASIS 2D data"
mkdir -p data
cat <<'EOF'
下载 Neurite-OASIS 2D:

  cd data
  wget -c https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/neurite-oasis.2d.v1.0.tar
  tar -xf neurite-oasis.2d.v1.0.tar
  cd ..
  find data -name slice_norm.nii.gz | wc -l

预期数量：414
EOF

echo "==> Ready. Example training command:"
cat <<'EOF'
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 7 \
  --out-dir outputs/oasis2d_int7_lam001
EOF
