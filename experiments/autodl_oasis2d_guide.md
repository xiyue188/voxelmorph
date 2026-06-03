# AutoDL OASIS 2D Reproduction Guide

## 推荐购买配置

用于两周内的 VoxelMorph 复现，优先选择：

```text
计费方式: 按量计费
GPU: NVIDIA RTX 3090 24GB, 1 张。如果 3090 没库存，看下一节备用 GPU。
镜像: PyTorch 2.x + CUDA 11.8/12.1 + Python 3.10/3.11
硬盘: 2D OASIS 默认容量通常够；如果计划跑 3D，准备 50GB 左右更稳
```

不要一开始买 A100/H800/多卡。当前任务的瓶颈不是卡不够强，而是数据、脚本、指标和解释链路是否稳定。

## 3090 没库存时怎么选

当前阶段是 OASIS 2D 复现，不是完整 3D 大实验，所以不必死等 3090。

优先级：

```text
第一档: RTX 4090 24GB, RTX A5000 24GB
第二档: RTX 3080Ti 12GB, RTX A4000 16GB, RTX 4080 16GB
第三档: RTX 3060 12GB, RTX 2080Ti 11GB, V100 16GB
```

选择原则：

```text
能选 24GB 就选 24GB: 后面尝试 3D preliminary 更从容
只做 2D baseline: 12GB/16GB 完全够
预算紧张: 3060 12GB/2080Ti 11GB 也能跑，只是慢一些
不要选 CPU 实例做正式训练
不要为了 2D 复现买 A100/H800
```

不同显存推荐命令：

```bash
# 24GB, 例如 4090 / A5000 / 3090
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001

# 12GB-16GB, 例如 3080Ti / A4000 / 4080
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 4 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001

# 8GB-11GB 或者训练时 OOM
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 2 \
  --image-size 96 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001
```

如果报 CUDA out of memory，按这个顺序降：

```text
batch-size: 8 -> 4 -> 2 -> 1
image-size: 128 -> 96 -> 64
integration-steps: 7 -> 0
```

注意：`steps` 影响训练时间，不主要影响显存。

## 创建实例

官网：

```text
https://www.autodl.com/
```

进入控制台后：

```text
我的实例 -> 租用新实例 -> 按量计费 -> 搜索可用 GPU -> GPU 数量 1 -> PyTorch 镜像 -> 创建
```

如果 RTX 3090 全没了，按顺序搜索：

```text
4090
A5000
3080Ti
A4000
4080
3060
2080Ti
V100
```

实例状态变成“运行中”后就开始计费，不用时及时关机。

## 上传代码

推荐方式 1：如果代码已经在 GitHub：

```bash
cd /root
git clone <你的仓库地址> voxelmorph
cd voxelmorph
```

推荐方式 2：如果代码只在本地：

在 Windows 本地 PowerShell 的仓库根目录打包：

```powershell
Compress-Archive -Path .\voxelmorph,.\experiments,.\scripts,.\tests,.\README.md,.\setup.py,.\pyproject.toml,.\citations.bib -DestinationPath .\voxelmorph_autodl.zip -Force
```

然后在 AutoDL JupyterLab 上传 `voxelmorph_autodl.zip` 到 `/root`，在 AutoDL 终端解压：

```bash
cd /root
mkdir -p voxelmorph
unzip voxelmorph_autodl.zip -d voxelmorph
cd voxelmorph
```

## 配置环境

先检查 GPU：

```bash
nvidia-smi
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda:", torch.version.cuda)
PY
```

安装依赖。为了避免覆盖 AutoDL 镜像自带的 GPU 版 PyTorch，安装本仓库时使用 `--no-deps`：

```bash
pip install -U pip
pip install nibabel matplotlib scipy scikit-image tqdm h5py
pip install "git+https://github.com/adalca/neurite.git@dev"
pip install -e . --no-deps
```

验证：

```bash
python - <<'PY'
import torch, voxelmorph as vxm
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
print("vxm:", vxm.__version__)
PY
```

## 下载正式 OASIS 2D 数据

在仓库根目录：

```bash
mkdir -p data
cd data
wget -c https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/neurite-oasis.2d.v1.0.tar
tar -xf neurite-oasis.2d.v1.0.tar
cd ..
```

检查数据：

```bash
find data -name slice_norm.nii.gz | head
find data -name slice_norm.nii.gz | wc -l
```

能找到很多 `slice_norm.nii.gz` 后再训练。

## 跑 debug 版

先只跑 20 step，确认数据路径、GPU、保存结果都正常：

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 20 \
  --batch-size 2 \
  --image-size 128 \
  --save-every 10 \
  --out-dir outputs/oasis2d_debug
```

检查输出：

```bash
ls outputs/oasis2d_debug
cat outputs/oasis2d_debug/summary.json
```

重点看：

```text
panel.png
loss_curve.png
flow_quiver.png
summary.json
```

## 跑正式 baseline

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001
```

## 跑正则消融

保持其他参数相同，只改 `lambda-smooth`：

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.001 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_lam0001

python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.1 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_lam01
```

## 跑 integration 对比

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 7 \
  --save-every 100 \
  --out-dir outputs/oasis2d_int7_lam001
```

## 下载结果

训练结束后把结果打包：

```bash
zip -r oasis2d_results.zip \
  outputs/oasis2d_debug \
  outputs/oasis2d_baseline_lam001 \
  outputs/oasis2d_lam0001 \
  outputs/oasis2d_lam01 \
  outputs/oasis2d_int7_lam001
```

然后用 JupyterLab 下载 `oasis2d_results.zip`，或用 scp 下载。

## 省钱规则

1. 代码调试、看图、下载结果时，不需要 GPU，可以关机或用无卡模式。
2. 跑训练时再正常 GPU 开机。
3. 训练结束立刻关机。
4. 没把结果下载回来之前，不要释放/删除实例。
5. 长命令建议写日志：

```bash
python experiments/train_oasis2d.py \
  --data-root data \
  --steps 1000 \
  --batch-size 8 \
  --image-size 128 \
  --lambda-smooth 0.01 \
  --integration-steps 0 \
  --save-every 100 \
  --out-dir outputs/oasis2d_baseline_lam001 \
  > outputs/oasis2d_baseline_lam001.log 2>&1
```

查看日志：

```bash
tail -f outputs/oasis2d_baseline_lam001.log
```

## PPT 应该使用哪些结果

正式 PPT 只使用真实 OASIS 2D 的输出：

```text
outputs/oasis2d_baseline_lam001/panel.png
outputs/oasis2d_baseline_lam001/loss_curve.png
outputs/oasis2d_baseline_lam001/flow_quiver.png
outputs/oasis2d_baseline_lam001/summary.json
```

fake data 和 synthetic smoke 只能作为“工程验证”或“入门闭环”，不能当正式 OASIS 结果。
