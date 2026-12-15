# UrbanFusion Perception

用完整街景特征和环境信息预测城市感知。输入为 Place Pulse 2.0 的街景、卫星、OSM、POI 四组预计算特征，输出为整洁、压抑、美观、安全、活力、富裕六项评分。默认模型 **Mix10** 使用冻结的 UrbanFusion、八个并行子空间和按感知维度拟合的非负组合。推理不需要坐标、训练样本库或目标城市标签。

| 模型 | 七城跨城留出 | 源地区空间留出 |
|:--|--:|--:|
| 官方特征 + Ridge | 17.610 | 17.335 |
| 第八阶段组合 | 21.837 | 20.964 |
| 单模型 `urban8` | 22.100 | 21.170 |
| 三模型等权 `equal` | 22.156 | 21.172 |
| **完整组合 `full`** | **22.200** | **21.210** |

指标为六项平均 R² × 100。模型使用 40 城的感知标签训练，在 9 个开发城市选择轮次和组合权重。七个评估城市的标签只用于评分。相对上一阶段的差值为 +0.363 分，城市内空间块配对 95% 区间为 [0.283, 0.448]。这些数据曾用于探索性研究。完整组合包含额外任务头，增益不能全部归给骨干。

![分组实验与配对区间](results/results.png)

## 快速开始

使用 Python 3.12 和已登录此私有仓库的 GitHub CLI。从仓库根目录执行以下命令。首次下载约 157 MiB，五个文件会按仓库中的 SHA-256 清单校验。也可从 [v1.0.0 私有发布页](https://github.com/c-miz/urbanfusion-perception/releases/tag/v1.0.0) 手动下载五个 `.pt` 文件至 `weights/`，再运行不带 `--download` 的校验命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tools.weights --download
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

已有兼容的 PyTorch 2.6.0 环境也可直接使用。默认在 CPU 上运行，下例在当前目录的 `data/pp2.h5` 上预测前 128 行。去掉 `--limit 128` 可处理所有行。输出路径应为新文件。

```powershell
python -m perception.predict data/pp2.h5 runs/predictions.csv --limit 128
```

可选参数为 `--device cuda`、`--batch 256`、`--variant equal` 或 `--variant urban8`。CSV 首列为 H5 中从零开始的行号。H5 数据与逐地点标签不随代码分发。

## Python 接口

```python
import h5py
import torch
from perception import CityPerception, OUTCOMES

model = CityPerception("weights", variant="full").eval()
with h5py.File("data/pp2.h5", "r") as h:
    keys = ["SVI", "sentinel2", "OSM", "POI"]
    batch = [torch.as_tensor(h[k][:32], dtype=torch.float32) for k in keys]

scores = model(*batch)                 # [32, 6]
z = model(*batch, features=True)       # [32, 768]，来自 Urban8 子空间
print(OUTCOMES, scores.shape, z.shape)
```

各输入必须按地点对齐，维度依次为 768、384、2304、384。模型使用 PP2-M 对应版本的预计算向量。压抑维度保留原量表方向。此接口专用于 T4 四种环境模态齐全的情形。

## 项目结构和验证

[方法与实验说明](EXPERIMENTS.md)包含最后阶段训练、等预算对照与适用范围。[训练入口](perception/train.py)可固定前期模型，使用本地标签重新拟合五个并行预测头及最终组合。

- [模型组合](perception/model.py)、[并行子空间](perception/parallel.py)、[四模态骨干](perception/backbone.py)和[本地校准](perception/calibration.py)。
- [分项结果](results/transfer_tasks.csv)、[城市结果](results/transfer_cities.csv)、[组合权重](results/weights.csv)和[等规模轮换验证](results/budget_rotation_resampling.csv)。
- [权重导出](tools/export.py)和[逐点复核](tools/compare.py)用于已有原实验工作区。普通推理只需此仓库与私有发布的权重。

基于 [DominikM198/UrbanFusion](https://github.com/DominikM198/UrbanFusion/tree/2ce43cee4a562bfcaefb9ef825b669ab6eedf2c1) 的预计算特征实现。上游许可见 [LICENSE.urbanfusion](LICENSE.urbanfusion)。请按数据集与模型原始许可使用相应资源。
