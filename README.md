# 开放词汇遥感目标检测

本项目面向遥感影像中的开放词汇目标检测，基于 LAE-DINO 检测框架完成了 DIOR 光学遥感场景的适配与推理工具建设。用户可用文本提示词指定待检目标，无需将类别固定在训练时的标签集合中。

项目提供普通影像推理、大幅面影像滑窗推理、地理空间矢量导出，以及 DIOR/DOTA 标注向 COCO 格式转换的工具。

## 已实现能力

- 文本提示驱动的开放词汇目标检测
- 面向 DIOR 的 20 类光学遥感配置与训练数据定义
- 单张影像推理与结果可视化
- 大幅面影像滑窗推理，并按类别执行 NMS 合并重叠窗口结果
- GeoTIFF 等带坐标影像的检测结果导出为 ESRI Shapefile；普通影像则以像素坐标导出
- DOTA 风格四点标注转换为 COCO 水平框标注，内置 DIOR、DOTA v1/v1.5/v2 类别表

## 项目结构

```text
.
├── inference.py                         # 单张影像推理
├── inference_sliding.py                 # 大图滑窗推理
├── geo_export.py                        # Shapefile 导出
├── geospatial_requirements.txt          # 地理空间导出依赖
├── best.pth                             # 本地最佳检测权重（不纳入 Git）
├── weights/
│   └── bert-base-uncased/               # 本地 BERT 语言模型
└── mmdetection_lae/
    ├── configs/lae_dino/
    │   └── lae_dino_swin-t_finetune_DIOR_optical.py
    └── tools/dataset_converters/
        └── dota_txt_to_coco.py
```

## 运行条件

- Python 3.8 或兼容版本
- NVIDIA GPU 与匹配的 PyTorch/CUDA 环境（推荐）
- 已安装并以可编辑模式安装 `mmdetection_lae`
- 本地 BERT 语言模型：`weights/bert-base-uncased/`
- 检测权重：`best.pth`

`best.pth` 是检测模型权重；模型构建时仍会从 `weights/bert-base-uncased/` 加载语言编码器，因此两者都需要保留。预训练检查点 `checkpoints/lae_dino_swint_lae1m-28ca3a15.pth` 不参与当前两个推理脚本的加载。

## 环境安装

请先按本机 CUDA 版本安装匹配的 PyTorch。然后在项目根目录执行：

```powershell
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
pip install -e .\mmdetection_lae
pip install -r .\mmdetection_lae\requirements\multimodal.txt
pip install opencv-python numpy
pip install -r geospatial_requirements.txt
```

下载 BERT 基础模型到指定目录：

```powershell
huggingface-cli download google-bert/bert-base-uncased --local-dir weights/bert-base-uncased
```

推理脚本会使用本地 BERT，并启用 Hugging Face 离线模式。

## 单张影像推理

```powershell
python inference.py `
  --image .\data\example.jpg `
  --weights .\best.pth `
  --texts "airplane . ship . vehicle . bridge . harbor . storage tank" `
  --score-thr 0.3 `
  --device cuda:0 `
  --out-dir .\outputs
```

主要参数：

| 参数 | 说明 |
| --- | --- |
| `--image` | 输入影像路径，必填。 |
| `--weights` | 检测权重路径；建议显式指定 `./best.pth`。 |
| `--texts` | 类别提示词，以 ` . ` 分隔。 |
| `--score-thr` | 置信度阈值，默认 `0.3`。 |
| `--device` | 推理设备，默认 `cuda:0`。 |
| `--out-dir` | 可视化与矢量结果输出目录，默认 `outputs`。 |
| `--shp-path` | 可选，指定 Shapefile 的 `.shp` 输出路径。 |

输出包括标注后的 `*_detected.jpg`，以及 `.shp`、`.shx`、`.dbf`、`.cpg` 文件；带坐标参考的输入影像还会生成 `.prj`。

## 大幅面影像滑窗推理

对分辨率较大的遥感影像，使用滑动窗口减少缩放带来的小目标损失：

```powershell
python inference_sliding.py `
  --image .\data\large_image.tif `
  --weights .\best.pth `
  --texts "airplane . ship . vehicle . bridge . harbor . storage tank" `
  --tile-size 1024 `
  --overlap 200 `
  --score-thr 0.3 `
  --nms-thr 0.5 `
  --out-dir .\outputs
```

窗口内检测框会转换回原图坐标，并以类别为单位执行 NMS。`--tile-size`、`--overlap` 和 `--nms-thr` 可依据影像分辨率与目标尺度调整。

## 地理空间结果导出

两个推理脚本均会自动调用 `geo_export.py`：

- 对含 CRS 的 GeoTIFF 等栅格，检测框会由像素坐标转换至原始地图坐标系，并写入 `.prj`。
- 对不含地理参考的 JPG/PNG，Shapefile 使用像素坐标，不生成 `.prj`。
- 属性表包含检测编号、类别、得分、像素框坐标和源影像名称。

如不需要默认位置，可使用 `--shp-path .\outputs\result.shp` 指定输出。

## 数据准备与标注转换

转换 DOTA 风格的 `x1 y1 ... x4 y4 class difficult` 文本标注为 COCO 水平框：

```powershell
python mmdetection_lae/tools/dataset_converters/dota_txt_to_coco.py `
  --images .\data\DIOR\train\images `
  --annotations .\data\DIOR\train\labelTxt `
  --output .\data\DIOR_dota_format\train\annotations_hbb.json `
  --dataset dior
```

支持的 `--dataset` 值：`dior`、`dota-v1`、`dota-v1.5`、`dota-v2`。未知类别默认会中断转换；如需跳过，加入 `--skip-unknown`。

DIOR 训练配置默认的数据目录结构如下：

```text
data/DIOR_dota_format/
├── train/
│   ├── images/
│   └── annotations_hbb.json
└── val/
    ├── images/
    └── annotations_hbb.json
```

可通过环境变量 `DIOR_DATA_ROOT` 覆盖默认数据目录。

## 配置与权重

默认推理配置为：

```text
mmdetection_lae/configs/lae_dino/lae_dino_swin-t_finetune_DIOR_optical.py
```

它适配 DIOR 的 20 个类别，并可在推理时用 `--texts` 覆盖为任意目标提示词。若更换权重，请确保其网络结构与该配置匹配；否则应同时通过 `--config` 指定对应配置。

## 注意事项

- `best.pth`、BERT 模型、数据集和推理输出均被 Git 忽略，不会随代码仓库推送。
- Windows PowerShell 的多行命令使用反引号 `` ` ``；也可改为单行执行。
- 带地理坐标的栅格导出依赖 `rasterio`；Shapefile 写出依赖 `pyshp`。
- 当前导出的是水平检测框，不是旋转框或实例分割边界。

## 许可证

本项目采用仓库根目录 [LICENSE](LICENSE) 中的许可证。
