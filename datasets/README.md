# 数据准备与核验

完整工作目录含 `datasets/local/`。Git 默认忽略整个 local 目录。公开清单 [files.csv](files.csv) 包含 6,581 个数据文件的相对路径、字节数和 SHA-256。[supplement.csv](supplement.csv) 另列 511 个本地补充文件，含折外模型、回放输入、微调起点及原始实现留档。不要将这两类文件数当作图像数。

## 导入

先从下表对应来源取得所需的版本，按来源要求申请访问并解包。在仓库根目录执行命令。下例假定已解包到当前目录的同级文件夹 `downloads`。导入按字节数和 SHA-256 复制匹配的文件，不依赖源文件名，不覆盖已有内容。可传多个源目录，也可直接按清单放置。

```sh
python data.py --import-from ../downloads --group dev review ddr new extra
python data.py --group dev review ddr new extra
python evaluate.py --group sample
```

只运行一组时只需准备这一组。示例检查全部原始数据和本地补充材料的命令如下。

```sh
python data.py
python data.py --include-local
```

`--data` 指向含各分组子目录的根目录。也可设置环境变量 `RETINA_DATA`。显式参数优先，默认位置按脚本目录解析。例子中的相对参数从当前工作目录解析。

```sh
python data.py --data ../my_data --import-from ../downloads --group extra
python evaluate.py --data ../my_data --group extra
```

若缺文件，先检查下载版本、扩展名背后的实际编码和标注者。导入脚本会列出前 8 个缺失或不符的相对路径。任意转码、缩放和重新保存都可能改变哈希。清单用于识别完全一致的文件，不能从哈希还原图像。部分原件来自课程资料，公开版本可能无法逐字节对应。

## 来源和用途

|组名|原始数据和版本|本实验使用范围|
|---|---|---|
|loc|[IDRiD](https://idrid.grand-challenge.org/Home/) 课程版 Training a and b 及两份中心坐标 CSV|413 张，排除参考图 261，309 张开发、103 张留出|
|onh|[ONHSD 相关研究](https://pubmed.ncbi.nlm.nih.gov/14964569/) 的 ONH Hunter 课程文件|99 张 BMP。按 ONHUsed.mat 选择 90 张，使用 Clinicians 中的中心和 24 条半径。无本地 points.csv 时需另装 scipy 读取 MAT|
|ref|课程参考图|几何和颜色参考图共 2 张，运行所需副本在 core/src/transform_images/figures|
|drive|[DRIVE](https://drive.grand-challenge.org/DRIVE/)|20 张训练、20 张测试，第一标注者 GIF|
|stare|[STARE](https://cecas.clemson.edu/~ahoover/stare/) 课程版|20 张与 Adam Hoover 标注。先解开 TAR 和内部 gzip，保留 .ppm 与 .ah.ppm|
|hrf|[HRF](https://www5.cs.fau.de/research/data/fundus-images/index.html)|45 张 JPG 及 TIFF 血管掩膜|
|chase|[CHASE_DB1 固定版本](https://github.com/playyalp1/CHASE_DB1/tree/1d1e9beb61f5e63fce3e3de3954ddcbf5db00a38)|14 人 28 眼，保留两名标注者的 PNG|
|pca|[EyePACS 分级](https://www.kaggle.com/c/diabetic-retinopathy-detection/data)、[ctmedtech 预处理图](https://huggingface.co/datasets/ctmedtech/EYEPACS)、[EyeQ](https://github.com/HzFu/EyeQ)、[IDRiD](https://idrid.grand-challenge.org/Home/)|2,866 张 EyePACS 和 134 张 IDRiD。按 [normal.csv](normal.csv) 的 0 至 2999 顺序处理|
|dev、review|[MedOtter IDRiD](https://huggingface.co/datasets/MedOtter/IDRiD) 分割集与课程版 Training c|开发 54 张，复核 27 张。四类标签分别存放在 MA、HE、EX、SE|
|ddr、new、extra|[DDR 发布页](https://github.com/nkicsl/DDR-dataset)、[固定版本](https://huggingface.co/datasets/ctmedtech/DDR-dataset/tree/50541319cfcdc963e3edc8b15508bc822d6b3ab5/lesion_segmentation)、[点击坐标](https://github.com/tim-murphy/dr_feature_localisation/blob/4b26716e8eff36a42b10dae3740d0b1603a6adb2/coordinates_dr.csv)|test 225 张、val 149 张、train 固定选取 48 张。注意原始测试标注目录有 tet 的拼写，导入后统一为 ddr|

[划分.csv](划分.csv) 记录了三库的文件名、折号和解码摘要。D、S、H 对应 DRIVE 训练、STARE、HRF，T 仅用于 DRIVE 测试。全量模型使用 85 张。STARE、HRF 折外评测使用另存的五份模型，均排除了相应折本轮微调数据。

EyePACS 使用约 1024 像素的预处理版。要求双眼 DR 等级为 0、入选眼 EyeQ 为 Good，每人最多一眼。IDRiD 选用 DR 和 DME 均为 0 的分级图，含官方分级训练 100 张和测试 34 张。这些图属于正常候选。不能再把后 34 张计作本项目独立测试。

## 容易影响复现的细节

- 开发集推理读取 `dev/inference/*.jpg`。去重历史清单使用 `dev/images/*.png`。[配对核对表](dev_inputs.csv) 记录 54 对图在 Pillow RGB 解码下全部相同。OpenCV 读取不同编码可能产生亮度差，复跑时不能随意换用 PNG。复核集读取 `review/images/*.png`，DDR 读取各组的 `images/*.jpg`。
- 标注居中补方后使用 OpenCV 的 INTER_NEAREST_EXACT 缩到 512。历史 IDRiD 计分还要限制在有效视野内。DDR 直接使用补方后的标注。掩膜标签只参与评测。
- [原图摘要](图像摘要.csv) 按原筛查顺序记录 4,150 条图像记录，[去重表](筛查记录.csv) 按字节全同或同尺寸 RGB 逐像素全同识别出 4,040 张不同图。JPG 和 PNG 双版本未重复计数。相似图不剔除。开发组去掉 01、02、03 和 28 后剩 50 张。
- `local/replay` 内含历史 455 张的填充后绿色通道、视野、变换矩阵和预测，以及新增 48 张的预测。它们用于独立核对投影和计分。仅获取原始公开数据时请选择默认 raw 模式。
- `local/vessel_start.pth` 是本轮微调之前的特定权重，已记录 SHA-256。不能用当前三库模型替代。没有这一文件时仍可用正式权重推理和准备 PCA 输入。
