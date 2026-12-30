# 眼底图像预处理与 PCA 异常检测

上海交通大学 · 数字图像处理大作业二  
小组成员　付裕龙、马铭源、陈邑、张璧成  
项目整理　付裕龙（524030910061）

从一张彩色眼底照片出发，定位视盘和黄斑，完成配准、颜色归一化、血管分割与填充。最后对绿色通道做一次 90 维 PCA 背景重构，按绝对残差和局部对比度筛选异常候选。输出为 512 × 512 二值掩膜和叠加图。仅供课程实验，不能根据候选点判断是否患病。

[实验原理与历史结果](EXPERIMENT.md) · [V7 答辩演示](docs/眼底异常检测_小组答辩PPT_V7.pptx) · [V7 页码与命令更正](docs/README.md) · [数据来源和导入](datasets/README.md) · [逐图评测](评测/)

## 直接运行

Git 版本包含正式权重、两张配准与颜色参考图、一个演示样本和逐图评测表。跑示例不需要另下载数据集。已验证 Windows x64、Python 3.12.7。建议新建虚拟环境，在仓库根目录执行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe demo.py
```

下文的 `python` 指虚拟环境中的 Python。可继续使用上面的完整命令路径。Linux 用户可将解释器路径换成 `.venv/bin/python`。其他平台未实机验证。[CPU 环境记录](environment-cpu.txt) 给出了本次安装的完整版本。使用 NVIDIA 显卡时可另建环境安装 `requirements-cuda.txt`，批量程序支持 `--cuda`。默认 demo 始终用 CPU。

`verify.py` 检查 [SHA256SUMS](SHA256SUMS) 中的模型、配置、数据清单、PPT 和评测表，从逐图计数重算汇总，再在临时目录运行示例并比对最终掩膜的像素摘要。显示 `PASS` 表示通过。要保留中间图，请运行 `demo.py`。

|默认示例 IDRiD_01|参考值|
|---|---:|
|阈值筛选后的候选像素|1,618|
|视觉筛选后的候选像素|757|
|逆映射后的候选像素|815|

在 `输出/IDRiD_01/` 查看 `course_overlay.png`、`course.png`、各步图像和 `info.json`。再次运行会创建带序号的新目录。自选输入可将下例的路径换为一张或多张眼底图。

```sh
python demo.py core/sample/IDRiD_01.jpg --out outputs
python evaluate.py
```

第二条命令只从随附的 503 条历史逐图记录重算指标，并核对去重子集。无需原图，不会重新推理。

## 从数据复现

完整本地目录中的 `datasets/local/` 约 2.59 GB，已被 Git 排除。克隆仓库后需要按 [数据说明](datasets/README.md) 取得相应原图和标签。代码不依赖本机盘符或上级实验目录。数据可放在默认目录，也可通过 `--data` 或 `RETINA_DATA` 指定外部目录。

|目标|运行命令|需要的材料|
|---|---|---|
|检查导入的数据| `python data.py --group dev review ddr new extra` |五组病灶数据|
|抽查 7 张原图| `python evaluate.py --group sample` |五组中指定的图像及四类标注|
|单独复跑 IDRiD 复核集| `python evaluate.py --group review` |review 组|
|复跑全部 503 张| `python evaluate.py --group all --cuda` |五组病灶数据。CPU 可删除 --cuda|
|核对任务 1 至 5| `python stages.py --cuda` |定位、ONHSD 和四个血管库，STARE 与 HRF 需五折权重|
|单独核对独立血管库| `python stages.py --group chase` |CHASE_DB1 及两套标注|
|重新计算第六项| `python evaluate.py --group all --mode pca --strict` |455 张历史预处理输入及对应标注|
|从已存预测重新计分| `python evaluate.py --group all --mode masks` |503 张历史预测和原始标注|

批量结果写到 `outputs/` 下的新目录。默认与历史表逐字段比较并列出差异。指定 `--strict` 后任一字段不一致即返回非零状态。masks 模式始终严格检查。pca 模式没有新增 48 张的中间量，只覆盖历史四组。两种回放模式均读取本地补充材料，定位状态沿用历史记录。

要与本仓库实际运行的 [CUDA 逐图表](评测/原图复跑_CUDA.csv) 逐条比较，在 CUDA 环境中运行以下命令。

```sh
python evaluate.py --group all --cuda --reference cuda --strict
```

## 本次验证结果

在独立虚拟环境和含中文、空格的路径下测试。仅包含 Git 收录文件的本地克隆可在仓库外运行 `verify.py`。默认样本的最终掩膜逐像素相同。将数据另放在仓库外，抽查 7 张原图与本次 CUDA 表一致。

全量原图复跑使用 PyTorch 2.8.0+cu128、RTX 4060 Laptop、OpenCV 4.11.0.86 和 NumPy 1.26.4。只有血管网络在 GPU 上执行。历史评测含不同环境下生成的中间结果，保留两套逐图表供比较。

|组别|图数|历史容差 F1|本次原图容差 F1|历史严格 F1|本次原图严格 F1|计数字段出现差异的图数|
|---|---:|---:|---:|---:|---:|---:|
|IDRiD 开发|54|44.97%|44.96%|32.79%|32.79%|16|
|IDRiD 复核|27|51.99%|51.99%|37.72%|37.72%|8|
|DDR 测试|225|23.47%|23.46%|17.40%|17.39%|51|
|DDR 验证|149|15.31%|15.31%|12.35%|12.35%|31|
|DDR 新增|48|31.92%|31.97%|22.76%|22.79%|8|

- **原图复跑**共 503 张，389 张的所有历史计数字段一致，114 张至少一项有差异。各组容差 F1 最大差约 0.05 个百分点。定位分支、标注总像素和失败状态一致。两份 JPEG 解码时 OpenCV 提示存在额外字节，均可读取且计入评测。原图字节已经核验。不能保证任意平台逐像素相同。
- **阶段核验**从历史绿色通道开始重算 PCA 的 455 张逐图计数全部一致。从保存的预测配合原始标签重算的 503 张也全部一致。两项结果验证了各自的处理阶段。
- **前五项复跑**在 103 张 IDRiD 留出图上，视盘、黄斑、配准误差分别为 3.37、5.25 和 4.13 像素。ONHSD 90 张视盘误差 9.18 像素。DRIVE、STARE、HRF、CHASE 第一标注者的平均 Dice 分别约为 75.97%、71.00%、71.11%、56.50%，模拟填充 MAE 分别为 1.721、2.061、1.374、2.513。更多历史对照见 [EXPERIMENT.md](EXPERIMENT.md)。
- 容差 F1 在 512 网格上双向允许 2 像素偏差，严格 F1 仅统计重合像素。所有图先累计像素计数，再计算指标。去重后的开发集保留 50 张，历史容差 F1 为 44.99%。演示图 IDRiD_01 不计入这 50 张。四组历史数据参与过实验，新增 DDR 同源，不能据此声称患者级独立盲测。

## 训练和核对权重

正式配置使用 DRIVE 20 张、STARE 20 张和 HRF 45 张继续微调血管模型。PCA 使用 2,866 张 EyePACS 和 134 张 IDRiD 正常候选，保留 182,513 个有效位置，90 维累计解释方差 87.72%。残差阈值 10.55，视觉系数 0.1035，外环宽度 2 像素。

```sh
python train_vessel.py
python prepare_pca.py --cuda --out outputs/prepared
python fit_pca.py outputs/prepared
```

1. 微调需要特定的 `vessel_start.pth` 和三库数据，自动选择可用 GPU。输出到新的 `outputs/training/`，不覆盖正式模型。本次完整重跑 80 步，日志与记录一致，92 个模型参数及缓冲张量和正式权重的最大绝对差为 0。另加 `--fold 0` 至 `--fold 4` 分别重建折外模型，供 `stages.py` 使用时把 DSH0.pth 至 DSH4.pth 放入数据根目录的 `folds/`。
2. 准备 PCA 输入默认使用仓库正式血管模型。可用 `--vessel outputs/training/DSH.pth` 指向新模型并另选空输出目录。每张图按固定顺序生成绿色通道和视野。相同配置可断点续跑。
3. `fit_pca.py` 默认与正式基底比较，另存模型使用 `--save outputs/new_pca.npz`。本次核验了全部 3,000 张源图的哈希，实际从前 100 张跑通了预处理与拟合，未重新拟合全量 3,000 张。原始运行条件与本机不同时，均值、有效位置或基底检查可能报告差异。

## 来源和共享范围

- 方法参考陈本智博士论文《基于背景重构的眼底视网膜图像的异常区域检测》及[相关论文](https://doi.org/10.1016/j.neucom.2018.03.023)。视盘和黄斑定位沿用已有权重。本仓库不提供从零训练这些权重的记录。
- 血管网络的结构和权重接口参考 [une-glace / AU3605_FinalPro](https://github.com/une-glace/AU3605_FinalPro/blob/92cd695ba5694d8b2630f8b4e48f4cce1b43a960/models/vessel_seg_net.py)。课程实验使用了该实现，仓库版按通道宽度构建兼容网络。三库微调与评测见 [train_vessel.py](train_vessel.py) 和 [逐步日志](评测/DSH.csv)。上游权重接触过的数据会限制独立性结论。
- 公开前应核实代码、权重、演示图、参考图及 PPT 中素材的再分发权限。仓库没有为第三方材料授予额外许可。请从本目录使用 Git 客户端提交，并先检查 `git status --short`。不要把整个本地文件夹拖进网页上传，也不要强制加入 `datasets/local/`。
