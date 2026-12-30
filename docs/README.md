# V7 与仓库的对应关系

[小组答辩 PPT V7](眼底异常检测_小组答辩PPT_V7.pptx) 第 5 页将空域对齐和颜色归一化分别与各自的参考图对比，并列出有效视野内的 RGB 均值。文稿实际有 18 张。删除过一页后，原页脚仍以 19 为总数，实际第 12 至 18 页对应原标号 13 至 19。PowerPoint 的缩略图序号可直接使用。

最后一页记录了课程提交时的 ZIP、50 个文件和当时的验收脚本。这些描述只对应历史交付。Git 仓库不需要 ZIP，按根目录 [README](../README.md) 安装后执行以下命令。

|原文用途|仓库根目录命令|
|---|---|
|原图示例| `python demo.py` |
|替换盘符示例并指定输出| `python demo.py core/sample/IDRiD_01.jpg --out outputs` |
|核对权重、示例和逐图表| `python verify.py` |
|重放历史 455 张的第六项，需本地补充数据| `python evaluate.py --group all --mode pca --strict` |
|从原图运行全部病灶样本，需五组图像及标注| `python evaluate.py --group all` |

V7 的结果对应历史评测。附录的三库权重 DSH.pth 在仓库中沿用文件名 `core/data/vessel/model/vessel_seg_ft512_best.pth`。可查 [三库微调日志](../评测/DSH.csv)、[八组对照](../评测/下游对照.csv)、[漏检分解](../评测/漏检分解.csv) 和 [本次原图复跑](../评测/原图复跑_CUDA.csv)。复跑的环境差异见仓库说明。

当前文件 SHA-256 为 `e62be507790c2b4da643cefb289ee3ae935de1a4d7de7f559bd553c0d6812f1d`。
