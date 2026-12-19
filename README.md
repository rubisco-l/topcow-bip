# TopCoW 脑血管分割与三维重建

BIP 大作业。当前流程用 TopCoW 2024 病例 001 的 CTA 和 MRA 演示三维去噪、互信息配准、Frangi 增强、分割、定量评价和血管重建。实验使用官方 ROI，病例 001 用于检查流程和展示方法。

## 准备环境

建议 Python 3.12。在仓库根目录执行以下命令（macOS/Linux）。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境。

## 准备病例 001

从 [TopCoW 官方数据发布页](https://zenodo.org/records/15692630) 获取数据。将以下六个文件放在仓库的 `data/TopCoW2024_sample/` 下，保留子目录与文件名。数据集的使用条件以发布方随包的许可为准。

```text
data/TopCoW2024_sample/
├── imagesTr/
│   ├── topcow_ct_001_0000.nii.gz
│   └── topcow_mr_001_0000.nii.gz
├── cow_seg_labelsTr/
│   ├── topcow_ct_001.nii.gz
│   └── topcow_mr_001.nii.gz
└── roi_loc_labelsTr/
    ├── topcow_ct_001.txt
    └── topcow_mr_001.txt
```

## 运行

```bash
python scripts/run_topcow_001.py
python scripts/reconstruct_topcow_001.py
```

| 入口 | 用途与输出 |
| --- | --- |
| `scripts/run_topcow_001.py` | 运行双模态实验。在 `results/topcow_001_pipeline/` 生成指标 JSON、配准变换、掩膜、网格、骨架和过程图 |
| `scripts/reconstruct_topcow_001.py` | 用参考标注对比 ROI 裁剪前后的表面。在 `results/topcow_001/` 生成 NIfTI、PLY、静态对比图和交互 HTML |
| `scripts/plot_topcow_001.py` | 前一个实验入口调用的绘图模块 |

## 小组协作

从 `main` 创建个人分支，提交代码后开 Pull Request，并注明改动对应的数据范围、参数和验证结果。原始影像、标注及运行产物保存在本地的 `data/` 和 `results/`，由 Git 忽略。

## 第五步 · 完整多类别标注的血管定量

本分支附带 [TopCoW 2024 官方训练标注](annotations/TopCoW2024)，可直接运行第五步。原始影像仍按上文另行准备。旧脚本使用 data/ 下的样本目录。第五步使用完整标注，避免用 ROI 截断的中心线测长度。

数据由 TopCoW Challenge Organizers 发布，来源为 [TopCoW Training Data and External Testsets](https://doi.org/10.5281/zenodo.15692630) 中的 TopCoW2024_Data_Release.zip，所有者为苏黎世大学医院神经科。非商业使用须注明作者、标题与链接，商业使用须事先获得所有者许可。请保留[许可](annotations/TopCoW2024/License.txt)和[原始说明及论文引用](annotations/TopCoW2024/README.txt)。仓库只收录 001–090、131–165 的 CTA/MRA 分割、ROI、前后循环图标签，共 125 对。没有上传扫描影像或外部测试集。

在仓库根目录运行以下命令。其他病例通过 --case 指定。

```bash
python scripts/step5_features.py --case 001
```

输出位于 results/step5/001/。在浏览器打开 vessels.html，拖动旋转，双击图例单独观察血管，使用 Paths 查看主路径，悬停读取直径。overview.png 为同尺度静态图。CTA 和 MRA 分别处于各自原生 RAS 毫米空间，未配准。两种标注的覆盖范围可能不同，不能直接将差值解释为个体解剖变化。

| 表格 | 含义 |
| --- | --- |
| vessels.csv | 各模态 13 类。annotated=0 表示标注中没有该类别，测量留空。体积为全类体素数乘仿射线性部分行列式绝对值。components 为 26 邻域连通块数。 |
| centerlines_ras.csv | 各主路径的有序物理坐标和局部直径。选最大连通块，三维细化，按实际距离构建 26 邻域骨架图，取端点间最长的最短路径。无有效端点对时不估长度。 |
| angles.csv | BA 与双侧 ICA 末端的子支夹角估计。以各子支接触母支的体素质心为起点，取最近端点沿主路径 5 mm 处为方向点。接触缺失、起点偏离端点超过 5 mm 或路径过短时留空。 |

length_mm 为主路径弧长，chord_mm 为端点直线距离，tortuosity 为两者之比。路径不包含全部侧支。skeleton_ends 和 junction_clusters 是最大块骨架端点数和度数至少 3 的相邻体素簇数，可能受骨架伪分支影响。直径取单类掩膜内部到最近背景体素中心的物理距离的两倍，按路径点统计均值、中位数及第 10、90 百分位。细血管、类别交界和离散骨架会引入偏差。

这是利用真实类别计算特征的实验。变异识别需另用二值掩膜与拓扑图作输入，用 antpos_edges_labelsTr 的 YML 作为评价依据，避免把真实类别作为预测特征。
