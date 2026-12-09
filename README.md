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
