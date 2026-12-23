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

请将官方训练标注解压至 `annotations/TopCoW2024/`，保留 cow_seg_labelsTr、roi_loc_labelsTr、antpos_edges_labelsTr 三个子目录。原始影像仍按上文另行准备。旧脚本使用 data/ 下的样本目录。第五步使用完整标注，避免用 ROI 截断的中心线测长度。

数据由 TopCoW Challenge Organizers 发布，来源为 [TopCoW Training Data and External Testsets](https://doi.org/10.5281/zenodo.15692630) 中的 TopCoW2024_Data_Release.zip，所有者为苏黎世大学医院神经科。非商业使用须注明作者、标题与链接，商业使用须事先获得所有者许可。请保留数据包中的 License.txt 和 README.txt。main 分支仅提供代码，标注和上游优化掩膜需另备。

在仓库根目录运行以下命令。其他病例通过 --case 指定。

```bash
python -m scripts.step5.step5_features --case 001
```

输出位于 results/step5/001/。在浏览器打开 vessels.html，拖动旋转，双击图例单独观察血管，使用 Paths 查看主路径，悬停读取直径。overview.png 为同尺度静态图。CTA 和 MRA 分别处于各自原生 RAS 毫米空间，未配准。两种标注的覆盖范围可能不同，不能直接将差值解释为个体解剖变化。

| 表格 | 含义 |
| --- | --- |
| vessels.csv | 各模态 13 类。annotated=0 表示标注中没有该类别，测量留空。体积为全类体素数乘仿射线性部分行列式绝对值。components 为 26 邻域连通块数。 |
| centerlines_ras.csv | 各主路径的有序物理坐标和局部直径。选最大连通块，三维细化，按实际距离构建 26 邻域骨架图，取端点间最长的最短路径。无有效端点对时不估长度。 |
| angles.csv | BA 与双侧 ICA 末端的子支夹角估计。以各子支接触母支的体素质心为起点，取最近端点沿主路径 5 mm 处为方向点。接触缺失、起点偏离端点超过 5 mm 或路径过短时留空。 |

length_mm 为主路径弧长，chord_mm 为端点直线距离，tortuosity 为两者之比。路径不包含全部侧支。skeleton_ends 和 junction_clusters 是最大块骨架端点数和度数至少 3 的相邻体素簇数，可能受骨架伪分支影响。直径取单类掩膜内部到最近背景体素中心的物理距离的两倍，按路径点统计均值、中位数及第 10、90 百分位。细血管、类别交界和离散骨架会引入偏差。

这是利用真实类别计算特征的实验。变异识别需另用二值掩膜与拓扑图作输入，用 antpos_edges_labelsTr 的 YML 作为评价依据，避免把真实类别作为预测特征。

## MRA 单模态 · 从 Step 3 分割到骨架分段对照

在仓库根目录运行。--data 指向含 imagesTr 和 roi_loc_labelsTr 的目录，评价时需有 cow_seg_labelsTr。只做预测可去掉所有可选开关。--cases 接受多个编号。

```bash
python scripts/run_mra.py --data ../data/TopCoW2024_sample --cases 001 --step1 --intermediate --full --compare
```

- mra_common.py 统一处理 ROI、归一化和物理边距。--step1 额外复现每轴隔点估计 P2/P99.7、0.15 mm 平滑的 MRA 基线。分割从原生 MRA 全部正灰度估计窗口，保留 7/8 mm 外围区域，分别使用 0.35/0.65 mm 平滑。请勿将已裁剪的 Step 1 结果作为原图输入。
- mra_segment.py 和 mra_frangi.py 保留组员 Step 3 的双分支、连通域过滤和背景 P95 × 1.16 收紧算法。--intermediate 可保存归一化图、Frangi 和初始分割。prediction.nii.gz 为官方 ROI 网格，--full 仅在 ROI 外补零。
- --evaluate 只在 ROI 评价。HD95 取两个方向的 95 分位数较大者。--compare 自动开启评价，并调用 step4.py 分别对预测和二值真值建图，step5_branches.py 只负责体积分区与事后类别统计，无拓扑修复。
- 结果在 results/mra/001/。compare.html 支持同步旋转，comparison.png 为静态对照。predicted 和 reference 各有骨架、分段以及事后参考类别统计。编号和颜色独立。topology.csv 的 border_ends 指恰在 ROI 六个面上的端点。coverage.csv 为各参考类被二值预测覆盖的比例，不能用于衡量血管命名准确率。

## Step 4 · 多重图与已优化掩膜

图构建和表面重建沿用王弘晰的 Step4个人任务/export.py。安装 requirements.txt 后在本仓库根目录运行。下列验证命令使用独立输出目录。

```bash
python scripts/run_mra.py --data ../data/TopCoW2024_sample --cases 001 --compare --out results/step4
python scripts/step4.py --package ../Step4个人任务 --cases 028
python scripts/check_step4.py ../Step4个人任务
```

- 对新影像，run_mra.py 的 --step4 只需 MRA 和 ROI，导出 predicted/。--compare 已包含此功能，并另建 reference/。单独的二值掩膜可用 python scripts/step4.py --mask PATH，使用该掩膜自身的 affine，输出 results/step4/custom/。
- 对已优化病例，--package 指向含 step4/predictions.npz 与原始 Notebook 的外部目录。--cases 支持多个编号或 all。按病例导出 before、after、reference 和 changes.csv。读取的是同学已保存的原始与优化结果，按官方 ROI 校验网格后独立建图。001 不在这 105 例中。没有执行 Notebook 或在新病例上自动修补血管。
- 第五步可直接调用 step4.vessel_graph(mask, affine)，按 graph.edges(keys=True, data=True) 遍历，多重边和自环均保留。每条边包含 id、vox、mm、radius_mm、length_mm。step4.reconstruct(mask, affine, folder) 另导出 mask、skeleton、surface.ply、nodes.csv、edges.csv、points.csv 并返回图。
- points.csv 用 edge_id 与 edges.csv 的 id 关联，point 从 0 开始。有序路径、体素下标和半径同步，坐标为 RAS 毫米。边界点可能由裁剪产生，分叉簇质心不一定落在边的首末体素上。多条边可共享端点。001 对照图的 S01 对应边 0，分区值等于边 id 加一。跨图不能用编号直接配对。训练时不要将事后类别统计作为输入。

## Step 5 · 未知血管段聚类

Step 5 的分析、绘图、HTML 模板、对照和检查集中在 scripts/step5/。在仓库根目录以模块方式运行。先按 Step 4 的说明生成 028 的 after/mask.nii.gz。

```bash
python -m scripts.step5.cluster --case 028
```

输出在 results/step5/028/clustering/。features.csv 按 Step 4 的 edge_id 保存未标准化测量值。labels.csv 是事后匹配、覆盖率和各方案簇编号。metrics.csv 计数矩阵按供血主干（ICA、BA）、主要脑动脉（ACA、MCA、PCA、3rd-A2）、交通动脉（Acom、Pcom）排列行，列为簇 1–3。compare.html 可切换特征组。overview_D.png 和 overview.png 对应 D、E，PCA 点的填色表示簇，描边表示参考类别。

A 使用几何，B 加入 ROI 相对位置，C 增加无向主轴，D 增加拓扑与邻接管径比，E 再加截面圆形度及偏心率。去掉两端 1.5 mm 的采样区，未取得有效截面的特征留空，拟合时按列中位数填补。各组单独标准化后用 K-means（K=3，50 次初始化，种子 42）。所有段参与拟合。随后读取官方类别，非背景中心线点按三大类投票，平票或全背景标为未定，仅在参考评价中排除。纯度按原始类别，coarse_purity 按三大类。轮廓系数使用所有段，ARI 和 NMI 无需映射。Macro-F1 在同例最大匹配数的一一映射后计算，只作探索性描述。单病例无法评估跨病例泛化。

旧实验的模块入口包括 scripts.step5.step5_features、scripts.step5.step5_sections、scripts.step5.step5_branches。按此顺序生成 001 结果后可运行 python -m scripts.step5.check_step5 和 python -m scripts.step5.check_sections。

### Step 5 批量实验

在仓库根目录执行下列命令。默认数据包在 ../Step4个人任务，可用 --package 指定。batch_check 还需要上文 028 单例实验的 metrics.csv 作为回归基准。

```bash
python -m scripts.step5.batch_cluster
python -m scripts.step5.batch_check
python -m scripts.step5.batch_plot
```

results/step5/batch105/ 下的 edges.csv 汇总逐段特征和标签，cluster_A 至 E 为各例独立簇编号，loo_A 至 E 的 0、1、2 为供血主干、主要脑动脉、交通动脉。逐例 Z-score 空间内，把其余 104 例每类中心按有该类的病例等权平均，按平方欧氏距离用匈牙利算法给当前病例的三个簇一一命名。每例强制分配一个交通动脉簇，无法自行拒识。聚类不使用标签，命名使用其他病例的标注。

cases.csv 和 summary.csv 中 ARI、NMI 按病例平均。交通动脉精确率、召回率、F1 按段汇总，未定段不评分，阳性病例 F1 分位数仅含有参考阳性段者。communicating.csv 按原始多数类别统计入选交通动脉候选簇的比例。presence.csv 比较官方存在性与候选覆盖，不构成病例诊断。seeds.csv 对比种子 7、19、73 与 42 的分簇 ARI。上游已用这批病例选参，结果仅作探索。

### 交通动脉候选优化

完成 batch_cluster 后运行 python -m scripts.step5.optimize。results/step5/optimized105/ 中 geometry.csv 为额外特征与基线特征，edges.csv 含候选标记。以 RAS 中心线点中位数近似中心，新增横向位置、端点距中线、跨中线、三轴跨度、低分位管径、管径比、两端最粗邻支比及边界标记。此中心并非经配准确认的解剖中线。

summary.csv 的 original 为 D 基线，internal 限两端度数至少 3 且不在边界，narrow 再要求比邻支均值细，rule_only 单独应用这两项。three_extra 为新增特征的逐例三簇，three_gate 再加 internal。以上是固定对照，不随五折划分改变。

base 和 extra 分别用 15 和 26 维特征，每次按患者五折，训练折拟合预处理和 24 个 K-means 簇。以训练折有标签段中交通段占比至少 20% 的簇为候选，属于用标签解释聚类的筛选方法。后缀 _gate 另加 internal。runs.csv 为五个种子同时改变折划分和初始化，summary.csv 主列为种子 42，mean_f1 为五次平均。thresholds.csv 是 extra 的探索性阈值对照。未定段不计入混淆计数。Acom 和左右 Pcom 列为对应交通段入选数，并非病例级诊断。所有结果仅用于开发比较。

### Step 5 交通动脉分型与模糊分类

完成上述 optimize 后，在项目根目录运行

```bash
python -m scripts.step5.fuzzy --repeat
python -m scripts.step5.fuzzy_report
```

Acom 单独建模，左右 Pcom 共享模型，按相对中线的位置区分侧别。Previous 为上一节 extra，仅评估任意交通段（Any）。KM 和 FCM 按分型聚类，Rule 用解剖模糊规则，Hybrid 取 FCM 与规则分数的几何平均。分数未经概率校准。训练折标注用于解释簇，内层三折分别按段级 F1 和病例级平衡准确率选阈值。外层按患者五折，重复五次。段级排除 171 条未定段，病例级取每类最高分，与官方 YML 对照。

results/step5/fuzzy105/ 下 metrics.csv 保存每次结果，summary.csv 和 comparison.png 汇总均值与波动，edges.csv、patients.csv、thresholds.csv 仅对应种子 42。105 例参与过上游优化，结果限于开发集比较。

## Step 5 · 105 例 MRA 七分类复现

在项目根目录按以下顺序运行。除上文的官方标注外，需要小组的 `../Step4个人任务/step4/`，内含 01 开头的原始 Notebook 和 predictions.npz。脚本读取保存的掩膜，不执行 Notebook。预先备份已有输出，同名结果会重写。以下链路从 028 导出开始，不需要运行 001 演示。

```bash
python scripts/step4.py --package ../Step4个人任务 --cases 028
python -m scripts.step5.cluster --case 028
python -m scripts.step5.batch_cluster
python -m scripts.step5.batch_check
python -m scripts.step5.optimize
python -m scripts.step5.fuzzy --repeat
python -m scripts.step5.fuzzy_report
python -m scripts.step5.acom_topology
python -m scripts.step5.seven
python -m scripts.step5.feature_selection
python -m scripts.step5.selection_report
python -m scripts.step5.tune_layers
python -m scripts.step5.tune_report
python -m scripts.step5.expand_layers
python -m scripts.step5.expand_report
python -m scripts.step5.wide_review
```

最终以 `results/step5/expand105/` 中 Wide 列为 B 组。summary.csv 汇总七分类、交通段筛选和病例判断。parameters.csv 记录各折所选参数。review/028.html 显示第 42 号随机种子下的折外预测，review/confusion.csv 含全部及按标注覆盖率分组的混淆计数，分析时请用 group=all 读取全组。

七类为 ICA、BA、ACA、MCA、PCA、Acom、Pcom。先按病例划分外层五折，训练折内三折按 Macro-F1 选参，重复五次。训练折标注参与 Fisher 筛选及簇命名。B 组沿用 tune105 每折已有配置，逐层追加 28、35、42 簇候选。3031 个可评价段的 Macro-F1 均值为 0.772，属于开发集结果。专项筛选按 3049 段统计，病例存在性按 105 例统计。三项指标不能相互替代，未验证全环完整性。

批量计算使用多进程。实验环境使用 scikit-learn 1.9.1，L1 逻辑回归通过 l1_ratio 指定正则化。版本差异可能影响聚类和选参。单独运行报告脚本前需保留对应的上游 CSV 文件。
