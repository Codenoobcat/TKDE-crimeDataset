# 纽约犯罪空间因果分析（SEM + GAM 融合）

## 核心创新

把**空间因果发现（SEM）**与**犯罪归因（GAM）**互补融合：

> 原管线中 GAM **假设**「所有共现模式 + 协变量 → 犯罪」；
> 现在用**空间滞后 SEM 从数据中发现真正的因果结构 W**，识别哪些变量「因果地」指向犯罪，
> GAM 只对 SEM 发现的因果变量做 Poisson 归因。

**结构从"拍脑袋假设"升级为"SEM 发现"**——这是本文的方法贡献。

- 方法理论见 [`docs/空间因果发现理论.md`](docs/空间因果发现理论.md)
- SEM 核心实现见 [`spatial_sem/`](spatial_sem/)

## 管线（7 步）

| 步骤 | 文件 | 作用 | 输出 |
|---|---|---|---|
| 01 | `pipeline/01_grid_extract.py` | 网格化 + 局部 PI | `data/processed/grid_centers.csv`, `grid_pattern_PI.csv` |
| 02 | `pipeline/02_pattern_mining.py` | 空间共现模式挖掘（GSCM+GNN） | `outputs/gnn_crime_results/` |
| 03 | `pipeline/03_build_features.py` | 特征构建（PI+人口+路网+POI） | `data/processed/model_features_with_covariates.csv` |
| 04 | `pipeline/04_add_target.py` | 加犯罪目标（train/test） | `data/processed/model_features_with_target.csv` |
| **05** | **`pipeline/05_sem_discovery.py`** | **空间 SEM 发现因果结构（创新）** | **`data/output/sem_selected_variables.json`** |
| 06 | `pipeline/06_gam.py` | GAM 归因（**只对 SEM 筛选的因果变量**） | `data/output/pattern_risk.csv`, `predictions_test.csv` |
| 07 | `pipeline/07_deployment.py` | 最优警力部署 + 反事实 | `data/output/optimal_deployment.csv` 等 |

**关键在 05 → 06 的衔接**：05 用 SEM 发现「哪些模式/协变量因果指向犯罪」，06 只对这些变量做 GAM 归因，
而不是像原来那样对全部模式无差别归因。

## SEM 方法（空间滞后模型）

```
模型：X = XW + ρAX + ε
  X ∈ R^{n×d}（n=网格，d=变量），W=DAG（因果结构），A=网格邻接，ρ=空间自相关
  ε = 未观测的其它原因（噪声），因果发现在有噪声的观测数据里恢复 W

联合估计（定理 1 + spatial_dagma）：
  min_{ρ,W}  μ·[ (1/2n)||(I-ρA)X - XW||² + λ1|W| - (c/n)log|det(I-ρA)| ]
             + [ -logdet(s·I - W∘W) + d·log s ]     （无环，s 递减）

求解用 DAGMA 延续法（Adam，μ 从 1 递减、s 递减），不用增广拉格朗日（后者会塌缩 W）。
```

- **ρ 估计**：已闭环，偏差 < 0.05（`c_logdet≈5`）；ρ=0.9 时估计退化。
- **W 恢复**：用空间 LiNGAM（白化 + DirectLiNGAM），**ρ=0.7 时 F1=0.88 vs naive 0.44**（空间修正的必要性）。
- 方法 `spatial_lingam` 见 [`spatial_sem/`](spatial_sem/)；诚实结论见 [`docs/空间因果发现理论.md`](docs/空间因果发现理论.md) 第 8 节。

## 目录结构

```
因果实验/
├── README.md
├── pipeline/         # 主管线（按 01~07 顺序）
├── spatial_sem/      # SEM 核心模块（可复用）
│   ├── discovery.py  #   模型生成 / 估ρ / 结构发现 / 评估
│   └── __init__.py
├── analysis/         # 可视化与变体（map / hot_map / pattern_sense v2 v3）
├── data/
│   ├── raw/          # 原始数据（NYPD / 人口 / 路网 / POI / NTA）
│   ├── processed/    # 中间产物（网格 / PI / 特征）
│   └── output/       # 最终输出（SEM 筛选 / 风险 / 部署）
├── docs/             # 理论文档
└── outputs/          # 图 / 热力图 / 模式挖掘结果
```

## 运行方式

管线脚本都在 `pipeline/` 下、数据路径用相对路径指向 `../data/...`，从项目根运行即可：

```bash
cd 因果实验
python pipeline/05_sem_discovery.py   # 先跑 SEM（生成因果变量筛选）
python pipeline/06_gam.py             # 再跑 GAM（自动读 SEM 筛选结果）
```

> `06_gam.py` 若无 `sem_selected_variables.json` 会自动回退到「使用全部变量」的旧行为，保证兼容。

## 依赖

- 管线 01~04、06~07：`pandas numpy pygam scikit-learn geopandas shapely`
- SEM（05 + spatial_sem）：`numpy scipy`
