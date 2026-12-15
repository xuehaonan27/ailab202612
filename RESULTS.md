# 实验结果（2026-12-15）

本文件记录已经跑完的主实验与基线复现。实验在 devase 上完成，代码对应作者仓库
`MahmoudAlyosify1/scarce-labels-contrastive` 的 commit `210af00` 加本地分支
`course-dynamic-schedule`（最新 commit `77cb117`）。环境为 Python 3.12 + PyTorch
2.11.0+cu126；数据为官方 CIFAR-10（tarball MD5 `c58f30108f718f92721af3b95e74349a`）；
硬件为 2×RTX 4090 + 2×RTX 3090。

选题介绍材料（5 页幻灯片、一页选题说明、正样本配对示意图、讲稿）见 [intro/README.md](intro/README.md)。

**更正记录** 第一轮 20 次主实验漏掉了 `--temperature_unlabeled 0.5`（README 规定的
无标签样本温度），结果因此偏低约 6 个点，已整体移入 `results/invalid_tau0p1/` 并作废。
下面的数字全部来自修正后的重跑。修正后另做了 970 步检查：Fixed25 的 LP-5k 为 73.23，
作者 seed 0 为 73.88，确认参数和流程正确。

## 1. 主实验：SupCon+U 的标签比例时间表

设置：CIFAR-10，ResNet-18，9,700 步（100 个“全量数据 epoch”），每批 512 张，标注图片
5,000 张（10%，按类别均衡），5 个种子。固定组每批 128 张标签；Early 前 4,850 步 192 张、
后 4,850 步 64 张；Late 与之相反；Shuffled 是同样的 4,850 个高比例批次和 4,850 个低比例
批次随机穿插。四组累计标签抽样都是 **1,241,600** 次。标签温度 0.1，无标签温度 0.5。
同一种子的四组共享标注划分、初始权重、增强流、标注池和无标注池的抽样流
（`--pair_streams 1`，见 `dlt/schedule.py`）。

![采样时间表](figures/schedule.png)

### LP-5k 测试准确率（%）

| 组别 | s0 | s1 | s2 | s3 | s4 | 均值 ± 标准差 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed25 | 80.22 | 81.26 | 81.26 | 80.93 | 81.11 | **80.96 ± 0.43** |
| Early | 82.07 | 82.43 | 81.85 | 81.17 | 81.36 | **81.78 ± 0.51** |
| Late | 80.39 | 80.78 | 80.97 | 80.42 | 80.34 | **80.58 ± 0.28** |
| Shuffled | 81.89 | 81.39 | 81.34 | 82.08 | 81.39 | **81.62 ± 0.34** |

作者的 Fixed25（`union_f0.1_e100_s0..4`）为 80.86 ± 0.54，我们的配对实现复现到了同一个
均值（80.96）；差异来自配对 RNG 流与硬件。

![主实验结果](figures/main_results.png)

### 配对差值（百分点）

bootstrap 按种子和测试图片两层重采样（与作者 `scripts/stats.py` 相同），5 个种子配对。
三个预先计划的主比较做 Holm 校正；Shuffled 相关比较为探索性分析。

| 比较 | 逐种子差值 | 均值 [95% 区间] | p（原始） | p（Holm，3 个主比较） | TOST ±1 点 |
|---|---|---|---:|---:|---:|
| Early − Late | +1.68, +1.65, +0.88, +0.75, +1.02 | **+1.20 [+0.65, +1.74]** | 5e-05 | 0.00015 | 0.76 |
| Early − Fixed25 | +1.85, +1.17, +0.59, +0.24, +0.25 | **+0.82 [+0.16, +1.51]** | 0.0145 | 0.029 | 0.29 |
| Late − Fixed25 | +0.17, −0.48, −0.29, −0.51, −0.77 | **−0.38 [−0.87, +0.13]** | 0.132 | 0.132 | 0.0079 |
| Shuffled − Fixed25（探索） | +1.67, +0.13, +0.08, +1.15, +0.28 | +0.66 [−0.01, +1.37] | 0.0526 | — | 0.16 |
| Shuffled − Late（探索） | +1.50, +0.61, +0.37, +1.66, +1.05 | +1.04 [+0.42, +1.64] | 0.0021 | — | 0.55 |
| Early − Shuffled（探索） | +0.18, +1.04, +0.51, −0.91, −0.03 | +0.16 [−0.55, +0.84] | 0.644 | — | 0.0082 |

### 辅助指标

| 组别 | CDNV（标注图） | CDNV（测试图） |
|---|---:|---:|
| Fixed25 | 0.553 | 1.591 |
| Early | **0.492** | **1.392** |
| Late | 0.518 | 1.667 |
| Shuffled | 0.566 | 1.592 |

CDNV 越低，同类特征相对越紧。CDNV-测试的排序与 LP-5k 一致（Early 最好、Late 最差），
说明前期多标签带来的收益不只体现在线性探针上。训练用时按 GPU 分开看：4090 上每次
约 8.2–9.7 分钟，3090 上约 13.5–18.9 分钟；训练峰值显存 4090 为 5.49 GB、3090 为
3.43 GB。不同型号 GPU 的用时/显存不可直接比较。

## 2. 基线复现（种子 0）

| 方法 | 步数 | 团队 LP-50k | 团队 LP-5k | 作者均值 LP-50k | 作者均值 LP-5k | 作者 seed 0 LP-50k / LP-5k |
|---|---:|---:|---:|---:|---:|---:|
| SimCLR | 970 | 67.19 | 63.14 | 67.14 | 62.82 | 66.98 / 62.37 |
| SupCon | 970 | 79.82 | 77.95 | 80.48 | 77.78 | 80.90 / 78.19 |
| SimCLR | 19,400 | 87.73 | 85.43 | 87.83 | 85.82 | 87.98 / 86.07 |
| SupCon | 19,400 | 84.52 | 81.78 | 83.89 | 81.51 | 84.36 / 81.81 |

![基线复现](figures/baselines.png)

短训练时 SupCon 领先，长训练时 SimCLR 反超的趋势复现了；作者 970 步的均值用 3 个种子，
9,700/19,400 步用 5 个种子。SimCLR 的 LP-5k 由 `scripts/reeval.py` 用同一份 10% 标签计算。
此外，`scripts/verify_author_table.py` 从作者公开的 `results/` 重算了 README/论文表 A.6 的
全部 9 个格（970 / 9,700 / 19,400 × 三种方法），结果与论文吻合。

## 3. 怎么读这组结果

- **顺序有影响。** Early 在 5 个种子上都高于 Late（+1.20，5/5），且高于 Fixed25
  （+0.82，5/5）。在这个 SupCon+U 设置里，“前期多放标签”优于“后期多放标签”。
- **严格的“前高后低”不是必要条件。** Shuffled 与 Early 的差为 +0.16，TOST ±1 点检验
  p=0.008，可以在 ±1 点范围内认为等价。也就是说，把高比例批次随机穿插，也能拿到大部分收益；
  目前没有证据要求必须严格分成两段。
- **“后期多放标签”没有收益。** Late 与 Fixed25 等价（TOST p=0.0079），点估计还略低。
  这与论文 Section 6 的粗粒度结论（标签晚一点、短一点地进入 contrastive loss 更好）不矛盾，
  因为那里的对照是“标签不进 loss（SimCLR）”与“标签进 loss（SupCon）”；本实验里标签始终
  在 loss 中，且累计抽样次数固定，问题不同。这个对比值得在报告中专门写一段。
- **Shuffled 的提示仍是初步的。** Shuffled 比 Fixed25 高 0.66，但原始 p=0.053、未做多重
  校正，不能当作已确立的“批次波动有帮助”证据。更稳妥的说法是：Early 的收益是稳健的；
  随机穿插在 5 个种子下与 Early 不可区分。
- 统计限制：只有 CIFAR-10、ResNet-18、9,700 步、5 个种子。±1 点等价界和少量种子只适合
  初步判断；正式报告应保留逐种子结果与这一限制。

## 4. 文件与复现

- 逐次实验记录：`results/course_main_s5_runs.csv`（含标签抽样次数、前后半程抽样数、
  LP-5k、LP-50k、kNN、CDNV、训练时间、峰值显存、GPU、随机种子）。
- 基线对照：`results/course_baselines.csv`。
- 图：`figures/schedule.png`、`figures/main_results.png`、`figures/baselines.png`。
- 本地代码补丁：`code/course_dynamic_schedule.patch`，应用方法见 `code/README.md`。
- 代码和数据在 devase：`~/ailab202612/author_repo`（分支 `course-dynamic-schedule`），
  环境 `~/ailab202612/envs/scarce`，数据 `~/ailab202612/data`。
- 关键命令（在 devase 仓库根目录）：
  - 主实验：`bash scripts/run_course_main.sh`
  - 基线：`bash scripts/run_course_baselines.sh`
  - 汇总：`python scripts/course_report.py`
  - 逐次记录：`python scripts/course_results_table.py`
  - 图：`python scripts/course_results_figure.py`、`python scripts/course_schedule_figure.py`、
    `python scripts/course_baseline_figure.py`
  - 作者表复核：`python scripts/verify_author_table.py`
- 本文件的数字对应论文 arXiv:2612.02929v1（2026-12-02）与作者仓库 commit `210af00`
  （2026-11-30）。
