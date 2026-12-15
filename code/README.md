# 动态采样实验代码

本目录不重复存放整份作者代码，而是保存一份**补丁**：它基于

- 论文：*Where Do Scarce Labels Belong?*（arXiv:2612.02929v1）
- 作者仓库：<https://github.com/MahmoudAlyosify1/scarce-labels-contrastive>
- 基线 commit：`210af00`

补丁包含本课程项目新增的 SupCon+U 批次构成时间表（Fixed25 / Early / Late /
Shuffled）、配对 RNG 流、任务脚本、汇总与作图脚本，以及基线复现的任务文件。
作者代码的 MIT 许可证见同目录 `LICENSE`。

## 复现步骤

```bash
git clone https://github.com/MahmoudAlyosify1/scarce-labels-contrastive.git
cd scarce-labels-contrastive
git checkout 210af00
git apply /path/to/course_dynamic_schedule.patch

# 环境与数据（作者要求 Python 3.12、CUDA GPU）
python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126
export DLT_DATA=/path/to/cifar10       # 该目录下应含 cifar-10-batches-py

# 先跑单元测试（只检查采样序列；需要 torch）
python -m tests.test_schedule
```

数据用官方 CIFAR-10 tarball，MD5 应为
`c58f30108f718f92721af3b95e74349a`。

## 主要实验

```bash
# 4 组 × 5 个种子，9,700 步；在 4 张 GPU 上运行时每张卡一个队列
bash scripts/run_course_main.sh

# 剩余基线：SimCLR/SupCon 的 970 与 19,400 步
bash scripts/run_course_baselines.sh
```

两个 runner 默认使用 `$HOME/ailab202612/envs/scarce/bin/python`，可用环境变量覆盖：

```bash
PY=/path/to/python DLT_DATA=/path/to/cifar10 bash scripts/run_course_main.sh
```

`run_course_main.sh` 的 4 个 shard 按 2×4090 + 2×3090 的机器把 20 次实验分成
6/6/4/4 个，一台卡的队列串行跑；换机器时按卡型调整 shard 即可，实验参数不变。

**注意** `jobs/course_main_*.txt` 中的 `--temperature_unlabeled 0.5` 是
SupCon+U 的必需参数（有标签锚点 0.1、无标签锚点 0.5）。`scripts/course_report.py`
和 `scripts/course_results_table.py` 会断言这个参数，防止再次漏掉。

## 结果汇总与图

```bash
python scripts/course_report.py            # 逐次 LP-5k、配对 bootstrap、CDNV
python scripts/course_results_table.py     # -> results/course_main_s5_runs.csv
python scripts/course_baseline_table.py    # -> results/course_baselines.csv
python scripts/course_results_figure.py    # 主结果图
python scripts/course_schedule_figure.py   # 四种采样时间表
python scripts/course_baseline_figure.py   # 作者 vs 团队基线
python scripts/verify_author_table.py      # 重算论文表 A.6
```

这些脚本写出的结果与图已复制到本仓库顶层 `results/`、`figures/`，实验结论见
[`RESULTS.md`](../RESULTS.md)。

## 与作者实现的差异

- 新增 `dlt/schedule.py`，根据 `--labeled_schedule` 生成每一步每批的标签数量。
- `dlt/train.py` 增加 `--pair_streams 1`：标注池、无标注池和增强各自使用一条独立
  RNG 流，同种子下四组的采样序列逐位置一致；`--pair_streams 0`（默认）保持作者
  原来的共享 RNG 行为。新增结果字段 `labeled_draws_total`、`labeled_segments`、
  `train_peak_memory_gb`。
- 默认参数下的 Fixed25（`--pair_streams 0`）与作者实现逐行一致；本报告用的
  Fixed25 打开了 `--pair_streams 1`，5 个种子的 LP-5k 均值为 80.96，作者 5 个种子为
  80.86。
- 其余模型、优化器、增强、学习率计划、评估协议与作者一致。
