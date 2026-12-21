# 动态采样实验与复核

本项目在 [Where Do Scarce Labels Belong? 的作者仓库](https://github.com/MahmoudAlyosify1/scarce-labels-contrastive) 上实现四种 SupCon+U 采样策略。训练与分析代码以 [Git 补丁](course_dynamic_schedule.patch) 交付，作者的 MIT 许可证见 [LICENSE](LICENSE)。[历史结果](../RESULTS.md) 对应原先完成的实验。以下新入口也支持追加对照。

## 直接检查已公布的结果

在课程仓库根目录运行下面的命令。只需要 Python 3 标准库。

```bash
python3 code/check_results.py
```

脚本检查 [20 条主实验](../results/course_main_s5_runs.csv) 和 [4 条基线](../results/course_baselines.csv) 的完整性、设置和指标，并按种子计算 LP-5k 配对差及同型号 GPU 子集均值。`--root` 可指定包含这两份 CSV 的目录。历史 CSV 只保留 Shuffled 的批次数和前半程抽样量，不能验证全部随机顺序。复算逐图置信区间和 p 值需要训练端的原始文件或下文的 ZIP。

## 在作者仓库中安装

从课程仓库根目录开始。在全新的目录中应用补丁，避免覆盖旧版代码或实验记录。以下命令按 Python 3.12 和原实验的 CUDA 12.6 环境编写。

```bash
PATCH="$PWD/code/course_dynamic_schedule.patch"
git clone https://github.com/MahmoudAlyosify1/scarce-labels-contrastive.git ../scarce-course
cd ../scarce-course
git checkout --detach 210af0047a5ec91d4ef4dc1425e2a5b6e8e045b0
git apply --check "$PATCH"
git apply "$PATCH"

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

下文命令均在应用补丁后的作者仓库根目录执行。使用已有的环境时，可通过 `PY=/path/to/python` 指定训练解释器。

## 无需训练的检查

```bash
bash scripts/run_course_main.sh --dry-run
bash scripts/run_course_baselines.sh --dry-run
python scripts/verify_author_table.py
python -m unittest discover -s tests -p 'test_course*.py' -v
python -m tests.test_schedule
python -m tests.test_gpu_aug
```

两条预览命令只打印 20 次主实验、4 次基线和 1 条 SimCLR 复评命令。表 A.6 复核只读作者的 39 条公开记录，按一位小数比对 9 格。自动化测试在临时目录中模拟训练记录，检查调度、错误退出、跳过已完成任务、数据校验、ZIP 回读和出图。采样测试另核对两池样本流、五个随机种子的前半程抽样量和学习率曲线。

作者公开版本缺少 `src/Final Work` 下的两个旧损失实现。补丁中的增强测试会用独立的交叉熵公式核对四种设置的损失与梯度，包括 SupCon+U 双温度。若存在旧实现，也会继续比较。

## 运行主实验与基线

训练需要 CUDA。`DLT_DATA` 指向包含 `cifar-10-batches-py` 的父目录，默认 `./data`。数据缺失时沿用作者的自动下载逻辑。原实验所用 CIFAR-10 压缩包 MD5 为 `c58f30108f718f92721af3b95e74349a`。

```bash
# 默认在第一张可见 GPU 上串行执行
bash scripts/run_course_main.sh
bash scripts/run_course_baselines.sh

# 多卡示例。预览同种子的四种策略如何分到同一卡
bash scripts/run_course_main.sh --gpus 0,1 --dry-run
```

- 主实验使用 `jobs/course_main_s5.txt`，每组固定种子 0–4。每批 512 张，Fixed25 每批 128 张有标签图片，其他三组各有一半批次取 192 张、一半取 64 张。每个 9,700 步的任务累计抽取 1,241,600 次。`--pair_streams 1` 为标注池、无标注池、数据增强分别建立生成器，同种子的四组保持各池内抽样次序一致。作者默认共享生成器的行为仍可用。
- 正式启动前逐条核对训练参数，包括标签温度 0.1、无标签温度 0.5 和种子。`--gpus` 采用 `CUDA_VISIBLE_DEVICES` 中的实际标识。若可见列表为 `4,7`，双卡命令也写 `--gpus 4,7`。多卡时每卡一个队列，同一种子的四组在同一张卡上串行执行。
- 基线包含 SimCLR 和 SupCon 各 970、19,400 步，种子均为 0。训练后自动调用 `reeval.py --filter team_simclr_` 并检查两次 SimCLR 的 10% 标签线性探针。请保留模型直到复评完成。
- 默认输出为 `results/runs/<任务名>/` 和 `ckpt/<任务名>/model.pt`，可用 `--out` 和 `--ckpt-dir` 指定其他目录。重复执行会检查并跳过已完成任务。遇到配置冲突、文件残缺或子进程失败时返回非零状态，停止分派新任务。原文件保留，未完成的单次训练需另选目录重跑。

## 汇总、出图与保存逐图证据

```bash
python scripts/course_report.py --export results/course_main_s5.zip
python scripts/course_results_table.py
python scripts/course_results_figure.py
python scripts/course_schedule_figure.py
python scripts/course_baseline_table.py
python scripts/course_baseline_figure.py
```

- 主报告、CSV 和主图读取相同的 4 × 5 条记录，逐步重建采样顺序，检查同种子下的 5,000 个标注索引，再用作者仓库的测试标签和 10,000 个预测复算 LP-5k。缺失、重复或多出种子，配置冲突或预测不符都会终止分析。默认输出为 `results/course_main_s5_runs.csv`、`results/course_baselines.csv` 和 `results/course_figures/` 下的图片。CSV 沿用 `peak_memory_gb` 字段名，实际单位为 GiB。
- 调用作者的 `scripts/stats.py`，按图片和配对种子分层重采样 20,000 次，随机种子为 0。Early−Late、Early−Fixed25、Late−Fixed25 三项差异检验做 Holm 校正。含 Shuffled 的比较和同型号 GPU 子集均作探索性分析。±1 个百分点的 TOST 单独报告，未校正。`--n-boot` 可用于快速测试。
- 基线表优先读取作者生成论文图表时使用的 `metrics.linear_lab_acc`，无该探针时读取 `probes.json` 的 `linear_0.1`。历史表使用过复评值，因此作者 SupCon 19,400 步的 LP-5k 均值在历史表为 81.51，新脚本为 81.50，一位小数仍为 81.5。保留历史表供追溯。自定义目录可用 `course_baseline_table.py --root <团队运行目录> --author-root results/runs --out <CSV>`，对应的图用 `course_baseline_figure.py --csv <CSV> --out <PNG>`。

已有旧版训练结果时，可在新代码目录里直接使用 `python scripts/course_report.py --root /path/to/old/results/runs --export results/course_main_s5.zip`，无需重新训练。原始目录需保留每次运行的 `result.json` 与 `preds.npz`。ZIP 只包含复核所需的配置、指标、采样记录、标注索引和 LP-5k 预测，不包含模型、图片和本机目录。导出使用新文件名，已有同名 ZIP 时会拒绝覆盖。

复制 ZIP 到另一台已应用补丁的机器，即可在 CPU 上独立复算。报告和主图依赖 NumPy、SciPy，作图还需 Matplotlib。

```bash
python scripts/course_report.py --root results/course_main_s5.zip
python scripts/course_results_table.py --root results/course_main_s5.zip --out results/replayed.csv
python scripts/course_results_figure.py --root results/course_main_s5.zip --out results/replayed.png
```

## 追加对照

建议先做同样 9,700 步、预热后恒定学习率的实验，检查 Early 的优势在取消余弦衰减后是否保留。另一项对照保留余弦衰减，将训练延长到 19,400 步。两者都使用原来的四组和五个种子。恒定组已完成，19,400 步四组对照尚未运行。

在课程仓库运行 `python3 code/compare_lr.py`（需 NumPy）和 `python3 code/plot_cdnv.py`（仅标准库）。前者用两份 ZIP、逐次记录及上游 `210af00` 的 `results/test_labels_cifar10.npy` 核对 40 次运行，后者生成 CDNV 图。差中差对种子和图片共同配对，按相同的五维差值向量分组做多项抽样，与按图片有放回抽样同分布。

在课程仓库记下 `COURSE=$PWD`，切换到应用补丁的作者仓库执行：

```bash
python scripts/course_report.py --root "$COURSE/results/e100_cosine.zip"
python scripts/course_report.py --lr-schedule constant --root "$COURSE/results/e100_constant.zip"
```

```bash
bash scripts/run_course_main.sh --lr-schedule constant
python scripts/course_report.py --lr-schedule constant --export results/e100_constant.zip
python scripts/course_results_table.py --lr-schedule constant
python scripts/course_results_figure.py --lr-schedule constant

bash scripts/run_course_main.sh --epochs 200
python scripts/course_report.py --epochs 200 --export results/e200_cosine.zip
python scripts/course_results_table.py --epochs 200
python scripts/course_results_figure.py --epochs 200
python scripts/course_schedule_figure.py --steps 19400
```

两项参数可以组合。各配置有独立的任务名、模型目录、CSV 和图名。复核扩展实验的 ZIP 时也要传入相同的 `--epochs` 与 `--lr-schedule`。旧版记录缺少 `lr_schedule` 时按 cosine 处理。

两种学习率都保留前 5% 线性预热。9,700 步时，前半程占全程学习率之和的比例从余弦计划的 80.13% 变为恒定计划的 48.72%。新 CSV 的 `first_half_lr_pct` 记录这一比例，`lr_weighted_labeled_pct` 记录按每一步学习率加权的有标签批次占比，计算为 `100 × Σ(lr_t × n_lab,t) / (512 × Σlr_t)`。这些数值用于描述训练安排，不能直接解释为标签对梯度或准确率的贡献。
