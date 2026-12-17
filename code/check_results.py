"""只读核对课程项目随附的两份历史 CSV。无需 GPU 或第三方依赖。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

GROUPS = {"Fixed25": "fixed", "Early": "early", "Late": "late", "Shuffled": "shuffled"}
SEEDS = range(5)
PAIRS = [("Early", "Late"), ("Early", "Fixed25"), ("Late", "Fixed25"),
         ("Shuffled", "Fixed25"), ("Shuffled", "Late"), ("Early", "Shuffled")]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, expected, validate):
    runs = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        require(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames), f"{path} 表头缺失或重复")
        for row in rows:
            try:
                require(None not in row and None not in row.values(), "列数错误")
                key = validate(row)
                require(key in expected and key not in runs, f"多余或重复的记录 {key}")
                runs[key] = row
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path.name} 第 {rows.line_num} 行有误，{exc}") from exc
    require(runs.keys() == expected, f"{path.name} 缺少记录 {sorted(expected - runs.keys())}")
    return runs


def metrics(r, scores, costs, gpu):
    for k in scores.split():
        require(0 <= float(r[k]) <= 100, f"{k} 超出 0–100")
    for k in costs.split():
        require(0 < float(r[k]) < math.inf, f"{k} 应为有限正数")
    require(r[gpu].strip(), f"缺少 {gpu}")


def main_run(r):
    g, seed = r["group"], int(r["seed"])
    require(r["run"] == f"dyn_{g.lower()}_e100_s{seed}" and r["schedule"] == GROUPS[g], "名称或采样策略错误")
    require(r.get("lr_schedule", "cosine") == "cosine", "学习率计划应为 cosine")
    require(r["method"] == "supcon" and int(r["steps"]) == 9700 and int(r["pair_streams"]) == 1, "训练设置错误")
    require([float(r[k]) for k in ("label_fraction", "temperature", "temperature_unlabeled")] == [0.1, 0.1, 0.5],
            "标注比例或温度错误")
    metrics(r, "lp5k lp50k knn", "cdnv_labeled cdnv_test train_time_min peak_memory_gb", "gpu")
    fixed = g == "Fixed25"
    shares = [float(r[k]) if r[k] else None for k in ("share_hi", "share_lo")]
    require(shares == ([None, None] if fixed else [0.375, 0.125]), "高低批次比例错误")
    first = int(r["labeled_draws_first_half"])
    require(int(r["labeled_draws"]) == 9700 * 128, "累计标注抽样次数错误")
    if g == "Shuffled":
        require(r["labeled_segments"] == "shuffled(random; high=4850, low=4850)", "高低批次数错误")
        high, rest = divmod(first - 4850 * 64, 192 - 64)
        require(rest == 0 and 0 <= high <= 4850, "前半程抽样次数无法由高低批次组成")
    else:
        n = {"Fixed25": 128, "Early": 192, "Late": 64}[g]
        segments = [[0, 128, 9700]] if fixed else [[0, n, 4850], [4850, 256 - n, 4850]]
        require(json.loads(r["labeled_segments"]) == segments and first == n * 4850, "分段或前半程抽样次数错误")
    return g, seed


def baseline(r):
    m, steps = r["method"], int(r["steps"])
    require(r["team_run"] == f"team_{m.lower()}_e{steps // 97}_s0", "基线运行名称错误")
    require(int(r["author_n_seeds"]) == (3 if steps == 970 else 5), "作者种子数错误")
    metrics(r, "team_lp5k team_lp50k author_mean_lp5k author_mean_lp50k author_sd_lp5k "
            "author_sd_lp50k author_seed0_lp5k author_seed0_lp50k", "team_train_min team_peak_memory_gb", "team_gpu")
    return m, steps


def report(root):
    runs = load(root / "course_main_s5_runs.csv", {(g, s) for g in GROUPS for s in SEEDS}, main_run)
    methods = ("SimCLR", "SupCon")
    refs = load(root / "course_baselines.csv", {(m, n) for m in methods for n in (970, 19400)}, baseline)
    print("20 次主实验通过检查，每次实验累计抽取标注图片 1,241,600 次。LP-5k 为均值 ± 样本标准差。")
    scores = {g: [float(runs[g, s]["lp5k"]) for s in SEEDS] for g in GROUPS}
    for g, x in scores.items():
        cdnv = mean(float(runs[g, s]["cdnv_test"]) for s in SEEDS)
        print(f"{g:9s} {mean(x):.2f} ± {stdev(x):.2f} %    CDNV-test {cdnv:.4f}")
    print("\nLP-5k 配对差（百分点），按种子 0–4 排列。含 Shuffled 的比较及同型号子集仅供探索。")
    for a, b in PAIRS:
        diff = [round(scores[a][s] - scores[b][s], 2) for s in SEEDS]
        same = [s for s in SEEDS if runs[a, s]["gpu"] == runs[b, s]["gpu"]]
        sub = f"{mean(diff[s] for s in same):+.3f}" if same else "无配对"
        print(f"{a} − {b}  {', '.join(f'{v:+.2f}' for v in diff)}  均值 {mean(diff):+.3f}  "
              f"正差 {sum(v > 0 for v in diff)}/5  同型号 GPU 种子 {same} 均值 {sub}")
    print("\n4 次基线通过检查。LP-5k（%）按团队 seed 0、作者 seed 0、作者均值列出。")
    for (m, n), r in sorted(refs.items(), key=lambda item: item[0][1]):
        print(f"{m:7s} {n:5d} 步  {r['team_lp5k']} / {r['author_seed0_lp5k']} / {r['author_mean_lp5k']}")
    print("CSV 仅含汇总值，无法核实逐图预测或完整随机顺序，也无法复算逐图配对 bootstrap 区间和 p 值。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    try:
        report(parser.parse_args().root)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"核对失败，{exc}\n")
