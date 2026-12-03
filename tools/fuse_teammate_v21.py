"""用队友公开的 v21 概率，估「我们的 3 Tiny + 他们的 B3」能到多少。

背景
----
队友在 `19_v21交付/04_评测/probs_v21_merged_valid.csv` 里公开了他们
**合并数据重训版 v21（EfficientNet-B3@384）在合并 valid 上的逐图概率**，
并附 `score_v21_merged.json`：单模型合并主指标 **0.609692**。

而我们的 `b3_merged` 单模型只有 **0.601457**（低 0.0082）。
权重没进仓库（`.gitignore` 排除 *.pt，提交说明写「权重在我这里」），
但**概率有** ⇒ 可以离线融合，直接判断"值不值得去要权重"。

做法
----
复用 `runs/b3_probs/` 里已缓存的 3 只 Tiny 的逐检查概率 + 队友的 v21 逐图概率，
按 half_power 融合扫 B3 占比 0~90%，与我们自己的 b3_merged 对比。

    python tools/fuse_teammate_v21.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(RUNS, "b3_probs")
TEAM = os.path.join(RUNS, "teammate_v21", "probs_v21_merged_valid.csv")
OUT = os.path.join(ROOT, "reports", "队友v21融合估算.json")
COLS = [f"p{k}" for k in range(1, 11)]
SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]

sys.path.insert(0, os.path.join(ROOT, "tools"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_cached(setname):
    ids = pd.read_csv(os.path.join(CACHE, f"{setname}__studyids.csv"))["Study_id"].astype(str)
    lab = np.load(os.path.join(CACHE, f"{setname}__labels.npy"))
    subj = np.load(os.path.join(CACHE, f"{setname}__subjects.npy"), allow_pickle=True)
    probs = {}
    for name in ("tiny_s42", "tiny_s43", "tiny_512s42", "b3_new"):
        z = np.load(os.path.join(CACHE, f"{setname}__{name}.npz"), allow_pickle=True)
        s = pd.Series(z["study"].astype(str))
        probs[name] = pd.DataFrame(z["prob"], columns=COLS, index=s.values)
    labdf = pd.DataFrame(lab, columns=list(range(1, 11)), index=ids.values)
    return labdf, pd.Series(subj, index=ids.values), probs


def load_teammate():
    df = pd.read_csv(TEAM, dtype={"Study_id": str})
    g = df.groupby("Study_id", sort=False)[COLS].mean()
    return g


def fuse(d, weights):
    acc = sq = None
    ws = 0.0
    for k, w in weights.items():
        p = d[k]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def main() -> None:
    from guosai_metric import score

    if not os.path.exists(TEAM):
        raise SystemExit(f"缺队友概率文件: {TEAM}")

    labs, subs, probs = [], [], {"tiny_s42": [], "tiny_s43": [], "tiny_512s42": [],
                                 "b3_new": [], "v21_team": []}
    team = load_teammate()
    print(f"  队友 v21 概率：{len(team)} 检查")
    for setname, _ in SETS:
        lab, sub, pr = load_cached(setname)
        labs.append(lab)
        subs.append(sub)
        for k in ("tiny_s42", "tiny_s43", "tiny_512s42", "b3_new"):
            probs[k].append(pr[k])
        # 队友的 CSV 是**合并集** 1,559 行；这里按本 set 的 study 切片后再 append，
        # 否则两个 set 循环会把同一份重复计入，行数与标签对不上。
        probs["v21_team"].append(team.loc[team.index.intersection(lab.index)])
    lab = pd.concat(labs)
    subj = pd.concat(subs).to_numpy()
    probs = {k: pd.concat(v) for k, v in probs.items()}
    idx = lab.index
    for k in probs:
        idx = idx.intersection(probs[k].index)
    Y = lab.loc[idx].to_numpy()
    P = {k: probs[k].loc[idx].to_numpy(float) for k in probs}
    print(f"  对齐后：{len(idx)} 检查 / {len(set(subj))} 患者\n")

    print("  === 单模型（同一批 1,559 检查）")
    for k in ("b3_new", "v21_team"):
        r = score(P[k], Y)
        print(f"    {k:<10} 合并 {r['composite']:.6f}  "
              f"宏AUC {r['macro_auc']:.6f}  宏PR {r['macro_ap']:.6f}")

    def tw(tiny_key, share):
        w = {k: (1 - share / 100) / 3 for k in ("tiny_s42", "tiny_s43", "tiny_512s42")}
        w[tiny_key] = share / 100
        return w

    print("\n  === 3 Tiny + B3，扫 B3 占比")
    print("    %-6s %-14s %-14s %s" % ("B3%", "我们的 b3_merged", "队友的 v21", "差(队友-我们)"))
    res = {}
    for share in range(10, 95, 5):
        r_ours = score(fuse(P, tw("b3_new", share)), Y)["composite"]
        r_team = score(fuse(P, tw("v21_team", share)), Y)["composite"]
        res[str(share)] = {"ours": r_ours, "team": r_team}
        print("    %-6d %-14.6f %-14.6f %+.6f" % (share, r_ours, r_team, r_team - r_ours))

    best_o = max(res.items(), key=lambda kv: kv[1]["ours"])
    best_t = max(res.items(), key=lambda kv: kv[1]["team"])
    print(f"\n  我们最优：B3={best_o[0]}%  合并 {best_o[1]['ours']:.6f}")
    print(f"  队友最优：B3={best_t[0]}%  合并 {best_t[1]['team']:.6f}")
    print(f"  ⇒ 若能拿到他们的权重，潜在增益 **{best_t[1]['team'] - best_o[1]['ours']:+.6f}**")

    res["best_ours"] = {"share": best_o[0], "composite": best_o[1]["ours"]}
    res["best_team"] = {"share": best_t[0], "composite": best_t[1]["team"]}
    res["potential_gain"] = best_t[1]["team"] - best_o[1]["ours"]
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
