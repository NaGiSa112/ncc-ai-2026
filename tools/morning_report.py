"""跨夜总汇报：把所有已评估的候选汇总成一份，08:00 直接看。

为什么需要
----------
今晚会产出很多碎片：
- 官方 valid 单槽/多成员对照（`reports/部署候选_*.json`）
- fold 5 尺子上的折诚实臂对照（`reports/折诚实臂_*.json`）
- 尺子本身的各项判定（`reports/fold5*.json`、`reports/B3双尺度_部署验证.json` 等）

**这些散在十几个文件里，早上要看会很难受。** 本脚本把它们聚成一张表 + 结论段。

    python tools/morning_report.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

ROOT = r"E:\挑战赛"
REP = os.path.join(ROOT, "reports")
OUT_MD = os.path.join(REP, "跨夜总汇报.md")

# 平台侧的现状（人工维护，脚本不改它）
PLATFORM = {"v5": 62.02, "v6": 62.17, "best": 62.17, "target": 62.80}

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(REP, pattern))):
        try:
            d = json.load(open(f, encoding="utf-8"))
            d["_file"] = os.path.basename(f)
            out.append(d)
        except Exception:
            pass
    return out


def fmt(x, n=6):
    try:
        return f"{float(x):+.{n}f}"
    except Exception:
        return str(x)


def main() -> None:
    L = []
    add = L.append
    add("# 跨夜总汇报")
    add("")
    add(f"> 生成：{time.strftime('%Y-%m-%d %H:%M:%S')}　｜　脚本：`tools/morning_report.py`")
    add("")
    add("## 〇、平台侧")
    add("")
    add("| 项 | 值 |")
    add("|---|---:|")
    add(f"| 当前最好（v6） | **{PLATFORM['best']}** |")
    add(f"| v5 | {PLATFORM['v5']} |")
    add(f"| 目标 | {PLATFORM['target']}（差 **{PLATFORM['target'] - PLATFORM['best']:+.2f}**）|")
    add("")

    # ---------- 官方 valid 对照 ----------
    dep = load("部署候选_*.json")
    add("## 一、官方 valid 单槽/多成员对照（443 患者，配对分辨力 ±0.007）")
    add("")
    if dep:
        add("| 候选 | 基线 | 新方案 | Δ | P(Δ>0) | 判定 |")
        add("|---|---:|---:|---:|---:|---|")
        for d in sorted(dep, key=lambda x: -(x.get("delta") or -9)):
            tag = d.get("tag", "?")
            add(f"| `{tag}` | {d.get('base', 0):.6f} | {d.get('new', 0):.6f} | "
                f"**{fmt(d.get('delta'))}** | {(d.get('p_gt0') or 0) * 100:.1f}% | "
                f"{d.get('verdict', '')} |")
        add("")
        add("> ⚠️ 官方 valid 只有 443 患者，**只能判方向**。幅度需 fold 5（5,771 患者）或平台回分。")
    else:
        add("_（无）_")
    add("")

    # ---------- fold 5 尺子 ----------
    arm = load("折诚实臂_*.json")
    add("## 二、fold 5 尺子（5,771 患者，配对 MDE ≈ 0.0027）上的折诚实臂")
    add("")
    if arm:
        add("| 臂 | 基线 | 换入后 | Δ | P(Δ>0) | 过 MDE？ |")
        add("|---|---:|---:|---:|---:|---|")
        for d in sorted(arm, key=lambda x: -(x.get("delta") or -9)):
            dl = d.get("delta") or 0
            over = "✅ 过" if abs(dl) > 0.0027 else "⚠️ 未过"
            add(f"| `{d.get('tag', '?')}` | {d.get('base', 0):.6f} | {d.get('new', 0):.6f} | "
                f"**{fmt(dl)}** | {(d.get('p_gt0') or 0) * 100:.1f}% | {over} |")
    else:
        add("_（还没跑完或还没评估）_")
    add("")

    # ---------- 尺子判定 ----------
    add("## 三、尺子上的几何/后处理判定")
    add("")
    add("| 项 | 结果 | 文件 |")
    add("|---|---|---|")
    for pat, name in (("fold5尺子.json", "侧位 6 档 + bootstrap"),
                      ("fold5分析.json", "Gate 三口径 + 逐类分辨率"),
                      ("fold5逐类权重CV.json", "逐类成员权重（双向 CV）"),
                      ("fold5逐类侧位.json", "逐类侧位权重（双向 CV）"),
                      ("fold5额外后处理.json", "类10 一致性 + 多尺度 TTA"),
                      ("B3双尺度_部署验证.json", "B3 双尺度（部署模型）"),
                      ("fold5消融_tiny512.json", "tiny512 消融"),
                      ("pw05_fold5.json", "稀有类加权 pos_weight")):
        p = os.path.join(REP, pat)
        if os.path.exists(p):
            try:
                d = json.load(open(p, encoding="utf-8"))
                s = (f"Δ {fmt(d.get('delta'))}" if "delta" in d else
                     f"best_lw={d.get('best_lw', '?')}" if "best_lw" in d else
                     d.get("verdict", "见文件"))
            except Exception:
                s = "读取失败"
            add(f"| {name} | {s} | `{pat}` |")
    add("")

    # ---------- 今晚待评估 ----------
    add("## 四、今天产出、但还没评估的权重")
    add("")
    add("| run | 轮 | 备注 |")
    add("|---|---:|---|")
    today = time.strftime("%Y-%m-%d")
    shown = 0
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "history.json")),
                    key=lambda p: -os.path.getmtime(p)):
        run = os.path.basename(os.path.dirname(d))
        try:
            if time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(d))) != today:
                continue
            h = json.load(open(d, encoding="utf-8"))["history"]
        except Exception:
            continue
        w = os.path.join(os.path.dirname(d), "last.pt")
        if not os.path.exists(w):
            continue
        evaluated = any(run in os.path.basename(x)
                        for x in glob.glob(os.path.join(REP, "部署候选_*.json")))
        if evaluated:
            continue
        add(f"| `{run}` | {len(h)} | {h[-1].get('val_auc', 0):.4f}（样本内）|")
        shown += 1
        if shown >= 15:
            add("| _（更多见 runs/）_ | | |")
            break
    if shown == 0:
        add("| _（今天产出的都已评估）_ | | |")
    add("")

    # ---------- 结论 ----------
    add("## 五、一句话")
    add("")
    best = None
    for d in dep:
        if best is None or (d.get("delta") or -9) > (best.get("delta") or -9):
            best = d
    if best and (best.get("delta") or 0) > 0:
        add(f"官方 valid 上最好的新候选是 **`{best['tag']}`**（Δ {fmt(best.get('delta'))}，"
            f"P(Δ>0)={(best.get('p_gt0') or 0) * 100:.1f}%）。")
    else:
        add("官方 valid 上**没有任何新候选超过 v6 基线**。")
    add("")
    add("> 判据提醒：官方 valid 只能判方向（±0.007）；"
        "幅度以 fold 5（±0.0027）或平台回分为准；"
        "**样本内的 val_auc 一律不作依据**。")

    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"  ✅ 已写 {OUT_MD}（{len(L)} 行）")
    for line in L[:26]:
        print("    " + line[:90])


if __name__ == "__main__":
    main()
