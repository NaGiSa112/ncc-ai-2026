"""从入口产出的 submission.csv 上直接重拟合 Gate（权威口径，不需要重跑入口）。

为什么用入口 CSV
----------------
入口 CSV 里已经是**融合后的最终概率**，与平台上被判分的张量逐位一致。
在这上面扫 Gate，比在缓存概率上重算融合更权威（省掉融合实现差异）。

两套 F1 口径都算，并给出建议：
  A. support-weighted F1 over 类 1–9  ← 赛题表述口径，作为主判据
  B. micro-F1 over 10 类             ← 我们旧实现（score_official.f1_at）的口径

    python tools/refit_gate_from_entry.py entry_t4z5z9wp
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
OUT = os.path.join(ROOT, "reports", "Gate_入口CSV重拟合.json")
COLS = [f"p{k}" for k in range(1, 11)]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def labels(path):
    d = pd.read_csv(path, dtype=str)
    lab = np.zeros((len(d), 10), dtype=int)
    for i, s in enumerate(d.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    o = pd.DataFrame(lab, columns=list(range(1, 11)))
    o["Study_id"] = d.Study_id.values
    return o.groupby("Study_id", sort=True).max()


def f1_sw9(Y, P, g):
    num = den = 0.0
    for c in range(9):
        y, b = Y[:, c], (P[:, c] >= g).astype(int)
        tp = float(((b == 1) & (y == 1)).sum())
        fp = float(((b == 1) & (y == 0)).sum())
        fn = float(((b == 0) & (y == 1)).sum())
        num += float(y.sum()) * (2 * tp / max(2 * tp + fp + fn, 1e-9))
        den += float(y.sum())
    return num / max(den, 1e-9)


def f1_micro10(Y, P, g):
    b = (P >= g).astype(int)
    tp = float(((b == 1) & (Y == 1)).sum())
    fp = float(((b == 1) & (Y == 0)).sum())
    fn = float(((b == 0) & (Y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "entry_t4z5z9wp"
    base = os.path.join(ROOT, "runs", tag)
    parts = []
    for sub, valid in (("out_old_valid", "cxr_first"), ("out_new_valid", "gvalid_root")):
        csv = os.path.join(base, sub, "submission.csv")
        if not os.path.exists(csv):
            print(f"  缺 {csv}"); continue
        d = pd.read_csv(csv, dtype={"Study_id": str})
        lab = labels(os.path.join(ROOT, valid, "valid.csv"))
        # 入口 CSV 是长表：(Study_id, Predict_class, Probability, Gate)
        d = d.pivot_table(index="Study_id", columns="Predict_class",
                          values="Probability", aggfunc="first")
        d = d.reindex(columns=list(range(1, 11)))
        d = d.reindex(lab.index)
        parts.append((lab.to_numpy(), d.to_numpy(float), sub))
    if not parts:
        raise SystemExit("没有可用的入口 CSV")
    Y = np.vstack([p[0] for p in parts])
    P = np.vstack([p[1] for p in parts])
    print(f"  入口 {tag}：{len(Y)} 检查（旧 {len(parts[0][0])} / 新 {len(parts[1][0])}）")
    print(f"  类 1–9 阳性数 {[int(Y[:, c].sum()) for c in range(9)]}\n")

    grid = np.round(np.arange(0.05, 0.96, 0.005), 3)
    sw = [f1_sw9(Y, P, g) for g in grid]
    mi = [f1_micro10(Y, P, g) for g in grid]
    i, j = int(np.argmax(sw)), int(np.argmax(mi))

    print("  %-8s %-14s %-14s" % ("Gate", "支持加权(1-9)", "micro(10类)"))
    for g in (0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32):
        k = int(np.argmin(np.abs(grid - g)))
        mark = "  ← 支持加权最优" if k == i else ("  ← micro 最优" if k == j else "")
        print("  %-8.3f %-14.6f %-14.6f%s" % (grid[k], sw[k], mi[k], mark))
    print(f"\n  支持加权最优: Gate {grid[i]:.3f}  F1 {sw[i]:.6f}")
    print(f"  micro 最优   : Gate {grid[j]:.3f}  F1 {mi[j]:.6f}")
    print(f"  当前包内 0.28 → 支持加权 F1 {f1_sw9(Y, P, 0.28):.6f}"
          f"（比最优低 {sw[i] - f1_sw9(Y, P, 0.28):+.6f}）")
    # 平台区宽度：支持加权 F1 在最优 99% 以上的 Gate 区间
    thr = sw[i] - 0.001
    ok = [g for g, v in zip(grid, sw) if v >= thr]
    if ok:
        print(f"  平台区（F1 距最优 ≤0.001）: Gate {min(ok):.3f} ~ {max(ok):.3f}")

    json.dump({"entry": tag, "n": int(len(Y)),
               "gate_sw9": float(grid[i]), "f1_sw9": float(sw[i]),
               "gate_micro10": float(grid[j]), "f1_micro10": float(mi[j]),
               "f1_sw9_at_0.28": float(f1_sw9(Y, P, 0.28)),
               "plateau_sw9_0.001": [float(min(ok)), float(max(ok))] if ok else None},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
