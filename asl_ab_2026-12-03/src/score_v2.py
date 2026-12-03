"""New competition metric (国赛).

    primary   = 0.5 * macro ROC-AUC + 0.5 * macro PR-AUC
    secondary = weighted F1, one GLOBAL threshold for all classes,
                weights = number of true positive studies per class

Everything is study-level: inputs are (n_studies, 10) probability and label
matrices. Gate selection is a hyperparameter and must come from training/held-out
validation data, never from the test set.

    python score_v2.py runs/kf2/oof_fold0.npz runs/soup2_lr/oof_soup_f0.npz ...
    python score_v2.py --oof a.npz --sweep
"""
import argparse
import os

import numpy as np


# ---------------------------------------------------------------- primitives
def roc_auc(y, s):
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    pos = y > 0.5
    npos, nneg = int(pos.sum()), len(y) - int(pos.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    ss, ranks = s[order], np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def pr_auc(y, s):
    """Average precision, tie-aware (equal scores consumed as one group)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    npos = int((y > 0.5).sum())
    if npos == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = fp = prev_r = ap = 0.0
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        tp += ys[i:j + 1].sum()
        fp += (1.0 - ys[i:j + 1]).sum()
        r = tp / npos
        p = tp / max(1e-9, tp + fp)
        ap += (r - prev_r) * p
        prev_r = r
        i = j + 1
    return float(ap)


def f1_at(y, pred):
    tp = float((y & pred).sum())
    fp = float((~y & pred).sum())
    fn = float((y & ~pred).sum())
    return 2 * tp / max(1e-9, 2 * tp + fp + fn), int(tp), int(fp), int(fn)


# ---------------------------------------------------------------- metrics
def weighted_f1(Y, P, tau):
    """One global Gate, F1 averaged with weight = class true-positive count."""
    f1s, ws = [], []
    for c in range(Y.shape[1]):
        y = Y[:, c] > 0.5
        if y.sum() == 0:
            continue
        f, *_ = f1_at(y, P[:, c] >= tau)
        f1s.append(f)
        ws.append(int(y.sum()))
    f1s, ws = np.array(f1s), np.array(ws, float)
    return float((f1s * ws).sum() / ws.sum()), f1s


def report(Y, P, tau=None, sweep=False):
    per_roc = np.array([roc_auc(Y[:, c], P[:, c]) for c in range(Y.shape[1])])
    per_pr = np.array([pr_auc(Y[:, c], P[:, c]) for c in range(Y.shape[1])])
    macro_roc, macro_pr = float(np.nanmean(per_roc)), float(np.nanmean(per_pr))

    if tau is None:
        grid = np.linspace(0.02, 0.98, 193) if sweep else np.linspace(0.05, 0.95, 91)
        tau, wf1 = max(((t, weighted_f1(Y, P, t)[0]) for t in grid), key=lambda x: x[1])
    else:
        wf1 = weighted_f1(Y, P, tau)[0]
    return dict(macro_roc=macro_roc, macro_pr=macro_pr,
                composite=0.5 * macro_roc + 0.5 * macro_pr,
                tau=float(tau), wf1=float(wf1),
                per_roc=per_roc, per_pr=per_pr)


def load(path):
    d = np.load(path, allow_pickle=True)
    return d["label"], d["prob"], os.path.basename(os.path.dirname(path)) or path


NAMES = ["c1纵隔", "c2气胸", "c3实变", "c4肺炎", "c5水肿",
         "c6心影", "c7不张", "c8阴影", "c9积液", "c10无异常"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof", nargs="+")
    ap.add_argument("--tau", type=float, default=None, help="fixed gate; default = sweep")
    ap.add_argument("--sweep", action="store_true", help="finer gate grid")
    ap.add_argument("--per-class", action="store_true")
    a = ap.parse_args()

    rows = []
    for p in a.oof:
        Y, P, name = load(p)
        r = report(Y, P, a.tau, a.sweep)
        r["name"] = name
        r["path"] = p
        rows.append(r)

    print(f"{'run':22s} {'ROC':>7s} {'PR':>7s} {'0.5+0.5':>8s} {'gate':>6s} {'wF1':>7s}")
    for r in sorted(rows, key=lambda x: -x["composite"]):
        print(f"{r['name'][:22]:22s} {r['macro_roc']:7.4f} {r['macro_pr']:7.4f} "
              f"{r['composite']:8.4f} {r['tau']:6.3f} {r['wf1']:7.4f}")

    if a.per_class and rows:
        best = max(rows, key=lambda x: x["composite"])
        print(f"\nper-class (best: {best['name']})")
        print(f"{'class':10s} {'pos':>5s} {'ROC':>6s} {'PR':>6s}")
        Y, P, _ = load(best["path"])
        for c in range(10):
            print(f"{NAMES[c]:10s} {int((Y[:,c]>0.5).sum()):5d} "
                  f"{best['per_roc'][c]:6.3f} {best['per_pr'][c]:6.3f}")


if __name__ == "__main__":
    main()
