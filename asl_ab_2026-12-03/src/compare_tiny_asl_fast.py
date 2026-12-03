import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, r'D:\HLW\cxr_work\harness')
from score_v2 import report  # noqa: E402

BASE = r'D:\HLW\cxr_work\harness\runs_c'


def roc_fast(y, s):
    y = y > 0.5
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def pr_fast(y, s):
    y = y > 0.5
    npos = int(y.sum())
    if npos == 0:
        return np.nan
    order = np.argsort(-s, kind='mergesort')
    ys, ss = y[order], s[order]
    cut = np.r_[0, np.flatnonzero(np.diff(ss)) + 1, len(ss)]
    tp = np.cumsum(ys)[cut[1:] - 1]
    prec = tp / cut[1:]
    rec = tp / npos
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def comp(Y, P, idx=None):
    if idx is not None:
        Y, P = Y[idx], P[idx]
    r = np.nanmean([roc_fast(Y[:, c], P[:, c]) for c in range(10)])
    p = np.nanmean([pr_fast(Y[:, c], P[:, c]) for c in range(10)])
    return 0.5 * r + 0.5 * p


# 选定轮次：BCE 内层最优 ep6，ASL 内层最优 ep8
db = np.load(BASE + r'\es_tiny_bce\ep06_outer.npz', allow_pickle=True)
da = np.load(BASE + r'\es_tiny_asl\ep08_outer.npz', allow_pickle=True)
assert list(db['study']) == list(da['study'])
Y, Pb, Pa = db['label'], db['prob'], da['prob']
print('studies', len(Y), '| c1+', int(Y[:, 0].sum()), '| c4+', int(Y[:, 3].sum()))

rb, ra = report(Y, Pb, sweep=True), report(Y, Pa, sweep=True)
print('\n口径            BCE       ASL       Δ')
for k in ['macro_roc', 'macro_pr', 'composite', 'wf1']:
    print(f'{k:12} {rb[k]:9.4f} {ra[k]:9.4f} {ra[k]-rb[k]:+9.4f}')
print(f'gate          {rb["tau"]:9.3f} {ra["tau"]:9.3f}')

cb, ca_ = comp(Y, Pb), comp(Y, Pa)
print(f'\n向量化复核 composite: BCE {cb:.4f}  ASL {ca_:.4f}  Δ {ca_-cb:+.4f}')

rng = np.random.default_rng(0)
n = len(Y)
ds = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    ds.append(comp(Y, Pa, idx) - comp(Y, Pb, idx))
ds = np.array(ds)
lo, hi = np.percentile(ds, [2.5, 97.5])
print(f'配对 bootstrap(500): Δ {ca_-cb:+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]')

print('\n逐类 ROC / PR:')
print(f'{"类":>4} {"BCE_r":>7} {"ASL_r":>7} {"d_r":>7} | {"BCE_p":>7} {"ASL_p":>7} {"d_p":>7}')
for c in range(10):
    br, ar = roc_fast(Y[:, c], Pb[:, c]), roc_fast(Y[:, c], Pa[:, c])
    bp, ap_ = pr_fast(Y[:, c], Pb[:, c]), pr_fast(Y[:, c], Pa[:, c])
    print(f'c{c+1:<3} {br:7.3f} {ar:7.3f} {ar-br:+7.3f} | {bp:7.3f} {ap_:7.3f} {ap_-bp:+7.3f}')
