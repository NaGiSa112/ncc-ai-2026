"""构建 v6 = v5 + 侧位权重 0.2（入口路径已 A/B 验证）。

与包内遗留的 `_lateral_rescale` 的区别
------------------------------------
遗留实现用"缩放逐图概率骗过官方 mean 聚合"：p'_i = p_i · w_i · n / Σw。
数学上正确，但 `predict_batch` 末尾有 `np.clip(fused, 0, 1)` ——
混合视图 study 里非侧位图被放大 n/Σw 倍（1 PA + 1 lat 时是 1.25），
**p>0.8 会被截断，加权恒等式破坏**。这正是历史上那个 bug。

本补丁改为**在聚合处直接加权**：
1. `aggregate_study(probs, study_agg, weights=None)` —— 新增可选权重
2. `run_cost` 与 `run_prediction` **两个调用点都传真权重**（N3 同源要求）
3. `predict_batch` 完全不动（逐图概率仍被 clip 到 [0,1]，物理合理）
4. `USE_LATERAL_WEIGHT` 保持 False（不再用缩放技巧）

    python tools/build_v6.py
"""
import os
import shutil
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"E:\挑战赛"
V5 = os.path.join(ROOT, "国赛", "提交材料_v5", "提交材料")
V6 = os.path.join(ROOT, "国赛", "提交材料_v6", "提交材料")
ZIP = os.path.join(ROOT, "国赛", "提交材料_v6", "提交材料_v6.zip")
LAT_W = 0.2

# ---------- 1) 复制 v5 包 ----------
base = os.path.dirname(V5)
if os.path.exists(os.path.join(base, "..", "提交材料_v6")):
    pass
os.makedirs(os.path.dirname(V6), exist_ok=True)
if os.path.exists(V6):
    shutil.rmtree(V6)
shutil.copytree(V5, V6)
print(f"  ✅ 从 v5 复制到 v6（{sum(len(f) for _, _, f in os.walk(V6))} 文件）")

# ---------- 2) 打补丁 ----------
p = os.path.join(V6, "code", "predict_and_cost.py")
t = open(p, encoding="utf-8").read()

# 2.1 常量
t = t.replace(
    "LAT_WEIGHT = 0.6         # 侧位图在 study 聚合中的权重（初赛包同值）",
    f"LAT_WEIGHT = {LAT_W}         # 侧位图在 study 聚合中的权重（v6：入口 A/B 定了 0.2）", 1)
t = t.replace(
    "USE_LATERAL_WEIGHT = False  # 是否启用侧位 0.6 重加权。",
    "USE_LATERAL_WEIGHT = False  # 不再用缩放技巧；v6 改为在 aggregate_study 里直接加权", 1)

# 2.2 aggregate_study 加 weights
old_agg = '''def aggregate_study(probs, study_agg="mean"):
    """图级概率 (n_views, NUM_CLASSES) -> study 级 (NUM_CLASSES,)。"""
    if study_agg == "mean":
        return np.mean(probs, axis=0)
    if study_agg == "max":
        return np.max(probs, axis=0)
    raise SystemExit(f"STUDY_AGG 只能是 'mean' 或 'max', 实际 {study_agg!r}")'''
new_agg = '''def _view_weights(meta_rows):
    """study 内逐图权重：侧位 LAT_WEIGHT，其余（含空值）1.0。

    规则第六条允许同一 study 内多图聚合；这里只改聚合权重，不改任何预测值。
    """
    LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")
    out = np.ones(len(meta_rows), dtype=np.float64)
    for i, r in enumerate(meta_rows):
        v = str(r.get("ViewPosition", "") or "").strip().upper().replace(" ", "")
        if v in LAT:
            out[i] = LAT_WEIGHT
    return out


def aggregate_study(probs, study_agg="mean", weights=None):
    """图级概率 (n_views, NUM_CLASSES) -> study 级 (NUM_CLASSES,)。

    weights 非空时做加权均值 Σ w_i p_i / Σ w_i（v6 的侧位降权）；
    结果仍是 [0,1] 内的凸组合，不改变概率语义。
    """
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        s = float(w.sum())
        if s > 0 and len(w) == len(probs):
            return (np.asarray(probs, dtype=np.float64) * w[:, None]).sum(axis=0) / s
    if study_agg == "mean":
        return np.mean(probs, axis=0)
    if study_agg == "max":
        return np.max(probs, axis=0)
    raise SystemExit(f"STUDY_AGG 只能是 'mean' 或 'max', 实际 {study_agg!r}")'''
assert old_agg in t, "aggregate_study 未匹配"
t = t.replace(old_agg, new_agg, 1)

# 2.3 run_cost 调用点
old_c = '''        study_prob = aggregate_study(probs, study_agg)
        return study_prob, time.perf_counter() - ti'''
new_c = '''        _m = [rows[i] for i in kept]
        study_prob = aggregate_study(probs, study_agg, weights=_view_weights(_m))
        return study_prob, time.perf_counter() - ti'''
assert old_c in t, "run_cost 调用点未匹配"
t = t.replace(old_c, new_c, 1)

# 2.4 run_prediction 调用点
old_p = '''        probs = aggregate_study(results[study_rows[sid]], study_agg)'''
new_p = '''        _idx = study_rows[sid]
        probs = aggregate_study(results[_idx], study_agg,
                                weights=_view_weights([rows[i] for i in _idx]))'''
assert old_p in t, "run_prediction 调用点未匹配"
t = t.replace(old_p, new_p, 1)

open(p, "w", encoding="utf-8").write(t)
import py_compile
py_compile.compile(p, doraise=True)
print(f"  ✅ 补丁完成：aggregate_study 支持加权，两个调用点都传权重，LAT_WEIGHT={LAT_W}")

# ---------- 3) 校验 ----------
src = open(p, encoding="utf-8").read()
checks = [
    ("aggregate_study 有 weights 参数", "def aggregate_study(probs, study_agg=\"mean\", weights=None)" in src),
    ("run_cost 传了权重", "weights=_view_weights(_m)" in src),
    ("run_prediction 传了权重", "weights=_view_weights([rows[i] for i in _idx])" in src),
    ("_lateral_rescale 未被调用", "if USE_LATERAL_WEIGHT:" in src and src.count("_lateral_rescale(fused") == 1),
    ("LAT_WEIGHT = 0.2", f"LAT_WEIGHT = {LAT_W}" in src),
    ("Gate 仍是 0.225", "GATE_THRESHOLD = 0.225" in src),
]
for name, ok in checks:
    print(f"    {'✅' if ok else '❌'} {name}")

# ---------- 4) 打包 ----------
if os.path.exists(ZIP):
    os.remove(ZIP)
n = 0
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for dp, dn, fn in os.walk(V6):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            fp = os.path.join(dp, f)
            z.write(fp, os.path.relpath(fp, os.path.dirname(V6)))
            n += 1
print(f"\n  ✅ {os.path.basename(ZIP)}  {n} 文件  {os.path.getsize(ZIP)/1e6:.1f} MB")
with zipfile.ZipFile(ZIP) as z:
    print("    顶层:", sorted({i.filename.split('/')[0] for i in z.infolist()}))
    print("    入口:", "提交材料/code/predict_and_cost.py" in z.namelist())
    print("    zip:", "OK" if z.testzip() is None else "BAD")
