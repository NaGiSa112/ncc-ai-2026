"""组装第三版提交包（新 B3 + 新配比 + 新 Gate）。

参数（从 config 读，便于权重/Gate 定稿后一键重建）
------------------------------------------------
    B3_SHARE   0.15 ~ 0.90，按 B3 权重扫描的峰值取
    GATE       按 refit_gate.py 的建议取
    TAG        包目录后缀

成员
----
    tiny448_s42_merged.pt   ConvNeXt-Tiny 448 训练、合并数据、seed42
    tiny448_s43.pt          ConvNeXt-Tiny 448 训练、合并数据、seed43
    tiny512_s42_merged.pt   ConvNeXt-Tiny 512 训练、合并数据、448 推理
    b3_merged.pt            **EfficientNet-B3 384，合并数据重训**（替换旧 donor_v21）

    python tools/build_submission_v3.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import zipfile

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
DRAFT = os.path.join(ROOT, "国赛", "提交材料_草稿")
CFG_ENV = os.environ.get("BUILD_CONFIG")

B3_SHARE = 0.50          # ← 权重扫描定稿后改这里（或写 build_config.json）
GATE = 0.36              # ← Gate 重冻结后改这里
TAG = "v5"          # 由 build_config.json 的 version 字段覆盖

TINYS = [
    ("tiny448_s42_merged.pt", os.environ.get("V6_S42_CKPT")
     or os.path.join(RUNS, "guosai_448_s42", "last.pt")),
    ("tiny448_s43.pt", os.path.join(RUNS, "guosai_448_s43", "last.pt")),
    ("tiny512_s42_merged.pt", os.path.join(RUNS, "guosai_new42", "last.pt")),
]
B3 = ("b3_merged.pt", os.path.join(RUNS, "guosai_b3_merged", "last.pt"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16].upper()


def main() -> None:
    global B3_SHARE, GATE, TAG
    cfgp = CFG_ENV or os.path.join(ROOT, "国赛", f"提交材料_{TAG}", "build_config.json")
    CFG = cfgp
    if os.path.exists(CFG):
        c = json.load(open(CFG, encoding="utf-8"))
        B3_SHARE = c.get("b3_share", B3_SHARE)
        GATE = c.get("gate", GATE)
        TAG = str(c.get("version", TAG))
        print(f"  读到 build_config.json: version={TAG} B3={B3_SHARE:.2f} Gate={GATE:.2f}")
    else:
        print(f"  使用默认: B3={B3_SHARE:.2f} Gate={GATE:.2f}")

    base_out = os.path.join(ROOT, "国赛", f"提交材料_{TAG}")
    out = os.path.join(base_out, "提交材料")
    zip_path = os.path.join(base_out, f"提交材料_{TAG}.zip")
    if os.path.isdir(out):
        shutil.rmtree(out)
    for d in ("code/utils", "code/train", "model", "evidence", "licenses"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    # 代码（先把 Gate 写进草稿再复制）
    src_code = os.path.join(DRAFT, "code", "predict_and_cost.py")
    t = open(src_code, encoding="utf-8").read()
    import re
    t2 = re.sub(r"^GATE_THRESHOLD\s*=\s*[0-9.]+", f"GATE_THRESHOLD = {GATE:.3g}",
                t, count=1, flags=re.M)
    dst_code = os.path.join(out, "code", "predict_and_cost.py")
    open(dst_code, "w", encoding="utf-8").write(t2)
    import py_compile
    py_compile.compile(dst_code, doraise=True)
    src_utils = os.path.join(DRAFT, "code", "utils")
    for dp, dn, fn in os.walk(src_utils):
        dn[:] = [d for d in dn if d != "__pycache__"]
        rel = os.path.relpath(dp, src_utils)
        dst = os.path.join(out, "code", "utils", rel) if rel != "." else os.path.join(out, "code", "utils")
        os.makedirs(dst, exist_ok=True)
        for f in fn:
            if not f.endswith(".pyc"):
                shutil.copy2(os.path.join(dp, f), os.path.join(dst, f))
    print(f"  代码已复制，GATE_THRESHOLD = {GATE:.4g}")

    # 模型
    tiny_w = (1.0 - B3_SHARE) / len(TINYS)
    members = [{"name": n.replace(".pt", ""), "ckpt": f"model/{n}", "img_size": 448,
                "cache_size": 512, "norm": "per_image", "tta": False, "weight": tiny_w}
               for n, _ in TINYS]
    members.append({"name": "b3_merged", "ckpt": "model/b3_merged.pt", "img_size": 384,
                    "cache_size": 512, "norm": "per_image", "tta": False,
                    "weight": B3_SHARE})
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": members}
    json.dump(spec, open(os.path.join(out, "model", "deploy.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tot, hashes = 0, []
    for name, src in TINYS + [B3]:
        dst = os.path.join(out, "model", name)
        shutil.copy2(src, dst)
        tot += os.path.getsize(dst)
        hashes.append((name, os.path.getsize(dst), sha16(dst)))
    s = sum(m["weight"] for m in members)
    shares = " / ".join(f"{m['name'][:18]}={m['weight']/s*100:.1f}%" for m in members)
    print(f"  模型 {len(members)} 个，权重合计 {tot/1e6:.1f} MB（限 500）")
    print(f"  配比 {shares}")

    # 附属文件
    open(os.path.join(out, "code", "model.py"), "w", encoding="utf-8").write(
        '"""模型定义入口。"""\n'
        "from utils.cxr.models import build_model  # noqa: F401\n"
        "from utils.cxr.infer import load_checkpoint  # noqa: F401\n\n"
        '__all__ = ["build_model", "load_checkpoint"]\n')
    open(os.path.join(out, "code", "requirements.txt"), "w", encoding="utf-8").write(
        "# 推理依赖（官方环境：PyTorch 2.10.0 / CUDA 12.8 / Python 3.12）\n"
        "torch==2.10.0\ntorchvision\ntimm==1.0.31\n"
        "opencv-python-headless\nnumpy\npandas\nPillow\n")
    open(os.path.join(out, "code", "train", "README.md"), "w", encoding="utf-8").write(
        "# 训练脚本目录\n\n"
        "训练入口：`python -m cxr.train`（实现见 `utils/cxr/train.py`）。\n\n"
        "## 共同配方\n\n"
        "```bash\n"
        "python -m cxr.train \\\n"
        "  --cache-size 512 --epochs 12 --amp bf16 \\\n"
        "  --lr-backbone 1e-4 --lr-head 1e-3 --weight-decay 0.1 --warmup-epochs 2.0 \\\n"
        "  --label-smooth 0.03 --mixup 0.2 --cutmix 0.2 \\\n"
        "  --patient-smooth 0.3 --head-type lse --lse-alpha 0.25 --lse-tau 1.0 \\\n"
        "  --rot-deg 7.0 --scale-min 0.75 --rbc-prob 0.25 --erase-prob 0.25 \\\n"
        "  --distill-weight 0.0 \\\n"
        "  --fold-csv folds_merged.csv --train-folds 0,1,2,3,4,5\n"
        "```\n\n"
        "## 四个权重各自的差异\n\n"
        "| 权重 | --arch | --img-size | --batch-size | --seed | drop-path |\n"
        "|---|---|---|---|---|---|\n"
        "| tiny448_s42_merged.pt | convnext_tiny | 448 | 16 | 42 | 0.15 |\n"
        "| tiny448_s43.pt | convnext_tiny | 448 | 12 | 43 | 0.15 |\n"
        "| tiny512_s42_merged.pt | convnext_tiny | 512 | 16 | 42 | 0.15 |\n"
        "| b3_merged.pt | efficientnet_b3 | 384 | 12 | 42 | 0.10 |\n\n"
        "**训练数据**：赛方提供的全部训练集（旧 30,344 图 + 新增 13,101 图 = 43,445 图）。\n"
        "`--train-folds 0,1,2,3,4` 覆盖官方 valid 之外的全部数据。\n\n"
        "## 关于 b3_merged 的验证集说明\n\n"
        "该权重训练时 fold 5 在训练集内，其训练日志中的 `val_auc 0.9158` 是**样本内**数字，\n"
        "**不作为泛化指标**；其泛化表现以官方 valid 上的九类主指标为准（见 evidence）。\n")

    # evidence
    open(os.path.join(out, "evidence", "README.md"), "w", encoding="utf-8").write(
        "# 复现与验证证据\n\n"
        "## 推理配置\n"
        f"- 成员 1–3：ConvNeXt-Tiny，均按 **448** 送入、per_image 归一化、无 TTA，各 {(1-B3_SHARE)/3*100:.1f}%\n"
        f"- 成员 4：EfficientNet-B3（**合并数据重训**），384、**per_image** 归一化、无 TTA，{B3_SHARE*100:.1f}%\n"
        "- 融合：half_power = 0.5·mean + 0.5·sqrt(mean_sq)，按权重和归一\n"
        "- 检查级聚合：**同一 study 内多图等权平均**（官方 `STUDY_AGG=mean`）\n"
        "- **不做任何跨 study / 跨患者的聚合**（规则第五条第 2 款）\n"
        "- 推理精度：**FP16**；`cudnn.benchmark=False`（保证计时确定性）\n\n"
        "## 相对上一版（q2，平台 61.77）的单一变量\n"
        "- 把 `donor_v21.pt`（旧数据训练，单模型合并 0.5807）换成 `b3_merged.pt`"
        "（合并 43,445 图重训，单模型合并 0.6015）\n"
        f"- 配比由 B3 15% 调为 {B3_SHARE*100:.0f}%（按 valid 权重扫描峰值）\n"
        "- 成员数、分辨率、TTA、精度、聚合方式**全部未变** ⇒ 延迟与显存不变\n\n"
        "## 体积\n"
        f"- 推理实际加载权重：**{tot/1e6:.1f} MB**（限 500 MB）\n\n"
        "## 副指标\n"
        f"- Gate = **{GATE:.2f}**（在未参与训练的官方 valid 上按 support-weighted F1 选定后冻结）\n\n"
        "## 离线复现\n"
        "```bash\n"
        "python code/predict_and_cost.py \\\n"
        "    --data_root <测试集根目录绝对路径> --meta <test_merge.csv 绝对路径> --out_dir <输出目录>\n"
        "```\n")

    open(os.path.join(out, "licenses", "LICENSES.md"), "w", encoding="utf-8").write(
        "# 预训练权重与许可证\n\n"
        "## 1. ConvNeXt-Tiny（3 个成员）\n"
        "- 上游：`torchvision.models.convnext_tiny`，ImageNet-1K 预训练\n"
        "- 预训练主数据集：**ImageNet-1K**（通用自然图像）→ 符合规则第一条\n"
        "- 许可证：BSD-3-Clause\n\n"
        "## 2. EfficientNet-B3（b3_merged.pt）\n"
        "- 架构：EfficientNet-B3，**本队用赛方数据自行重训**\n"
        "- 预训练主干：ImageNet（通用自然图像）→ 符合规则第一条\n"
        "- 许可证：Apache-2.0（EfficientNet 官方实现）\n"
        "- **非 NC / 非 gated / 非医学预训练**\n\n"
        "## 3. 声明\n"
        "- 全部预训练权重均为**非医学领域**通用预训练\n"
        "- 训练数据仅来自赛方提供的训练集；未使用任何外部数据集\n"
        "- 未使用知识蒸馏；未生成伪标签\n")

    rows = "\n".join(f"| {n} | {sz/1e6:.1f} | {h} |" for n, sz, h in hashes)
    open(os.path.join(out, "模型核验材料与数据申明清单.md"), "w", encoding="utf-8").write(
        "# 模型核验材料与数据申明清单（草稿）\n\n"
        f"| 文件 | 大小(MB) | SHA256 前16位 |\n|---|---|---|\n{rows}\n\n"
        f"- 权重合计 **{tot/1e6:.1f} MB**（限 500）\n"
        f"- 融合配比：3×Tiny 各 {(1-B3_SHARE)/3*100:.1f}%，B3 {B3_SHARE*100:.1f}%\n"
        f"- Gate **{GATE:.2f}**；推理精度 **FP16**；无 TTA；无跨 study 聚合\n"
        "- **验证集未并入训练**（train-folds 0-4 覆盖 valid 之外的全部数据）\n"
        "- 注意：`b3_merged` 训练日志里的 val_auc 0.9158 是 fold 5 样本内数，不作泛化指标\n")

    try:
        import shutil as _sh
        _sh.copy2(os.path.join(ROOT, "国赛", "提交材料_q2", "队长名_提交材料",
                               "模型核验材料与数据申明清单.xlsx"),
                  os.path.join(out, "模型核验材料与数据申明清单.xlsx"))
    except Exception:
        pass

    if os.path.exists(zip_path):
        os.remove(zip_path)
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for dp, dn, fn in os.walk(out):
            dn[:] = [d for d in dn if d != "__pycache__"]
            for f in fn:
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, os.path.dirname(out)))
                n += 1
    print(f"\n  ✅ {zip_path}")
    print(f"     {n} 个文件  {os.path.getsize(zip_path)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
