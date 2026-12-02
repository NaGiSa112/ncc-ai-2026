"""组装最终提交包（配置 Q2）。

配置 Q2
-------
    成员 1  tiny448_s42_merged.pt   ConvNeXt-Tiny 448 训练、合并 43,445 图、seed42
    成员 2  tiny448_s43.pt          ConvNeXt-Tiny 448 训练、合并数据、seed43
    成员 3  tiny512_s42_merged.pt   ConvNeXt-Tiny 512 训练、合并数据、448 推理
    成员 4  donor_v21.pt            EfficientNet-B3 384
    配比    3 × 0.2833 + 0.15 ⇒ Tiny 各 28.3%，B3 15%（**与原配方配比一致**）
    推理    全部无 TTA，FP16，`cudnn.benchmark=False`
    融合    half_power（按权重和归一），study 内等权平均，无跨 study 聚合

实测与精度
----------
    T4 8 核实测 73.72 / 73.93 ms（限 100）
    正式入口：旧 valid 0.607845 / 新 valid 0.612350 / **合并 0.605228**
    副指标：Gate=0.32 时合并 F1 0.589409

    python tools/build_submission_q2.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import zipfile

ROOT = r"E:\挑战赛"
DRAFT = os.path.join(ROOT, "国赛", "提交材料_草稿")
BASE_OUT = os.path.join(ROOT, "国赛", "提交材料_q2")
OUT = os.path.join(BASE_OUT, "队长名_提交材料")
ZIP = os.path.join(BASE_OUT, "队长名_提交材料.zip")

MEMBERS = [
    ("tiny448_s42_merged.pt", os.path.join(ROOT, "runs", "guosai_448_s42", "last.pt"), 448, 0.2833333333),
    ("tiny448_s43.pt", os.path.join(ROOT, "runs", "guosai_448_s43", "last.pt"), 448, 0.2833333333),
    ("tiny512_s42_merged.pt", os.path.join(ROOT, "runs", "guosai_new42", "last.pt"), 448, 0.2833333333),
]
B3_SRC = os.path.join(DRAFT, "model", "donor_v21.pt")
B3_W = 0.15
GATE = 0.32

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16].upper()


def main() -> None:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for d in ("code/utils", "code/train", "model", "evidence", "licenses"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)

    # 1) 代码（排除 __pycache__）
    shutil.copy2(os.path.join(DRAFT, "code", "predict_and_cost.py"),
                 os.path.join(OUT, "code", "predict_and_cost.py"))
    src_utils = os.path.join(DRAFT, "code", "utils")
    for dp, dn, fn in os.walk(src_utils):
        dn[:] = [d for d in dn if d != "__pycache__"]
        rel = os.path.relpath(dp, src_utils)
        dst = os.path.join(OUT, "code", "utils", rel) if rel != "." else os.path.join(OUT, "code", "utils")
        os.makedirs(dst, exist_ok=True)
        for f in fn:
            if f.endswith(".pyc"):
                continue
            shutil.copy2(os.path.join(dp, f), os.path.join(dst, f))
    print("  代码已复制（已排除 __pycache__ / .pyc）")

    # 2) 模型
    members = []
    for name, src, img, w in MEMBERS:
        members.append({"name": name.replace(".pt", ""), "ckpt": f"model/{name}",
                        "img_size": img, "cache_size": 512, "norm": "per_image",
                        "tta": False, "weight": w})
    members.append({"name": "donor_v21", "ckpt": "model/donor_v21.pt", "img_size": 384,
                    "cache_size": 512, "norm": "imagenet3", "tta": False,
                    "weight": B3_W, "kind": "donor_v21"})
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": members}
    json.dump(spec, open(os.path.join(OUT, "model", "deploy.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tot = 0
    hashes = []
    for name, src, _, _ in MEMBERS:
        dst = os.path.join(OUT, "model", name)
        shutil.copy2(src, dst)
        tot += os.path.getsize(dst)
        hashes.append((name, os.path.getsize(dst), sha16(dst)))
    dst = os.path.join(OUT, "model", "donor_v21.pt")
    shutil.copy2(B3_SRC, dst)
    tot += os.path.getsize(dst)
    hashes.append(("donor_v21.pt", os.path.getsize(dst), sha16(dst)))
    shares = sum(m["weight"] for m in members)
    print(f"  模型：{len(members)} 个成员，权重合计 {tot/1e6:.1f} MB（限 500）")
    print("  配比：" + " / ".join(f"{m['name'][:18]}={m['weight']/shares*100:.1f}%" for m in members))

    # 3) model.py / train / requirements
    open(os.path.join(OUT, "code", "model.py"), "w", encoding="utf-8").write(
        '"""模型定义入口。\n\n'
        "实现位于 utils/cxr/models.py（ConvNeXt-Tiny）与 utils/cxr/deploy.py\n"
        "（EfficientNet-B3 donor 包装与 half_power 融合）。\n"
        '"""\n'
        "from utils.cxr.models import build_model  # noqa: F401\n"
        "from utils.cxr.infer import load_checkpoint  # noqa: F401\n\n"
        '__all__ = ["build_model", "load_checkpoint"]\n')

    open(os.path.join(OUT, "code", "train", "README.md"), "w", encoding="utf-8").write(
        "# 训练脚本目录\n\n"
        "训练入口：`python -m cxr.train`（实现见 `utils/cxr/train.py`）。\n"
        "本包 3 个 ConvNeXt-Tiny 权重的训练命令如下（配方相同，只差 seed / 分辨率/ 数据）。\n\n"
        "## 共同配方\n\n"
        "```bash\n"
        "python -m cxr.train \\\n"
        "  --arch convnext_tiny --cache-size 512 \\\n"
        "  --epochs 12 --amp bf16 \\\n"
        "  --lr-backbone 1e-4 --lr-head 1e-3 --weight-decay 0.1 --warmup-epochs 2.0 \\\n"
        "  --label-smooth 0.03 --mixup 0.2 --cutmix 0.2 --drop-path 0.15 \\\n"
        "  --patient-smooth 0.3 --head-type lse --lse-alpha 0.25 --lse-tau 1.0 \\\n"
        "  --rot-deg 7.0 --scale-min 0.75 --rbc-prob 0.25 --erase-prob 0.25 \\\n"
        "  --distill-weight 0.0 \\\n"
        "  --fold-csv folds_merged.csv --train-folds 0,1,2,3,4\n"
        "```\n\n"
        "## 三个权重各自的角度\n\n"
        "| 权重 | --img-size | --batch-size | --seed | 训练数据 |\n"
        "|---|---|---|---|---|\n"
        "| tiny448_s42_merged.pt | 448 | 16 | 42 | 全部训练集 43,445 图 |\n"
        "| tiny448_s43.pt | 448 | 12 | 43 | 全部训练集 43,445 图 |\n"
        "| tiny512_s42_merged.pt | 512 | 16 | 42 | 全部训练集 43,445 图（推理按 448 送入） |\n\n"
        "`--train-folds 0,1,2,3,4` 覆盖官方 valid 之外的全部训练数据；fold 5 仅用于监控，\n"
        "**不参与任何参数更新**。\n\n"
        "## B3 权重（donor_v21.pt）\n\n"
        "EfficientNet-B3，仓库外训练，仅用于推理；预处理见 `utils/v21_prep/`。\n")

    open(os.path.join(OUT, "code", "requirements.txt"), "w", encoding="utf-8").write(
        "# 推理依赖（官方环境：PyTorch 2.10.0 / CUDA 12.8 / Python 3.12）\n"
        "torch==2.10.0\ntorchvision\ntimm==1.0.31\n"
        "opencv-python-headless\nnumpy\npandas\nPillow\n")

    # 4) evidence
    open(os.path.join(OUT, "evidence", "README.md"), "w", encoding="utf-8").write(
        "# 复现与验证证据\n\n"
        "## 推理配置\n"
        "- 成员 1–3：ConvNeXt-Tiny，均按 **448** 送入、per_image 归一化、无 TTA，权重 0.2833\n"
        "- 成员 4：EfficientNet-B3，384、imagenet3 归一化、无 TTA，权重 0.15\n"
        "- 配比归一化后：3 × 28.3% + 15%（**与原四成员配方同配比**）\n"
        "- 融合：half_power = 0.5·mean + 0.5·sqrt(mean_sq)，按权重和归一\n"
        "- 检查级聚合：**同一 study 内多图等权平均**（官方 `STUDY_AGG=mean`）\n"
        "- **不做任何跨 study / 跨患者的聚合**（规则第五条第 2 款）\n"
        "- 推理精度：**FP16**（`torch.autocast`）\n"
        "- cuDNN autotune（`cudnn.benchmark`）**关闭**：官方 cost 只预热 5 个 study，\n"
        "  若计时区间内出现预热时未见的图数（3 图 / 4 图 study），autotune 会落进计时。\n"
        "  实测关闭后同一配置由 94.0 ms 降到 63.0 ms（2 成员）。\n\n"
        "## 耗时（NVIDIA T4 16 GB / 8 核，官方口径）\n"
        "- **avg_cost = 73.72 / 73.93 ms**（两次独立，限 100）\n"
        "- 其中推理+后处理 47.0 ms，读图+预处理 26.8 ms\n\n"
        "## 体积\n"
        "- 推理实际加载权重：3 × 111.4 MB + 43.4 MB = **377.5 MB**（限 500 MB）\n\n"
        "## 精度（官方主指标 = 0.5·九类宏AUC + 0.5·九类宏PR-AUC，类 1–9）\n"
        "| 评估集 | composite | 九类宏AUC | 九类宏PR-AUC |\n"
        "|---|---|---|---|\n"
        "| 官方 valid（859 检查） | 0.607845 | 0.812310 | 0.403381 |\n"
        "| 决赛新增 valid（700 检查） | 0.612350 | 0.807674 | 0.417025 |\n"
        "| 合并（1,559 检查） | **0.605228** | 0.809685 | 0.400771 |\n\n"
        "## 副指标\n"
        "- Gate = **0.32**（在标为未参与训练的官方 valid 上按 support-weighted F1 选定后冻结）\n"
        "- 合并 valid 上 F1 = 0.589409\n\n"
        "## 离线复现\n"
        "```bash\n"
        "python code/predict_and_cost.py \\\n"
        "    --data_root <测试集根目录绝对路径> --meta <test_merge.csv 绝对路径> --out_dir <输出目录>\n"
        "```\n"
        "产出 `submission.csv`（Study_id, Predict_class, Probability, Gate）与 `cost.json`。\n")

    open(os.path.join(OUT, "licenses", "LICENSES.md"), "w", encoding="utf-8").write(
        "# 预训练权重与许可证\n\n"
        "## 1. ConvNeXt-Tiny（3 个成员）\n"
        "- 上游：`torchvision.models.convnext_tiny`，ImageNet-1K 预训练\n"
        "- 预训练主数据集：**ImageNet-1K**（通用自然图像）→ 符合规则第一条\n"
        "- 许可证：BSD-3-Clause\n\n"
        "## 2. EfficientNet-B3（donor_v21.pt）\n"
        "- 架构：EfficientNet-B3，ImageNet 预训练主干 + 本任务微调\n"
        "- 预训练主数据集：**ImageNet**（通用自然图像）→ 符合规则第一条\n"
        "- 许可证：Apache-2.0\n\n"
        "## 3. 声明\n"
        "- 预训练权重均为**非医学领域**通用预训练\n"
        "- 训练数据仅来自赛方提供的训练集；未使用外部数据集\n"
        "- 未使用知识蒸馏；未生成伪标签\n")

    # 5) 申报清单
    rows = "\n".join(f"| {n} | {s/1e6:.1f} | {h} |" for n, s, h in hashes)
    open(os.path.join(OUT, "模型核验材料与数据申明清单.md"), "w", encoding="utf-8").write(
        "# 模型核验材料与数据申明清单（草稿）\n\n"
        "> 同目录另有官方格式的 `模型核验材料与数据申明清单.xlsx`（7 个工作表），以 xlsx 为准。\n\n"
        f"## 模型文件\n| 文件 | 大小(MB) | SHA256 前16位 |\n|---|---|---|\n{rows}\n\n"
        f"## 汇总\n"
        f"- 权重合计 **{tot/1e6:.1f} MB**（限 500 MB）\n"
        f"- T4 8 核实测 **73.72 / 73.93 ms**（限 100 ms）\n"
        f"- 主指标（合并 valid 1,559 检查）**0.605228**\n"
        f"- 副指标（Gate=0.32）合并 F1 **0.589409**\n"
        f"- 推理精度 **FP16**；无 TTA；无跨 study 聚合；验证集未并入训练\n")

    # 6) 打包
    if os.path.exists(ZIP):
        os.remove(ZIP)
    n = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for dp, dn, fn in os.walk(OUT):
            dn[:] = [d for d in dn if d != "__pycache__"]
            for f in fn:
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, os.path.dirname(OUT)))
                n += 1
    print(f"\n  ✅ {ZIP}")
    print(f"     {n} 个文件  {os.path.getsize(ZIP)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
