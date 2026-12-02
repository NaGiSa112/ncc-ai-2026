"""枚举 timm 里可用的预训练骨干，按「许可 / 规模 / 是否适合 T4 预算」分类。

规则约束（国赛文件/规则全文.txt）
--------------------------------
* 预训练主数据集必须是**通用自然图像**（ImageNet / LAION / LVD 等）
  ⇒ **医学影像预训练一律不可用**（重度违规）
* gated 模型不接受；**NC 类许可可用，但须在申报清单申明**
* 教师权重不计入 500 MB（推理不调用时）

筛选目标
--------
我们要找的是「与现有 3×ConvNeXt-Tiny + EfficientNet-B3 **架构不同**」的成员
（队友实测异构融合 +0.0071，远超数据红利），同时**推理预算允许**：
当前 v3 用 75.5 ms，上限 100 ms ⇒ 新成员最多吃 ~20 ms。

T4 上 448 分辨率单次前向的参考：ConvNeXt-Tiny ≈ 20 ms（批1）。
参数更小 / 分辨率更低的骨干才吃得下。

    python tools/scan_timm_candidates.py
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 已知的医学预训练模型族（绝不能碰）
MEDICAL = ("rad-dino", "raddino", "medsiglip", "biomedclip", "maira", "chexagent",
           "retfound", "medclip", "cxr", "chestx", "biovil", "medgemma")
# gated（不接受）
GATED = ("dinov3", "sam2", "llava", "qwen", "internvl")


def main() -> None:
    import timm

    entries = []
    for name in timm.list_pretrained():
        try:
            cfg = timm.get_pretrained_cfg(name)
        except Exception:
            continue
        lic = str(getattr(cfg, "license", "") or "").lower()
        src = str(getattr(cfg, "hf_hub_id", "") or "")
        entries.append((name, lic, src))

    print(f"  timm {timm.__version__} 共 {len(entries)} 个预训练条目\n")

    # 许可分布
    from collections import Counter
    c = Counter()
    for _, lic, _ in entries:
        if not lic:
            c["(未标注)"] += 1
        elif "nc" in lic.split() or "non-commercial" in lic:
            c["NC/非商用"] += 1
        elif "apache" in lic or "mit" in lic or "bsd" in lic:
            c["宽松(Apache/MIT/BSD)"] += 1
        elif "cc" in lic:
            c["CC(需看具体)"] += 1
        else:
            c[lic[:24]] += 1
    print("  === 许可分布（timm 元数据）")
    for k, v in c.most_common(10):
        print(f"    {k:<26} {v}")

    print("\n  === 明确标为非商用的条目（NC 现在可用，需申报）")
    nc = [(n, l) for n, l, _ in entries if "nc" in l.split() or "non-commercial" in l]
    for n, l in nc[:40]:
        print(f"    {n:<52} {l}")
    if len(nc) > 40:
        print(f"    … 还有 {len(nc)-40} 个")

    print("\n  === 医学相关的条目（一律排除）")
    med = [(n, l) for n, l, _ in entries if any(k in n.lower() for k in MEDICAL)]
    if med:
        for n, l in med[:20]:
            print(f"    ⛔ {n:<50} {l}")
    else:
        print("    （timm 预训练清单里未出现医学族）")


if __name__ == "__main__":
    main()
