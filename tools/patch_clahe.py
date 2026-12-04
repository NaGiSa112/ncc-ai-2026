"""给训练与推理加上可选的 CLAHE（对比度受限自适应直方图均衡）。

为什么要做
----------
**CLAHE 是 CXR 领域最标准的预处理之一，而我们的管线里从来没有。**
今天的负结果清单里没有任何一条涉及它 —— 它是一个真正没试过的维度。

一致性要求（最关键）
------------------
训练与推理**必须做完全相同的变换**，否则等于换了个输入分布。
本补丁把 CLAHE 放在**同一个位置**：拿到 512 方图之后、缩放/增强之前。

    data.py   : img = cache[j]  →  CLAHE  →  _augment(缩放/裁剪/…)  →  归一化
    infer.py  : img            →  CLAHE  →  resize                    →  归一化

开关：环境变量 `CXR_CLAHE=1`（默认关，不影响任何既有行为）。
参数固定为 clipLimit=2.0、tileGridSize=8×8（文献常用值，不调）。

    python tools/patch_clahe.py           # 打补丁
    python tools/patch_clahe.py --revert   # 撤销
"""
from __future__ import annotations

import os
import sys

ROOT = r"E:\挑战赛"
DATA = os.path.join(ROOT, "src_guosai", "cxr", "data.py")
INFER = os.path.join(ROOT, "src", "cxr", "infer.py")

DATA_ANCHOR = """        else:
            img = np.asarray(self.cache[j], dtype=np.uint8)"""
DATA_NEW = """        else:
            img = np.asarray(self.cache[j], dtype=np.uint8)
            if _CLAHE is not None:
                img = _CLAHE.apply(np.ascontiguousarray(img))"""

DATA_IMPORT_ANCHOR = "import numpy as np"
DATA_IMPORT_NEW = """import numpy as np

# --- 可选 CLAHE（CXR 经典预处理）。由环境变量 CXR_CLAHE=1 开启；默认关闭 ---
_CLAHE = None
if os.environ.get("CXR_CLAHE", "").strip() not in ("", "0", "false", "False"):
    try:
        import cv2 as _cv2

        _CLAHE = _cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    except Exception:                                   # pragma: no cover
        _CLAHE = None"""

INFER_ANCHOR = """    t = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0).unsqueeze(0)"""
INFER_NEW = """    if _CLAHE is not None:
        img = _CLAHE.apply(np.ascontiguousarray(img))
    t = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0).unsqueeze(0)"""

INFER_IMPORT_ANCHOR = "import numpy as np"

INFER_IMPORT_NEW = """import numpy as np

# --- 与 data.py 完全相同的可选 CLAHE ---
_CLAHE = None
if os.environ.get("CXR_CLAHE", "").strip() not in ("", "0", "false", "False"):
    try:
        import cv2 as _cv2

        _CLAHE = _cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    except Exception:                                   # pragma: no cover
        _CLAHE = None"""

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def patch(path, anchors, revert=False):
    t = open(path, encoding="utf-8").read()
    if revert:
        for new, old in anchors:
            if new in t:
                t = t.replace(new, old, 1)
        open(path, "w", encoding="utf-8").write(t)
        return "reverted"
    done = 0
    for new, old in anchors:
        if new in t:
            continue
        if old not in t:
            raise SystemExit(f"锚点未找到于 {os.path.basename(path)}:\n{old[:90]}")
        t = t.replace(old, new, 1)
        done += 1
    open(path, "w", encoding="utf-8").write(t)
    return f"{done} 处"


def main() -> None:
    revert = "--revert" in sys.argv
    a = [(DATA_NEW, DATA_ANCHOR), (DATA_IMPORT_NEW, DATA_IMPORT_ANCHOR)]
    b = [(INFER_NEW, INFER_ANCHOR), (INFER_IMPORT_NEW, INFER_IMPORT_ANCHOR)]
    print(f"  data.py : {patch(DATA, a, revert)}")
    print(f"  infer.py: {patch(INFER, b, revert)}")
    if not revert:
        print("\n  用法：训练与推理都要设 CXR_CLAHE=1")
        print("    训练: CXR_CLAHE=1 python -m cxr.train ...")
        print("    推理: CXR_CLAHE=1 python tools/eval_single_slot.py ...")
        print("  ⚠️ 两者必须同时设置，否则输入分布不一致")


if __name__ == "__main__":
    main()
