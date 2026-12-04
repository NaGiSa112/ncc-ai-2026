"""给提交包加"全局 CLAHE"开关（对应"四只成员都用 CLAHE"的方案）。

为什么是全局开关而不是逐成员
--------------------------
逐成员预处理要改 `prep()` 的缓存键、在 GPU 张量上做 CPU 的 cv2 运算、
或者让 `preprocess()` 返回两份图 —— 复杂且容易引入口径漂移。

而评审 R1 本来就指出：**CLAHE 要重训全部 4 只才公平**（否则混合输入分布）。
既然四只都带，用一个全局开关最干净，也最小化对现有 75.35 ms 路径的改动。

改动点（只有一处）
----------------
`predict_and_cost.py` 的 `preprocess()`：在"统一到 CACHE_SIZE"之后、
返回 1 通道 0..255 张量之前，插入 CLAHE。

与训练侧的一致性
--------------
训练在 `src_guosai/cxr/data.py` 里对**512 缓存图**做 CLAHE（clipLimit=2.0, tile=8×8），
再做缩放/增强。包内在 `preprocess()` 里也是先到 CACHE_SIZE（=512）再 CLAHE —— 位置一致。

    python tools/patch_pkg_clahe.py --pkg 国赛\\提交材料_v7\\提交材料
    python tools/patch_pkg_clahe.py --pkg <目录> --revert
"""
from __future__ import annotations

import argparse
import hashlib
import os
import py_compile
import sys

ROOT = r"E:\挑战赛"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ANCHOR = """    gray = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] != CACHE_SIZE or gray.shape[1] != CACHE_SIZE:
        gray = cv2.resize(gray, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)"""

NEW = """    gray = img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] != CACHE_SIZE or gray.shape[1] != CACHE_SIZE:
        gray = cv2.resize(gray, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)
    if USE_CLAHE:
        # 与训练侧 src_guosai/cxr/data.py 完全相同的参数与位置（512 方图、缩放前）
        gray = _CLAHE_OP.apply(np.ascontiguousarray(gray))"""

FLAG_ANCHOR = "GATE_THRESHOLD = "
FLAG_NEW = """# --- CLAHE（对比度受限自适应直方图均衡）---
# 训练侧由 CXR_CLAHE=1 开启；此处与其同参数，保证训练/推理一致。
USE_CLAHE = True
_CLAHE_OP = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

GATE_THRESHOLD = """


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True, help="包内 提交材料 目录")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()

    f = os.path.join(a.pkg, "code", "predict_and_cost.py")
    if not os.path.exists(f):
        raise SystemExit(f"找不到 {f}")
    t = open(f, encoding="utf-8").read()

    if a.revert:
        t = t.replace(NEW, ANCHOR, 1)
        t = t.replace(FLAG_NEW, FLAG_ANCHOR, 1)
        open(f, "w", encoding="utf-8").write(t)
        print(f"  ✅ 已撤销")
        return

    if "USE_CLAHE = True" in t:
        print("  ⏭  该包已有 CLAHE 开关，跳过")
        return
    if ANCHOR not in t:
        raise SystemExit("preprocess 锚点未找到（版本不匹配）")
    if FLAG_ANCHOR not in t:
        raise SystemExit("GATE_THRESHOLD 锚点未找到")

    t = t.replace(ANCHOR, NEW, 1)
    t = t.replace(FLAG_ANCHOR, FLAG_NEW, 1)
    open(f, "w", encoding="utf-8").write(t)
    py_compile.compile(f, doraise=True)
    print(f"  ✅ 已打补丁并编译通过: {os.path.relpath(f, ROOT)}")
    print(f"     两处插入：USE_CLAHE 常量 + preprocess() 内的 CLAHE.apply")
    print(f"     md5 {hashlib.md5(open(f,'rb').read()).hexdigest()}")
    print("\n  ⚠️ 进包前必须确认：四只成员**全部**带 CLAHE 训练，否则输入分布不一致")


if __name__ == "__main__":
    main()
