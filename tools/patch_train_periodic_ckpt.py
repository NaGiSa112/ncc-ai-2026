"""给训练器加"每 N 轮存一份 checkpoint"，用环境变量控制（默认关闭）。

为什么需要
---------
`cxr.train` 只存 `best.pt` / `last.pt`。
但 DINOv2 要跑 120 轮，**如果 120 轮本身是过拟合的，只留 last.pt 就白跑了** ——
存下第 20/40/60/80/100/120 轮，就能在 fold 5 上逐点评估，看曲线什么时候转头。

设计
----
- 开关：环境变量 `CXR_SAVE_EVERY=N`（默认不设 = 完全不变）
- 落盘：`<run_dir>/e{N:03d}.pt`，内容与 `last.pt` 同结构
- 只增不改：不动 `best.pt` / `last.pt` 的任何逻辑

    python tools/patch_train_periodic_ckpt.py            # 打补丁
    python tools/patch_train_periodic_ckpt.py --revert    # 撤销
"""
from __future__ import annotations

import hashlib
import py_compile
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TARGET = r"E:\挑战赛\src_guosai\cxr\train.py"

ANCHOR = """        torch.save({"model": eval_model.state_dict(), "arch": cfg.arch,
                    "img_size": cfg.img_size, "n_aux": n_aux, "n_view": n_view, "epoch": epoch, "cfg": cfg.__dict__},
                   os.path.join(run_dir, "last.pt"))"""

NEW = """        torch.save({"model": eval_model.state_dict(), "arch": cfg.arch,
                    "img_size": cfg.img_size, "n_aux": n_aux, "n_view": n_view, "epoch": epoch, "cfg": cfg.__dict__},
                   os.path.join(run_dir, "last.pt"))
        # 可选：每 N 轮存一份（CXR_SAVE_EVERY=N，默认不设=不启用）
        _save_every = int(os.environ.get("CXR_SAVE_EVERY", "0") or 0)
        if _save_every > 0 and (epoch % _save_every == 0 or epoch == cfg.epochs):
            torch.save({"model": eval_model.state_dict(), "arch": cfg.arch,
                        "img_size": cfg.img_size, "n_aux": n_aux, "n_view": n_view,
                        "epoch": epoch, "cfg": cfg.__dict__},
                       os.path.join(run_dir, f"e{epoch:03d}.pt"))"""


def main() -> None:
    revert = "--revert" in sys.argv
    t = open(TARGET, encoding="utf-8").read()

    if revert:
        if NEW not in t:
            print("  ⏭  未打补丁，无需撤销")
            return
        open(TARGET, "w", encoding="utf-8").write(t.replace(NEW, ANCHOR, 1))
        print("  ✅ 已撤销")
        return

    if "CXR_SAVE_EVERY" in t:
        print("  ⏭  已有周期存盘逻辑，跳过")
        return
    if ANCHOR not in t:
        raise SystemExit("锚点未找到（train.py 版本不匹配）")
    t = t.replace(ANCHOR, NEW, 1)
    open(TARGET, "w", encoding="utf-8").write(t)
    py_compile.compile(TARGET, doraise=True)
    print("  ✅ 已打补丁并编译通过")
    print(f"     md5 {hashlib.md5(open(TARGET,'rb').read()).hexdigest()}")
    print("     用法：训练时设 CXR_SAVE_EVERY=20 ⇒ 存 e020/e040/…/最后一轮")


if __name__ == "__main__":
    main()
