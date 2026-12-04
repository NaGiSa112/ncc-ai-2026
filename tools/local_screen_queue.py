"""本地筛选队列：等到 00:00 再开始跑 10 个折诚实臂（用户要求把本地先空出来）。

背景
----
`gpu_pipeline2.py` 原本会串行接 10 个筛选臂。现在改成：
**第 4 段（tiny448_s42_e20）跑完后停住，本地空出来；00:00 再由本脚本接手。**

每个臂：
- 训 folds 0-4（30,344 图），12 轮 ⇒ 对 fold 5 诚实
- 训完**自动**用 fold 5 尺子评估（MDE 0.0027）并落盘 `reports/折诚实臂_<tag>.json`

判据（写死，避免误读）
--------------------
- 只有 |Δ| > **0.0027** 且 P(Δ>0) 明显偏离 0.5 才算"过线"
- **样本内的 val_auc 不参与判断**，只用来看是否收敛

    python tools/local_screen_queue.py            # 等到 00:00
    python tools/local_screen_queue.py --now       # 立刻开始（调参用）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
RUNS = os.path.join(ROOT, "runs")
LOG = os.path.join(RUNS, "local_screen_queue.log")

BASE = ["--cache-size", "512",
        "--lr-backbone", "0.0001", "--lr-head", "0.001",
        "--weight-decay", "0.1", "--warmup-epochs", "2.0",
        "--label-smooth", "0.03", "--mixup", "0.2", "--cutmix", "0.2",
        "--ema", "0.0", "--amp", "bf16",
        "--patient-smooth", "0.3", "--head-type", "lse",
        "--lse-alpha", "0.25", "--lse-tau", "1.0",
        "--rot-deg", "7.0", "--scale-min", "0.75",
        "--rbc-prob", "0.25", "--erase-prob", "0.25",
        "--workers", "0", "--distill-weight", "0.0",
        "--fold-csv", "merged/folds_merged.csv",
        "--valid-fold", "5", "--train-folds", "0,1,2,3,4",
        "--arch", "convnext_tiny", "--img-size", "448", "--batch-size", "16",
        "--epochs", "12", "--drop-path", "0.15", "--seed", "42"]

JOBS = [
    ("fh_mixup40",    ["--mixup", "0.4", "--cutmix", "0.4"], "mixup/cutmix 0.2→0.4"),
    ("fh_noaug_mix",  ["--mixup", "0.0", "--cutmix", "0.0"], "关掉 mixup/cutmix"),
    ("fh_ls10",       ["--label-smooth", "0.10"], "label_smooth 0.03→0.10"),
    ("fh_pat50",      ["--patient-smooth", "0.5"], "patient_smooth 0.3→0.5"),
    ("fh_pat00",      ["--patient-smooth", "0.0"], "关掉 patient_smooth"),
    ("fh_warmup40",   ["--warmup-epochs", "4.0"], "warmup 2→4"),
    ("fh_lr2e4",      ["--lr-backbone", "0.0002"], "lr_backbone 1e-4→2e-4"),
    ("fh_bs24",       ["--batch-size", "24"], "batch 16→24"),
    ("fh_dp25",       ["--drop-path", "0.25"], "drop_path 0.15→0.25"),
    ("fh_scale90",    ["--scale-min", "0.90"], "裁剪下限 0.75→0.90"),
]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m: str) -> None:
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    os.makedirs(RUNS, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done_epochs(p: str) -> int:
    if not os.path.exists(p):
        return 0
    try:
        return len(json.load(open(p, encoding="utf-8"))["history"])
    except Exception:
        return 0


def gpu_busy() -> bool:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout
        # 桌面程序也占一点显存，这里只看是否有 python 训练进程
        ps = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -match 'cxr.train' }).Count"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return ps not in ("", "0")
    except Exception:
        return False


def wait_until(hhmm: str) -> None:
    """等到下一个 HH:MM（本地时间）。

    ⚠️ 不能用字符串比较：目标 00:00 时 "2010" >= "0000" 恒为真，会立刻开跑
    （这个 bug 真的犯过一次）。这里用绝对时间戳算剩余秒数。
    """
    hh, mm = int(hhmm[:2]), int(hhmm[2:])
    now = time.localtime()
    target = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hh, mm, 0, 0, 0, -1))
    if target <= time.time():
        target += 86400                      # 已过 ⇒ 等明天这个点
    remain = target - time.time()
    log(f"等待到 {hhmm}（还需 {remain/3600:.2f} 小时），本地保持空闲")
    last_log = -1
    while remain > 0:
        if int(remain // 600) != last_log:
            last_log = int(remain // 600)
            log(f"  倒计时 {remain/3600:.2f} 小时")
        time.sleep(min(60, max(1, remain)))
        remain = target - time.time()
    log("到达目标时间，开始")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--at", default="0000")
    a = ap.parse_args()

    if not a.now:
        wait_until(a.at)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                         os.path.join(ROOT, "src_guosai")])
    env["CXR_DATA"] = os.path.join(ROOT, "merged")
    env["CXR_EXTRA_ROOTS"] = os.path.join(ROOT, "cxr_first")
    env["CXR_CACHE"] = os.path.join(ROOT, "cache_merged512")
    env["CXR_ROOT_DIR"] = ROOT
    env["PYTHONIOENCODING"] = "utf-8"

    # ---- 前置：评估 3 个已训完但还没判的合并数据候选（每个约 2-3 分钟）----
    prelude = [
        ("clahe_tiny448_s42", os.path.join(RUNS, "clahe_tiny448_s42", "last.pt"), 448,
         "tiny_s42", {"CXR_CLAHE": "1"}),
        ("tiny448_s42_r384", os.path.join(RUNS, "tiny448_s42_r384", "last.pt"), 384,
         "tiny_s42", {}),
        ("tiny448_s42_e20", os.path.join(RUNS, "tiny448_s42_e20", "last.pt"), 448,
         "tiny_s42", {}),
    ]
    log("=== 前置：评估 3 个待判候选（官方 valid 单槽）===")
    for tag, ck, sz, slot, extra_env in prelude:
        if not os.path.exists(ck):
            log(f"  ⏭  {tag} 缺权重，跳过")
            continue
        jf = os.path.join(ROOT, "reports", f"部署候选_{tag}.json")
        if os.path.exists(jf):
            log(f"  ⏭  {tag} 已评估过，跳过")
            continue
        e = dict(env)
        e.update(extra_env)
        log(f"  ▶ 评估 {tag}（slot={slot}, size={sz}, env={extra_env}）")
        r = subprocess.run([PY, "-u", os.path.join(ROOT, "tools", "eval_member_deploy.py"),
                            "--ckpt", ck, "--tag", tag, "--size", str(sz), "--slot", slot],
                           env=e, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        for line in (r.stdout or "").strip().splitlines():
            if "Δ" in line or "复合" in line or "bootstrap" in line or "P(Δ" in line:
                log("      " + line.strip())
    log("=== 前置评估结束，进入筛选臂 ===")

    log(f"=== 本地筛选队列启动，共 {len(JOBS)} 臂 ===")
    results = {}
    t_all = time.time()
    for i, (tag, extra, desc) in enumerate(JOBS, 1):
        out = os.path.join(RUNS, tag)
        if done_epochs(os.path.join(out, "history.json")) >= 12:
            log(f"[{i}/{len(JOBS)}] ⏭  {tag} 已完成，跳过")
            continue
        log(f"[{i}/{len(JOBS)}] ▶ {tag}（{desc}）")
        t0 = time.time()
        cmd = [PY, "-X", "utf8", "-u", "-m", "cxr.train", "--out-dir", out] + BASE + extra
        with open(os.path.join(RUNS, f"{tag}.train.log"), "w", encoding="utf-8") as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        log(f"    {'✅' if p.returncode == 0 else '❌'} rc={p.returncode} {dt:.1f} 分钟")
        h = os.path.join(out, "history.json")
        if os.path.exists(h):
            try:
                a_ = [r.get("val_auc") or 0 for r in json.load(open(h, encoding="utf-8"))["history"]]
                log(f"    {len(a_)} 轮 末轮 {a_[-1]:.4f}（样本内，不作依据）")
            except Exception:
                pass
            # 自动用 fold 5 尺子评估
            log(f"    自动评估 {tag} …")
            r = subprocess.run([PY, "-u", os.path.join(ROOT, "tools", "eval_foldhonest_arm.py"),
                                tag, os.path.join(out, "last.pt"), "448"],
                               env=env, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            for line in (r.stdout or "").strip().splitlines()[-6:]:
                log("      " + line.strip())
            jf = os.path.join(ROOT, "reports", f"折诚实臂_{tag}.json")
            if os.path.exists(jf):
                try:
                    d = json.load(open(jf, encoding="utf-8"))
                    results[tag] = d
                except Exception:
                    pass
        json.dump(results, open(os.path.join(ROOT, "reports", "本地筛选汇总.json"),
                                "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"=== 完成，总耗时 {(time.time()-t_all)/60:.1f} 分钟 ===")
    # 排个序方便早上看
    if results:
        log("按 Δ 排序：")
        for tag, d in sorted(results.items(), key=lambda kv: -(kv[1].get("delta") or -9)):
            log(f"    {tag:<16} Δ {d.get('delta'):+.6f}  P>0 {d.get('p_gt0', 0)*100:.1f}%  "
                f"{d.get('verdict', '')}")
    log("已生成 reports/本地筛选汇总.json")


if __name__ == "__main__":
    main()
