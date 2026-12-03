"""本地网格重启 + 内存趋势记录（回答 R1/R2 对内存根因的质疑）。

为什么单独写一个监控
--------------------
R1/R2/R3 都指出：mmap 页面计入 WorkingSet 只是"一种能解释现象的机制"，
**单点快照不能判定泄漏**。他们要求的是**趋势**：
  - R1：`--workers 1` 跑 300 步，看 WorkingSet 是否稳定在 ~11 GB
  - R2：记录 Private Bytes、系统 Committed Bytes、可用内存及其趋势

本脚本在训练过程中按固定间隔采样这些量，落盘成 CSV，
以便事后判断"稳定"还是"持续上涨"。

    python tools/grid_watch.py --minutes 25
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
OUT = os.path.join(ROOT, "reports", "本地内存趋势_2026-12-03.csv")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def sys_mem():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    gb = 1024 ** 3
    return (m.ullAvailPhys / gb,
            (m.ullTotalPageFile - m.ullAvailPageFile) / gb,   # 已提交量
            m.ullTotalPageFile / gb)


def procs():
    """返回 [(pid, private_mb, workingset_mb)]，只含 cxr.train 相关进程。"""
    rows = []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "ForEach-Object { $p=Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue; "
             "if($p){ \"$($_.ProcessId),$([math]::Round($p.PrivateMemorySize64/1MB,1)),$([math]::Round($p.WorkingSet64/1MB,1))\" } }"],
            capture_output=True, text=True, timeout=60)
        for line in out.stdout.strip().splitlines():
            parts = line.strip().split(",")
            if len(parts) == 3:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2])))
    except Exception as e:
        print(f"  取进程失败: {e}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--interval", type=float, default=60)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["t_sec", "n_proc", "sum_private_mb", "sum_ws_mb",
                    "max_ws_mb", "avail_gb", "committed_gb", "commit_limit_gb"])

    print(f"  采样 {args.minutes:.0f} 分钟，每 {args.interval:.0f} 秒一次 → {OUT}")
    print("  %-7s %-6s %-12s %-12s %-10s %-9s" %
          ("t(s)", "进程数", "私有合计MB", "WS合计MB", "可用GB", "已提交GB"))
    t0 = time.time()
    while time.time() - t0 < args.minutes * 60:
        ps = procs()
        avail, committed, limit = sys_mem()
        sp = sum(p[1] for p in ps)
        sw = sum(p[2] for p in ps)
        mw = max((p[2] for p in ps), default=0.0)
        w.writerow([round(time.time() - t0, 1), len(ps), round(sp, 1),
                    round(sw, 1), round(mw, 1), round(avail, 2),
                    round(committed, 2), round(limit, 2)])
        f.flush()
        print("  %-7.0f %-6d %-12.0f %-12.0f %-9.1f %-9.1f"
              % (time.time() - t0, len(ps), sp, sw, avail, committed))
        time.sleep(args.interval)
    f.close()
    print(f"  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
