"""生成 Q2 配置的《模型核验材料与数据申明清单》xlsx。

    python tools/make_declaration_q2.py
"""
from __future__ import annotations

import hashlib
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = r"E:\挑战赛"
PKG = os.path.join(ROOT, "国赛", "提交材料_q2", "队长名_提交材料")
OUT = os.path.join(PKG, "模型核验材料与数据申明清单.xlsx")

HEAD_FONT = Font(bold=True, size=11, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="4472C4")
TITLE_FONT = Font(bold=True, size=14)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sheet(wb, name, title, headers, rows, widths):
    ws = wb.create_sheet(name)
    ws["A1"] = title
    ws["A1"].font = TITLE_FONT
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    ws.append([])
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=3, column=c)
        cell.font = HEAD_FONT
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    for r in rows:
        ws.append(list(r))
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=4, max_row=3 + len(rows), max_col=len(headers)):
        for cell in row:
            cell.border = BORDER
            cell.alignment = WRAP
    return ws


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16].upper()


def main() -> None:
    wb = Workbook()
    wb.remove(wb.active)

    sheet(wb, "1-提交物清单", "一、提交物清单", ["序号", "项目", "内容", "说明"], [
        (1, "推理入口", "code/predict_and_cost.py", "严格复用官方模板，仅实现 load_model / preprocess / predict_batch"),
        (2, "成员 1", "model/tiny448_s42_merged.pt", "ConvNeXt-Tiny，448 训练、合并数据、seed42"),
        (3, "成员 2", "model/tiny448_s43.pt", "ConvNeXt-Tiny，448 训练、合并数据、seed43"),
        (4, "成员 3", "model/tiny512_s42_merged.pt", "ConvNeXt-Tiny，512 训练、合并数据、推理按 448"),
        (5, "成员 4", "model/donor_v21.pt", "EfficientNet-B3，384"),
        (6, "模型配置", "model/deploy.json", "成员、分辨率、归一化、融合权重、TTA 开关"),
        (7, "训练脚本", "code/train/README.md", "复现 3 个 Tiny 权重所需的命令与数据划分"),
        (8, "依赖清单", "code/requirements.txt", "推理依赖版本"),
        (9, "复现证据", "evidence/README.md", "配置、耗时、体积、精度与复现步骤"),
        (10, "许可证", "licenses/LICENSES.md", "预训练来源与开源许可证"),
        (11, "总计体积", "377.5 MB", "仅统计推理实际加载的权重（限 500 MB）"),
        (12, "实测耗时", "74.58 ms/study（三次 73.41–74.61）", "T4 16GB/8核，官方口径：105 study、5 预热、单轮、batch=1 串行"),
    ], [6, 16, 38, 62])

    sheet(wb, "2-推理精度与合规", "二、推理精度声明与推理阶段合规", ["项目", "声明内容"], [
        ("推理精度", "FP16（torch.autocast，device_type='cuda'，dtype=torch.float16）"),
        ("是否量化", "否（未使用 INT8 / INT4）"),
        ("是否使用 TTA", "否（deploy.json 中所有成员 tta=false）"),
        ("随机性", "推理全程确定性；模型 eval 模式，无 dropout / 随机增广"),
        ("cuDNN autotune", "关闭（cudnn.benchmark=False），保证计时确定性；属推理实现优化，已在申报中说明"),
        ("跨样本聚合", "无。禁止跨 study / 跨患者聚合；本方案仅在同一 study 内做多图等权平均"),
        ("测试时训练", "无"),
        ("测试集统计量拟合", "无。BN / LayerNorm 统计量来自训练阶段并在推理时冻结"),
        ("后处理范围", "仅两类：① 成员间 half_power 融合（逐图独立）；② study 内多图等权平均（规则允许）"),
        ("融合配比", "4 成员按权重归一：3 个 Tiny 各 28.3%，B3 15%（与原四成员配方同配比）"),
        ("阈值 Gate", "全局单阈值 0.32，在官方 valid（未参与训练）上按 support-weighted F1 选定后冻结"),
        ("多图处理", "同一 study 的多张图分别前向，再在 study 内等权平均（规则第六条第 1 款允许）"),
    ], [20, 100])

    sheet(wb, "3-验证集使用声明", "三、验证集使用声明", ["项目", "声明内容"], [
        ("验证集是否并入训练", "否"),
        ("训练使用的数据划分", "3 个 Tiny 均用 folds 0,1,2,3,4 训练；fold 5（对应官方 valid）仅用于训练过程监控，不参与参数更新、早停或超参选择"),
        ("固定训练轮数", "是，固定 12 轮，未依据 valid 结果提前停止"),
        ("超参数来源", "沿用既有配方（见 code/train/README.md），未在官方 valid 上做网格搜索"),
        ("valid 的用途", "仅用于离线评估、Gate 阈值选择与后处理方案对比"),
        ("提交包是否含验证集数据", "否"),
    ], [22, 100])

    sheet(wb, "4-预训练权重来源", "四、预训练权重来源（规则第四条：须为非医学领域通用预训练）",
          ["成员", "文件名", "架构", "上游实现", "预训练主数据集", "许可证"], [
        ("成员 1–3", "tiny448_s42_merged.pt / tiny448_s43.pt / tiny512_s42_merged.pt",
         "ConvNeXt-Tiny", "torchvision.models.convnext_tiny", "ImageNet-1K（通用自然图像）", "BSD-3-Clause"),
        ("成员 4", "donor_v21.pt", "EfficientNet-B3", "EfficientNet 官方实现",
         "ImageNet（通用自然图像）", "Apache-2.0"),
    ], [10, 46, 18, 34, 30, 16])

    sheet(wb, "5-数据使用声明", "五、数据使用声明", ["项目", "声明内容"], [
        ("训练数据来源", "仅全国高校计算机能力挑战赛赛方提供的训练集"),
        ("数据规模", "旧训练集 30,344 张 + 决赛新增 13,101 张 = 43,445 张（26,513 个 study）"),
        ("是否使用外部数据集", "否"),
        ("是否使用伪标签", "否"),
        ("是否使用知识蒸馏", "否"),
        ("是否使用测试集信息", "否"),
        ("预训练权重主数据集是否含医学影像", "否"),
    ], [30, 92])

    ws = sheet(wb, "6-模型文件核验", "六、模型文件核验",
               ["文件名", "大小(MB)", "SHA256 前 16 位", "用途"], [], [30, 12, 20, 26])
    for name, use in (("tiny448_s42_merged.pt", "成员 1"), ("tiny448_s43.pt", "成员 2"),
                      ("tiny512_s42_merged.pt", "成员 3"), ("donor_v21.pt", "成员 4")):
        p = os.path.join(PKG, "model", name)
        ws.append([name, round(os.path.getsize(p) / 1e6, 1), sha16(p), use])
    for row in ws.iter_rows(min_row=4, max_row=7, max_col=4):
        for cell in row:
            cell.border = BORDER
            cell.alignment = WRAP

    ws0 = wb.create_sheet("0-封面", 0)
    ws0["A1"] = "模型核验材料与数据申明清单"
    ws0["A1"].font = Font(bold=True, size=18)
    ws0.merge_cells("A1:D1")
    ws0["A2"] = "全国高校计算机能力挑战赛 · 人工智能赛道 · 国赛/决赛"
    ws0["A2"].font = Font(size=11, italic=True)
    ws0.merge_cells("A2:D2")
    ws0.append([])
    for label, value in [
        ("队伍名称", "＿＿＿＿＿＿＿＿＿＿（请填写）"),
        ("队长姓名", "＿＿＿＿＿＿＿＿＿＿（请填写）"),
        ("联系方式", "＿＿＿＿＿＿＿＿＿＿（请填写）"),
        ("提交作品", "队长名_提交材料.zip"),
        ("平台提交 ID", "＿＿＿＿＿＿＿＿＿＿（提交后填写）"),
        ("填写日期", "2026 年 12 月 02 日"),
        ("部署配置", "3×ConvNeXt-Tiny@448（合并数据训练） + EfficientNet-B3@384，无 TTA，FP16"),
        ("实测耗时", "74.58 ms/study（三次 73.41 / 74.58 / 74.61），余量 25.4 ms"),
        ("权重体积", "377.5 MB（限额 500 MB）"),
        ("主指标（开发集）", "官方 valid 0.607845 / 决赛新增 valid 0.612350 / 合并 0.605228"),
        ("副指标 F1（开发集）", "Gate=0.32 时合并 valid 0.589409"),
    ]:
        ws0.append([label, value])
    for r in range(4, ws0.max_row + 1):
        ws0.cell(row=r, column=1).font = Font(bold=True)
        ws0.cell(row=r, column=1).alignment = WRAP
        ws0.cell(row=r, column=2).alignment = WRAP
    ws0.column_dimensions["A"].width = 22
    ws0.column_dimensions["B"].width = 92

    wb.save(OUT)
    print(f"  已生成 {OUT}")
    print(f"  工作表 {wb.sheetnames}")


if __name__ == "__main__":
    main()
