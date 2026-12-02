# ab_B · 队友 B 异构线训练代码快照（2026-12-03）

本目录是 **2026-12-03 三臂训练实际使用的代码**，从 `国赛方案-队友` 分支（`249f81d`）拷出并附带两处最小补丁。
放在这里是为了让"当时到底跑了什么"可复现，不依赖任何未提交的本地改动。

## 一、来源与差异

| 文件 | 来源 | 是否改动 |
|---|---|---|
| `src/cxr/models.py` | `249f81d:src/cxr/models.py` | **改**：`timm:` 前缀剥离 + 家族加 `repvit`/`mobilevitv2` + 这两族不传 `drop_path_rate` |
| `src/cxr/cache.py` | `249f81d:src/cxr/cache.py` | **改**：`build_cache` 支持 `CXR_EXTRA_ROOTS` 多根回退 |
| `tools/ab/oneclick.py` | `249f81d:tools/ab/oneclick.py` | 未改 |
| `tools/ab/run_B.ps1` | `249f81d:tools/ab/run_B.ps1` | 未改 |
| `requirements-ab.txt` | `249f81d:requirements-ab.txt` | 未改 |
| `data/folds_merged.csv` | `249f81d:data/folds_merged.csv` | 未改（26,513 study，fold5=8,000） |

两处改动只涉及**路由与路径解析**，不动学习率、轮数、增强、损失。完整 diff 见 `docs/61_ab_patch_249f81d.diff`。

### 为什么必须改

1. **`models.py`**：任务单传 `timm:repvit_m0_9.dist_300e_in1k`，但 `_build_backbone` 没有前缀解析、家族白名单也没有这两个骨干，原样运行会 `ValueError: unknown arch`。另外 RepViT 的构造器**拒绝** `drop_path_rate`（TypeError），只能不传。
2. **`cache.py`**：`oneclick.py` 设了 `CXR_EXTRA_ROOTS` 期望图片分散在两个数据根下，但 `src` 里没有任何代码读它；不改就会去 `<work>/merged/train/...` 找图，直接 `FileNotFoundError`。

## 二、怎么复现

```bash
git clone https://github.com/NaGiSa112/ncc-ai-2026.git
cd ncc-ai-2026
git checkout 国赛方案-队友        # 249f81d

# 用本目录覆盖对应文件（也可直接 git apply docs/61_ab_patch_249f81d.diff）
cp -r ab_B/src/cxr/models.py src/cxr/models.py
cp -r ab_B/src/cxr/cache.py  src/cxr/cache.py
```

然后按任务单跑（两个数据根：旧 `cxr_first`、新 `国赛新增数据`）：

```powershell
python tools/ab/oneclick.py B `
  --old-root <旧数据根> `
  --new-root <新数据根>
```

环境按 `ab_B/requirements-ab.txt` 安装（torch 2.9.1+cu128 / timm 1.0.30 / numpy 2.5.4 / pandas 3.0.1 / Pillow 13.0.0）。

> `folds_merged.csv` 放在这里只是副本，训练时用的仍是仓库 `data/` 下那份（`oneclick.py` 硬编码 `data/folds_merged.csv`）。

## 三、这次跑出来的结果

| tag | 骨干 | batch | 用时 | 末轮 val_auc* | 体积 |
|---|---|---:|---:|---:|---:|
| `repvit_s43` | `timm:repvit_m0_9.dist_300e_in1k` | 16 | 77.0 min | 0.8688 | 18.42 MB |
| `mvitv2_s43` | `timm:mobilevitv2_100.cvnets_in1k` | 16 | 128.6 min | 0.8610 | 16.91 MB |
| `tiny448_s45` | `convnext_tiny` | 8 | 150.5 min | 0.8806 | 106.19 MB |

\* fold5 参与训练，是样本内指标，**不能用于选模或对外报数**。

详见 `docs/61_队友B异构线_训练交付_2026-12-03.md` 与 `docs/61_manifest_B.json`。

## 四、必须知道的偏差

- **`drop_path` 实际为 0**：RepViT 构造器拒收该参数；MobileViTv2 接受但模型内 `StochasticDepth` 数量为 0。任务单要求的 0.10 在这两个骨干上无法生效（Tiny 的 0.15 正常）。
- 没有做任何评估；valid 未参与训练与调参；未使用 DINOv3 或任何医学预训练权重。
