# -*- coding: utf-8 -*-
"""
v21 (EffB3) 预处理与推理参考实现 —— 独立单文件，零项目依赖
============================================================
用途：任何一方要自行加载 v21 权重（best.pt）出逐图预测时，必须逐位照此实现，
      否则概率对不齐。与 10_混权调优交付/ 下已交付的 CSV 可互相验证。

依赖: torch, timm==1.0.30, pillow, numpy
"""
import math
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

MEAN = [0.485, 0.456, 0.406]      # ImageNet 常数（EffB3 预训练用的归一化）
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 384


# ---------------- 预处理（精确约定） ----------------
def preprocess(img_path):
    """单图 -> (1,3,384,384) float32 张量（未上 GPU）

    步骤（顺序不可变）：
      1. PIL 打开（灰度 JPG -> 'L' 模式）
      2. 直接 resize 到 (384,384)，BILINEAR（不保持长边、不裁剪）
      3. 不做 CLAHE / 任何增强
      4. /255 -> float
      5. 单通道复制成 3 通道
      6. (x - mean) / std
    """
    img = Image.open(img_path).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    a = np.asarray(img, np.uint8)                 # (H,W) 单通道
    x = torch.from_numpy(a.copy()).float().div_(255.0)
    x = x.unsqueeze(0).unsqueeze(0)               # (1,1,H,W)
    x = x.repeat(1, 3, 1, 1)                      # (1,3,H,W)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------- 模型结构（与训练一致） ----------------
class LSEPool(nn.Module):
    def __init__(self, r=4.0):
        super().__init__()
        self.r = nn.Parameter(torch.tensor(float(r)))

    def forward(self, x):                          # (B,N,C)
        dt = x.dtype
        r = self.r.clamp(0.5, 30.0).float()
        x = x.float()                              # fp32 防 exp 溢出
        o = (torch.logsumexp(r * x, dim=1) - math.log(x.shape[1])) / r
        return o.to(dt)


class Model(nn.Module):
    def __init__(self, backbone, dim, lse_r=4.0):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.pool = LSEPool(lse_r)
        self.drop = nn.Dropout(0.2)
        self.h10 = nn.Linear(dim, 1)               # 类 10（无异常）单维头
        self.h9 = nn.Linear(dim, 9)                # 类 1~9 头

    def forward(self, x):
        tok = self.backbone(x)                     # timm -> (B,C,H,W)
        if tok.dim() == 4 and tok.shape[1] == self.dim:
            tok = tok.flatten(2).transpose(1, 2)   # -> (B,N,C)
        f = self.drop(self.pool(tok))
        return self.h10(f).squeeze(-1), self.h9(f)


def load_v21(ckpt_path, device='cuda'):
    """加载 best.pt（slim 字典，含 BN running stats）"""
    import timm
    bb = timm.create_model('efficientnet_b3.ra2_in1k',
                           pretrained=False, num_classes=0, global_pool='')
    m = Model(bb, bb.num_features, lse_r=4.0)
    d = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    m.load_state_dict(d['slim'], strict=False)
    return m.to(device).eval()


# ---------------- 推理 ----------------
@torch.no_grad()
def predict_one(model, img_path, device='cuda', half=False):
    """返回 (10,) 概率向量：[p1, p2, ..., p9, p10] —— 类 10 在最后一维！"""
    x = preprocess(img_path).to(device)
    if device == 'cuda':
        x = x.to(memory_format=torch.channels_last)
    with torch.amp.autocast('cuda', dtype=torch.float16, enabled=half and device == 'cuda'):
        l10, l9 = model(x)
    p10 = torch.sigmoid(l10.float()).item()
    p9 = torch.sigmoid(l9.float()).cpu().numpy().ravel()
    return np.concatenate([p9, [p10]]).astype(np.float32)


if __name__ == '__main__':
    import sys
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'best.pt'
    img = sys.argv[2]
    model = load_v21(ckpt)
    p = predict_one(model, img)
    print('p1..p10 =', np.round(p, 8))
