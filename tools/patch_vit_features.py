"""让 timm 适配器支持 ViT 类（token 序列输出）。

问题
----
`_spatial_features` 需要 B×C×H×W。ConvNeXt / RepViT / MobileViT 的
`forward_features` 直接给 BCHW；Swin / CAFormer 给 NHWC（已有 permute 处理）；
但 **ViT（DINOv2、CLIP 等）给的是 (B, N, C) 的 token 序列**，两者都不是。

修法
----
在 features() 里增加一条分支：检测到 3 维输出时，
剥掉前缀 token（CLS/寄存器）→ 按 sqrt(N) 还原成 h×w → reshape 成 BHWC → permute 成 BCHW。

    python tools/patch_vit_features.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OLD = '''        def features(self, x):
            f = self.net.forward_features(x)
            if f.dim() == 4 and f.shape[-1] > f.shape[1]:
                f = f.permute(0, 3, 1, 2)          # B,H,W,C -> B,C,H,W
            return f'''

NEW = '''        def features(self, x):
            f = self.net.forward_features(x)
            if f.dim() == 3:
                # ViT 类：forward_features 返回 (B, N, C) 的 token 序列。
                # 剥掉前缀 token（CLS / 寄存器）后按 sqrt(N) 还原成空间图。
                n_pre = int(getattr(self.net, "num_prefix_tokens", 0) or 0)
                if n_pre:
                    f = f[:, n_pre:, :]
                B, N, C = f.shape
                h = int(round(N ** 0.5))
                if h * h != N:
                    raise ValueError(
                        f"token 数 {N} 不是完全平方，无法还原成方形空间图（ViT 输入需为方形）")
                f = f.reshape(B, h, h, C).permute(0, 3, 1, 2).contiguous()
                return f
            if f.dim() == 4 and f.shape[-1] > f.shape[1]:
                f = f.permute(0, 3, 1, 2)          # B,H,W,C -> B,C,H,W
            return f'''

# 同时处理训练副本（_TimmBody）与评估副本（_TimmSpatial）
TARGETS = [
    # 训练副本：_TimmBody.features 是两行
    (r"E:\挑战赛\src_guosai\cxr\models.py",
     '''    def features(self, x):
        return self.net.forward_features(x)''',
     '''    def features(self, x):
        f = self.net.forward_features(x)
        if f.dim() == 3:
            # ViT 类：(B, N, C) token 序列 → BCHW 空间图
            n_pre = int(getattr(self.net, "num_prefix_tokens", 0) or 0)
            if n_pre:
                f = f[:, n_pre:, :]
            B, N, C = f.shape
            h = int(round(N ** 0.5))
            if h * h != N:
                raise ValueError(f"token 数 {N} 不是完全平方，无法还原成方形空间图")
            return f.reshape(B, h, h, C).permute(0, 3, 1, 2).contiguous()
        if f.dim() == 4 and f.shape[-1] > f.shape[1]:
            f = f.permute(0, 3, 1, 2)
        return f'''),
    # 评估副本：_TimmSpatial / _TimmSpatialBackbone 的 features（缩进 8 空格）
    (r"E:\挑战赛\src\cxr\models.py", OLD, NEW),
]

for path, old, new in TARGETS:
    t = open(path, encoding="utf-8").read()
    n = t.count(old)
    if n == 0:
        print(f"  ⚠️ {path}: 未匹配（可能已打过补丁）")
        continue
    t = t.replace(old, new)
    open(path, "w", encoding="utf-8").write(t)
    import py_compile
    py_compile.compile(path, doraise=True)
    print(f"  ✅ {path}: 替换 {n} 处，编译通过")
