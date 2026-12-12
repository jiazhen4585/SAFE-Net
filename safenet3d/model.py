"""Recorded adult MR-ART volumetric architecture with historical state-dict names."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

class FDSG3D(nn.Module):
    """FDSG3D interface reserved for the full release."""

    def __init__(self, channels, alpha=None, eps=None, phase=True):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("FDSG3D will be released after formal acceptance of the paper.")

    def _circular_mean_gate(self, phase, mag, dim):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("FDSG3D will be released after formal acceptance of the paper.")

    def forward(self, x):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("FDSG3D will be released after formal acceptance of the paper.")


class AAP3D(nn.Module):
    """AAP3D interface reserved for the full release."""

    def __init__(self, channels, kernel_size=None):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("AAP3D will be released after formal acceptance of the paper.")

    def forward(self, x):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("AAP3D will be released after formal acceptance of the paper.")


class ATFFModule(nn.Module):
    """ATFF interface reserved for the full release."""

    def __init__(self, dim_t, dim_c, out_dim=512):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("ATFF will be released after formal acceptance of the paper.")

    def forward(self, x_t, x_c_seq):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("ATFF will be released after formal acceptance of the paper.")


# 基础组件 (Transformer & 3D ResNet)
class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)
        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        attn = dots.softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)

class TransformerEncoder(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout))),
                Residual(PreNorm(dim, nn.Sequential(
                    nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(mlp_dim, dim), nn.Dropout(dropout)
                )))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x)
            x = ff(x)
        return x

class BasicBlock3D(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


# 主网络：NyquistNet3D_Pro
class NyquistNet3D_Pro(nn.Module):
    def __init__(self, patch_size=(4, 16, 16), num_classes=2, dim=256, depth=2, heads=8,
                 mlp_dim=512, channels=1, fusion_out_dim=512, phase=True):
        super().__init__()
        # 使用 Tuple(Z, Y, X) 处理各向异性的医学图像
        self.patch_size = patch_size
        p_d, p_h, p_w = patch_size
        self.dim = dim

        # --- 分支一：Transformer 3D ---
        self.to_patch_embedding = nn.Sequential(
            nn.Linear(channels * (p_d * p_h * p_w), dim),
            nn.LayerNorm(dim),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.cls_pos_embed = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer = TransformerEncoder(dim, depth, heads, dim//heads, mlp_dim, 0.2)

        self.fdsg_t = FDSG3D(dim, phase=phase)

        # --- 分支二：CNN 3D ---
        self.in_planes = 32
        self.conv1 = nn.Conv3d(channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(32)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(BasicBlock3D, 32, 1)

        self.layer2 = self._make_layer(BasicBlock3D, 64, 1, stride=2)
        # 创新适配：由于此时 D 维较小(8)，H/W 较大(56)，采用 (3, 7, 7) 的核避免过度 padding
        self.aap2 = AAP3D(channels=64)

        self.layer3 = self._make_layer(BasicBlock3D, 128, 1, stride=2)
        # 创新适配：此时 D 维仅剩(4)，采用 (3, 5, 5) 捕捉深层结构
        self.aap3 = AAP3D(channels=128)

        self.layer4 = self._make_layer(BasicBlock3D, 256, 1, stride=2)

        self.fdsg_c = FDSG3D(256, phase=phase)

        # --- 分支三：融合 ---
        self.atff = ATFFModule(dim_t=dim, dim_c=256, out_dim=fusion_out_dim)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes)
            )
        layers = [block(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)

    def _generate_patch_pos_embed_3d(self, grid_size, dim):
        D, H, W = grid_size
        device = self.cls_token.device

        pos_d = torch.arange(D, device=device).float()
        pos_h = torch.arange(H, device=device).float()
        pos_w = torch.arange(W, device=device).float()

        def get_1d_pos_embed(pos, dim):
            half_dim = dim // 2
            emb = math.log(10000) / (half_dim - 1)
            emb = torch.exp(torch.arange(half_dim, device=pos.device) * -emb)
            emb = pos[:, None] * emb[None, :]
            emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
            return emb

        emb_d = get_1d_pos_embed(pos_d, dim)
        emb_h = get_1d_pos_embed(pos_h, dim)
        emb_w = get_1d_pos_embed(pos_w, dim)

        pos_embed = emb_d[:, None, None, :] + emb_h[None, :, None, :] + emb_w[None, None, :, :]
        return pos_embed.flatten(0, 2)[None, :, :]

    def forward(self, img):
        B, C, D, H, W = img.shape
        p_d, p_h, p_w = self.patch_size

        # 智能 Padding 处理不可整除的边缘
        pad_d = (p_d - D % p_d) % p_d
        pad_h = (p_h - H % p_h) % p_h
        pad_w = (p_w - W % p_w) % p_w
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = F.pad(img, (0, pad_w, 0, pad_h, 0, pad_d), mode='reflect')
            _, _, D, H, W = img.shape

        grid_d, grid_h, grid_w = D // p_d, H // p_h, W // p_w

        # --- 1. Transformer 分支 ---
        # 核心：根据不同轴的 patch_size 进行精确的 3D block 划分
        x_t = rearrange(img, 'b c (d pd) (h ph) (w pw) -> b (d h w) (pd ph pw c)',
                        pd=p_d, ph=p_h, pw=p_w)
        x_t = self.to_patch_embedding(x_t)

        patch_pos_embed = self._generate_patch_pos_embed_3d((grid_d, grid_h, grid_w), self.dim)
        cls_tokens = repeat(self.cls_token, '() n c -> b n c', b=B)
        x_t = torch.cat([cls_tokens, x_t], dim=1)
        x_t = x_t + torch.cat([self.cls_pos_embed, patch_pos_embed], dim=1)

        x_t = self.transformer(x_t)

        cls_f = x_t[:, 0]
        tokens_f = x_t[:, 1:]

        tokens_3d = tokens_f.transpose(1, 2).reshape(B, -1, grid_d, grid_h, grid_w)
        tokens_3d = self.fdsg_t(tokens_3d)
        cleaned_patch_avg = tokens_3d.flatten(2).mean(dim=-1)
        x_t_final = cls_f + cleaned_patch_avg

        # --- 2. CNN 分支 ---
        x_c = self.relu(self.bn1(self.conv1(img)))
        x_c = self.layer1(x_c)

        x_c = self.layer2(x_c)
        x_c = self.aap2(x_c)

        x_c = self.layer3(x_c)
        x_c = self.aap3(x_c)

        x_c = self.layer4(x_c)
        x_c = self.fdsg_c(x_c)

        x_c_seq = x_c.flatten(2).transpose(1, 2)

        # --- 3. 融合与分类 ---
        fused = self.atff(x_t_final, x_c_seq)
        return self.classifier(fused)
