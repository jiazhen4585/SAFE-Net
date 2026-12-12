"""SAFE-Net architecture for pediatric MRI slice classification."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class AmplitudeFDSG(nn.Module):
    """FDSG interface reserved for the full release."""

    def __init__(self, channels, gain=None):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("FDSG will be released after formal acceptance of the paper.")

    def forward(self, x):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("FDSG will be released after formal acceptance of the paper.")


class AnisotropicArtifactPerception(nn.Module):
    """AAP interface reserved for the full release."""

    def __init__(self, channels, kernel_size):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("AAP will be released after formal acceptance of the paper.")

    def forward(self, x):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("AAP will be released after formal acceptance of the paper.")


class CRAF(nn.Module):
    """CRAF interface reserved for the full release."""

    def __init__(self, heads=None, legacy_attention=False):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("CRAF will be released after formal acceptance of the paper.")

    def forward(self, global_feature, local_tokens):
        # The complete implementation will be released after formal acceptance of the paper.
        raise NotImplementedError("CRAF will be released after formal acceptance of the paper.")


class _Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class _PreNorm(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class _SelfAttention(nn.Module):
    def __init__(self, heads, dropout, legacy_attention):
        super().__init__()
        self.heads = heads
        self.head_width = 256 // heads
        self.legacy_attention = legacy_attention
        # Retain the source implementation's embedding-width scaling.
        self.scale = 256 ** -0.5
        self.to_qkv = nn.Linear(256, 3 * 256, bias=False)
        self.to_out = nn.Sequential(nn.Linear(256, 256), nn.Dropout(dropout))

    def forward(self, x):
        batch, tokens, _ = x.shape
        qkv = self.to_qkv(x).reshape(batch, tokens, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.legacy_attention:
            scores = torch.einsum("bhid,bhjd->bhij", query, key) * self.scale
            attended = torch.einsum("bhij,bhjd->bhid", scores.softmax(dim=-1), value)
        else:
            attended = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        return self.to_out(attended.transpose(1, 2).reshape(batch, tokens, 256))


class _TransformerEncoder(nn.Module):
    def __init__(self, depth, heads, dropout, legacy_attention):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            attention = _SelfAttention(heads, dropout, legacy_attention)
            feed_forward = nn.Sequential(
                nn.Linear(256, 512), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(512, 256), nn.Dropout(dropout),
            )
            self.layers.append(nn.ModuleList((
                _Residual(_PreNorm(attention)), _Residual(_PreNorm(feed_forward)),
            )))

    def forward(self, x):
        for attention, feed_forward in self.layers:
            x = feed_forward(attention(x))
        return x


class _BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        shortcut = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + shortcut)


def _generated_patch_positions(height, width, device):
    half_dim = 128
    frequencies = torch.exp(torch.arange(half_dim, device=device) * -(math.log(10000) / (half_dim - 1)))

    def encode(length):
        phases = torch.arange(length, device=device).float()[:, None] * frequencies[None, :]
        return torch.cat((phases.sin(), phases.cos()), dim=-1)

    positions = encode(height)[:, None, :] + encode(width)[None, :, :]
    return positions.reshape(1, height * width, 256)


class SafeNet2D(nn.Module):
    """Map grayscale slices to two logits, with artifact presence at index 1.

    ``image_size`` defines the reference learned grid. In the manuscript setting
    it is 512, which gives a 32 by 32 grid. Smaller grids can be explicitly
    configured for development and must match on checkpoint reload. Images are
    reflect-padded at the right and bottom to a multiple of the patch width.
    """

    def __init__(
        self, *, architecture="manuscript", image_size=512, transformer_depth=2,
        transformer_heads=8, craf_heads=None, aap_kernels=(None, None), fdsg_gain=None,
        classifier_dropout=0.3,
    ):
        super().__init__()
        if architecture not in ("manuscript", "legacy_craf_amp"):
            raise ValueError("Unknown SAFE-Net 2D architecture.")
        if transformer_depth < 1 or transformer_heads < 1 or 256 % transformer_heads:
            raise ValueError("Transformer depth must be positive and heads must divide 256.")
        height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
        if min(height, width) < 16:
            raise ValueError("Configured image dimensions must be at least 16 pixels.")
        self.architecture = architecture
        self.patch_size = 16
        self.reference_grid = tuple(math.ceil(size / 16) for size in (height, width))
        self.to_patch_embedding = nn.Sequential(nn.Linear(16 * 16, 256), nn.LayerNorm(256))
        self.cls_token = nn.Parameter(torch.randn(1, 1, 256))
        self.cls_pos_embed = nn.Parameter(torch.randn(1, 1, 256))
        legacy = architecture == "legacy_craf_amp"
        if not legacy:
            rows, columns = self.reference_grid
            self.patch_pos_embed = nn.Parameter(torch.empty(1, rows * columns, 256))
            nn.init.trunc_normal_(self.patch_pos_embed, std=0.02)
        self.transformer = _TransformerEncoder(
            transformer_depth, transformer_heads, 0.2 if legacy else 0.1, legacy,
        )
        self.fdsg_t = AmplitudeFDSG(256, gain=fdsg_gain)

        self.conv1 = nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = nn.Sequential(_BasicBlock(32, 32, 1))
        self.layer2 = nn.Sequential(_BasicBlock(32, 64, 2))
        self.aap2 = AnisotropicArtifactPerception(64, aap_kernels[0])
        self.layer3 = nn.Sequential(_BasicBlock(64, 128, 2))
        self.aap3 = AnisotropicArtifactPerception(128, aap_kernels[1])
        self.layer4 = nn.Sequential(_BasicBlock(128, 256, 2))
        self.fdsg_c = AmplitudeFDSG(256, gain=fdsg_gain)

        # The historical CRAF model stored this module under the ``atff`` key.
        self.atff = CRAF(craf_heads, legacy_attention=legacy)
        self.classifier = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(classifier_dropout), nn.Linear(128, 2),
        )

    def _global_feature(self, image, grid):
        batch = image.shape[0]
        rows, columns = grid
        patch = self.patch_size
        tokens = image.reshape(batch, 1, rows, patch, columns, patch)
        tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(batch, rows * columns, patch * patch)
        tokens = self.to_patch_embedding(tokens)
        if self.architecture == "legacy_craf_amp":
            positions = _generated_patch_positions(rows, columns, image.device)
        else:
            positions = self.patch_pos_embed
        cls = self.cls_token.expand(batch, -1, -1)
        encoded = self.transformer(
            torch.cat((cls, tokens), dim=1) + torch.cat((self.cls_pos_embed, positions), dim=1),
        )
        spatial = encoded[:, 1:].transpose(1, 2).reshape(batch, 256, rows, columns)
        pooled = self.fdsg_t(spatial).mean(dim=(-2, -1))
        return encoded[:, 0] + pooled

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("SAFE-Net 2D expects a [batch, 1, height, width] tensor.")
        height, width = image.shape[-2:]
        patch = self.patch_size
        pad_h, pad_w = (-height) % patch, (-width) % patch
        if min(height, width) < patch:
            raise ValueError("Slice dimensions must be at least one patch wide.")
        grid = ((height + pad_h) // patch, (width + pad_w) // patch)
        if self.architecture == "manuscript" and grid != self.reference_grid:
            raise ValueError(f"Padded slice grid {grid} does not match learned grid {self.reference_grid}.")
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")

        global_feature = self._global_feature(image, grid)
        local = self.layer1(self.relu(self.bn1(self.conv1(image))))
        local = self.aap2(self.layer2(local))
        local = self.aap3(self.layer3(local))
        local = self.fdsg_c(self.layer4(local)).flatten(2).transpose(1, 2)
        return self.classifier(self.atff(global_feature, local))
