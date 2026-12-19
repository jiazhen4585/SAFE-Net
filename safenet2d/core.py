"""SAFE-Net core modules for 2D MRI slices."""

import torch
from torch import nn
from torch.nn import functional as F


class AmplitudeFDSG(nn.Module):
    """Residual channel modulation using the maximum full-spectrum magnitude."""

    def __init__(self, channels, gain=0.1):
        super().__init__()
        self.gate_gain = nn.Parameter(torch.full((1, channels, 1, 1), float(gain)))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.gate_gain.shape[1]:
            raise ValueError("FDSG requires [B, C, H, W] with the configured channel count.")
        # The full FFT is evaluated in FP32 for reduced-precision training.
        fft_input = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        spectrum = torch.fft.fft2(fft_input, dim=(-2, -1), norm="ortho")
        peak = spectrum.abs().amax(dim=(-2, -1), keepdim=True)
        risk = F.relu(1 - (peak + 1e-6).reciprocal())
        return x - (risk * self.gate_gain).to(x.dtype) * x.tanh()


class AnisotropicArtifactPerception(nn.Module):
    """Directional depthwise convolution and sigmoid residual reweighting."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError("AAP kernel sizes must be positive odd integers.")
        padding = kernel_size // 2
        self.conv_h = nn.Conv2d(
            channels, channels, (1, kernel_size), padding=(0, padding),
            groups=channels, bias=False,
        )
        self.conv_v = nn.Conv2d(
            channels, channels, (kernel_size, 1), padding=(padding, 0),
            groups=channels, bias=False,
        )
        self.conv_fuse = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.conv_h.in_channels:
            raise ValueError("AAP requires [B, C, H, W] with the configured channel count.")
        directional = self.conv_h(x) + self.conv_v(x)
        gate = self.bn(self.conv_fuse(directional)).sigmoid()
        return x + x * gate


class CRAF(nn.Module):
    """Cross-Representation Attention Fusion from the global and local branches."""

    def __init__(self, heads=8):
        super().__init__()
        if not isinstance(heads, int) or heads <= 0 or 512 % heads:
            raise ValueError("CRAF head count must be a positive divisor of 512.")
        self.proj_t = nn.Linear(256, 512)
        self.proj_c = nn.Linear(256, 512)
        self.cross_attn = nn.MultiheadAttention(512, heads, batch_first=True)
        self.fusion_gate = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Linear(2048, 512),
            nn.GELU(),
            nn.Linear(512, 512),
        )
        self.reconstruct = nn.Sequential(
            nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 512), nn.Dropout(0.3),
        )

    def forward(self, global_feature, local_tokens):
        if global_feature.ndim != 2 or global_feature.shape[1] != 256:
            raise ValueError("CRAF requires a global vector of shape [B, 256].")
        if (local_tokens.ndim != 3 or local_tokens.shape[0] != global_feature.shape[0]
                or local_tokens.shape[1] < 1 or local_tokens.shape[2] != 256):
            raise ValueError("CRAF requires matching local tokens of shape [B, L, 256] with L > 0.")
        query = self.proj_t(global_feature).unsqueeze(1)
        local = self.proj_c(local_tokens)
        retrieved, _ = self.cross_attn(query, local, local, need_weights=False)
        query = query.squeeze(1)
        retrieved = retrieved.squeeze(1)
        comparison = torch.cat((query, retrieved, (query - retrieved).abs(), query * retrieved), dim=-1)
        gate = self.fusion_gate(comparison).sigmoid()
        return self.reconstruct(query + gate * retrieved)
