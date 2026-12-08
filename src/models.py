import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class ResidualBlock(nn.Module):
    """ESRGAN-style residual block: no BatchNorm, residual scaling 0.2."""
    def __init__(self, channels=64, scale=0.2):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.PReLU(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        out = self.conv2(self.act(self.conv1(x)))
        return x + out * self.scale


class UpsampleBlock(nn.Module):
    """Conv + PixelShuffle x2 (never ConvTranspose: checkerboard artifacts)."""
    def __init__(self, channels=64):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)
        self.act = nn.PReLU(channels)

    def forward(self, x):
        return self.act(self.shuffle(self.conv(x)))


class Generator(nn.Module):
    """SRResNet generator, 4x. Input/output in [-1, 1]."""
    def __init__(self, channels=64, num_blocks=16):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(3, channels, 9, padding=4), nn.PReLU(channels))
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(num_blocks)])
        self.body_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.up = nn.Sequential(UpsampleBlock(channels), UpsampleBlock(channels))
        self.tail = nn.Conv2d(channels, 3, 9, padding=4)

    def forward(self, x):
        feat = self.head(x)
        feat = feat + self.body_conv(self.body(feat))  # long skip (conv_mid fusion)
        out = self.tail(self.up(feat))  # linear tail: tanh saturates near black/white
        return out if self.training else out.clamp(-1.0, 1.0)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN with spectral norm; judges local texture per patch."""
    def __init__(self, base=64):
        super().__init__()
        # eps=1e-6 avoids fp16 underflow in power iteration; no SN on first/last
        # layer so input dynamic range and output logits are not squashed.
        sn = lambda m: spectral_norm(m, eps=1e-6)
        def block(cin, cout, stride):
            return nn.Sequential(
                sn(nn.Conv2d(cin, cout, 4, stride=stride, padding=1, bias=False)),
                nn.LeakyReLU(0.2, inplace=True),
            )
        self.net = nn.Sequential(
            nn.Conv2d(3, base, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            block(base, base * 2, 2), block(base * 2, base * 4, 2),
            block(base * 4, base * 8, 1),
            nn.Conv2d(base * 8, 1, 4, padding=1),
        )

    def forward(self, x):
        return self.net(x)
