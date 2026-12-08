import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights


class VGGPerceptual(nn.Module):
    """Multi-scale VGG19 perceptual loss, fp32 only (fp16 overflows in VGG).

    Pre-activation slices: conv1_2, conv2_2, conv3_4, conv4_4, conv5_4.
    torchvision vgg19 features: index 34 = conv5_4 conv, 35 = its ReLU,
    so the last slice ends at 35 for pre-activation features.
    """
    def __init__(self):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.slices = nn.ModuleList([vgg[:3], vgg[3:8], vgg[8:17], vgg[17:26], vgg[26:35]])
        self.weights = [0.1, 0.1, 1.0, 1.0, 1.0]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm(self, x):
        return ((x.float() + 1.0) * 0.5 - self.mean) / self.std

    def forward(self, sr, hr):
        with torch.amp.autocast("cuda", enabled=False):
            f_x, r_x = self._norm(sr), self._norm(hr)
            loss = 0.0
            for s, w in zip(self.slices, self.weights):
                f_x = s(f_x)
                with torch.no_grad():
                    r_x = s(r_x)
                loss = loss + w * F.l1_loss(f_x, r_x)
            return loss


_bce = nn.BCEWithLogitsLoss()


def ragan_d_loss(real, fake):
    """Relativistic average GAN over patch logits (mean over B,H,W)."""
    return 0.5 * (_bce(real - fake.mean(), torch.ones_like(real))
                  + _bce(fake - real.mean(), torch.zeros_like(fake)))


def ragan_g_loss(real, fake):
    return 0.5 * (_bce(real - fake.mean(), torch.zeros_like(real))
                  + _bce(fake - real.mean(), torch.ones_like(fake)))
