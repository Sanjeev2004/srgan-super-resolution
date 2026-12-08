import math
import torch
import torch.nn.functional as F


def psnr(sr, hr, border=4):
    """PSNR on [-1,1] tensors, border cropped per SR paper convention."""
    sr = (sr[..., border:-border, border:-border] + 1) / 2
    hr = (hr[..., border:-border, border:-border] + 1) / 2
    mse = F.mse_loss(sr, hr).item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim_simple(sr, hr):
    # Use piqa/torchmetrics in evaluation for the reported number; this is a
    # dependency-free sanity check only.
    sr, hr = (sr + 1) / 2, (hr + 1) / 2
    mu_x, mu_y = sr.mean(), hr.mean()
    var_x, var_y = sr.var(), hr.var()
    cov = ((sr - mu_x) * (hr - mu_y)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_x * mu_y + c1) * (2 * cov + c2)) /
            ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))).item()
