import math
import torch
import torch.nn.functional as F


def psnr(sr, hr, border=4):
    """PSNR on [-1,1] tensors, border cropped per SR paper convention."""
    sr = (sr[..., border:-border, border:-border] + 1) / 2
    hr = (hr[..., border:-border, border:-border] + 1) / 2
    mse = F.mse_loss(sr.clamp(0, 1), hr.clamp(0, 1)).item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def _gaussian_window(size=11, sigma=1.5, channels=3, device=None, dtype=None):
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g[:, None] * g[None, :]
    return window.expand(channels, 1, size, size).contiguous()


def ssim(sr, hr, border=4):
    """Windowed SSIM (11x11 Gaussian, per channel) on [-1,1] tensors.

    Standard SSIM formulation; border cropped first, matching PSNR above.
    """
    if border:
        sr = sr[..., border:-border, border:-border]
        hr = hr[..., border:-border, border:-border]
    sr = ((sr + 1) / 2).clamp(0, 1)
    hr = ((hr + 1) / 2).clamp(0, 1)
    channels = sr.shape[1]
    window = _gaussian_window(channels=channels, device=sr.device, dtype=sr.dtype)
    pad = 5  # window_size // 2
    sr_pad = F.pad(sr, (pad, pad, pad, pad), mode="reflect")
    hr_pad = F.pad(hr, (pad, pad, pad, pad), mode="reflect")
    mu_sr = F.conv2d(sr_pad, window, groups=channels)
    mu_hr = F.conv2d(hr_pad, window, groups=channels)
    mu_sr_sq, mu_hr_sq, mu_sr_hr = mu_sr ** 2, mu_hr ** 2, mu_sr * mu_hr
    sigma_sr_sq = F.conv2d(sr_pad ** 2, window, groups=channels) - mu_sr_sq
    sigma_hr_sq = F.conv2d(hr_pad ** 2, window, groups=channels) - mu_hr_sq
    sigma_sr_hr = F.conv2d(sr_pad * hr_pad, window, groups=channels) - mu_sr_hr
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_sr_hr + c1) * (2 * sigma_sr_hr + c2)) / (
        (mu_sr_sq + mu_hr_sq + c1) * (sigma_sr_sq + sigma_hr_sq + c2)
    )
    return ssim_map.mean().item()


# Backwards-compatible alias (older scripts imported this name).
ssim_simple = ssim
