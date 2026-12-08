"""Evaluate a checkpoint vs the bicubic baseline on Set5/Set14/BSD100.

Reports PSNR and windowed SSIM for both. LPIPS is reported too when the
`lpips` package is installed (it is in requirements.txt); pass --no-lpips
to skip it. Benchmark images are read from data/benchmarks/<name>/ as PNGs
(see README: download_data.py fetches DIV2K only, benchmarks are manual).
Run once per checkpoint (e.g. stage1_best.pt, then stage2_best.pt) to fill
the results table in the README.
"""
import argparse
import pathlib
import sys

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, ".")
from src.dataset import degrade, to_tensor
from src.metrics import psnr, ssim
from src.models import Generator


def load_lpips(device):
    try:
        import lpips
    except ImportError:
        return None
    return lpips.LPIPS(net="alex").to(device).eval()


def run(checkpoint, bench_dir, device, lpips_fn=None):
    gen = Generator().to(device).eval()
    gen.load_state_dict(torch.load(checkpoint, map_location=device))
    paths = sorted(pathlib.Path(bench_dir).rglob("*.png"))
    if not paths:
        raise SystemExit(
            f"No PNGs under {bench_dir} - put the benchmark images there first "
            "(data/benchmarks/Set14, data/benchmarks/BSD100, ...)."
        )
    totals = {"model_psnr": 0.0, "model_ssim": 0.0,
              "bicubic_psnr": 0.0, "bicubic_ssim": 0.0,
              "model_lpips": 0.0, "bicubic_lpips": 0.0}
    for img_path in paths:
        hr_img = Image.open(img_path).convert("RGB")
        hr_img = hr_img.crop((0, 0, hr_img.width // 4 * 4, hr_img.height // 4 * 4))
        lr_img = degrade(hr_img, 4, realistic=False)
        lr = to_tensor(lr_img).unsqueeze(0).to(device)
        hr = to_tensor(hr_img).unsqueeze(0).to(device)
        with torch.no_grad():
            sr = gen(lr).clamp(-1, 1)
            bicubic = F.interpolate(
                lr, scale_factor=4, mode="bicubic", align_corners=False
            ).clamp(-1, 1)
            totals["model_psnr"] += psnr(sr, hr)
            totals["model_ssim"] += ssim(sr, hr)
            totals["bicubic_psnr"] += psnr(bicubic, hr)
            totals["bicubic_ssim"] += ssim(bicubic, hr)
            if lpips_fn is not None:
                totals["model_lpips"] += lpips_fn(sr, hr).item()
                totals["bicubic_lpips"] += lpips_fn(bicubic, hr).item()
    n = len(paths)
    return {k: v / n for k, v in totals.items()}, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--benchmarks", nargs="+", default=["Set14", "BSD100"])
    ap.add_argument("--no-lpips", action="store_true",
                    help="skip LPIPS even if the lpips package is installed")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = None if args.no_lpips else load_lpips(device)
    if lpips_fn is None and not args.no_lpips:
        print("lpips package not installed - reporting PSNR/SSIM only "
              "(pip install lpips to add LPIPS).")
    for b in args.benchmarks:
        m, n = run(args.checkpoint, f"data/benchmarks/{b}", device, lpips_fn)
        line = (f"{b} ({n} images, {args.checkpoint}): "
                f"model PSNR {m['model_psnr']:.2f} dB SSIM {m['model_ssim']:.4f}")
        if lpips_fn is not None:
            line += f" LPIPS {m['model_lpips']:.4f}"
        line += (f" | bicubic PSNR {m['bicubic_psnr']:.2f} dB "
                 f"SSIM {m['bicubic_ssim']:.4f}")
        if lpips_fn is not None:
            line += f" LPIPS {m['bicubic_lpips']:.4f}"
        print(line)
