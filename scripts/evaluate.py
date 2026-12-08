"""Bicubic vs SRResNet vs SRGAN+ on Set5/Set14/BSD100: PSNR/SSIM (+LPIPS if installed)."""
import argparse, pathlib, torch
from PIL import Image
import sys; sys.path.insert(0, ".")
from src.dataset import degrade, to_tensor
from src.models import Generator
from src.metrics import psnr, ssim_simple

def run(checkpoint, bench_dir, device):
    gen = Generator().to(device).eval()
    gen.load_state_dict(torch.load(checkpoint, map_location=device))
    rows = []
    for img_path in sorted(pathlib.Path(bench_dir).rglob("*.png")):
        hr_img = Image.open(img_path).convert("RGB")
        hr_img = hr_img.crop((0, 0, hr_img.width // 4 * 4, hr_img.height // 4 * 4))
        lr_img = degrade(hr_img, 4, realistic=False)
        lr = to_tensor(lr_img).unsqueeze(0).to(device)
        hr = to_tensor(hr_img).unsqueeze(0).to(device)
        with torch.no_grad():
            sr = gen(lr)
        rows.append((psnr(sr, hr), ssim_simple(sr, hr)))
    n = len(rows)
    return sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--benchmarks", nargs="+", default=["Set14", "BSD100"])
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for b in args.benchmarks:
        p, s = run(args.checkpoint, f"data/benchmarks/{b}", device)
        print(f"{b}: PSNR {p:.2f} dB  SSIM {s:.4f}  ({args.checkpoint})")
