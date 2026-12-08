"""Single-image 4x inference with tiled processing for large uploads."""
import argparse, torch
from PIL import Image
import numpy as np
import sys; sys.path.insert(0, ".")
from src.dataset import to_tensor
from src.models import Generator

def infer(gen, img, device, tile=128, overlap=16):
    w, h = img.size
    out = Image.new("RGB", (w * 4, h * 4))
    for y in range(0, h, tile - overlap):
        for x in range(0, w, tile - overlap):
            patch = img.crop((x, y, min(x + tile, w), min(y + tile, h)))
            t = to_tensor(patch).unsqueeze(0).to(device)
            with torch.no_grad():
                sr = gen(t)[0].cpu()
            arr = ((sr.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            out.paste(Image.fromarray(arr), (x * 4, y * 4))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="output_sr.png")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = Generator().to(device).eval()
    gen.load_state_dict(torch.load(args.checkpoint, map_location=device))
    infer(gen, Image.open(args.input).convert("RGB"), device).save(args.output)
    print("saved", args.output)
