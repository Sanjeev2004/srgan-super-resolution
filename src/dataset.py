import io
import random
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from pathlib import Path


def degrade(hr: Image.Image, scale=4, realistic=False) -> Image.Image:
    """HR -> LR. Realistic mode mimics WhatsApp/JPEG photos, not just bicubic."""
    w, h = hr.size
    img = hr
    if realistic:
        if random.random() < 0.8:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 1.2)))
    lr = img.resize((w // scale, h // scale), Image.BICUBIC)
    if realistic:
        buf = io.BytesIO()
        lr.save(buf, format="JPEG", quality=random.randint(50, 95))
        buf.seek(0)
        lr = Image.open(buf).convert("RGB")
        if random.random() < 0.5:
            arr = np.asarray(lr).astype(np.float32)
            arr += np.random.normal(0, random.uniform(1, 5), arr.shape)
            lr = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return lr


def to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


class DIV2KPatches(Dataset):
    def __init__(self, root, hr_patch=128, scale=4, realistic_prob=0.5, length=30000):
        self.files = sorted(Path(root).rglob("*.png")) + sorted(Path(root).rglob("*.jpg"))
        assert self.files, f"No images under {root} - run scripts/download_data.py"
        self.hr_patch, self.scale = hr_patch, scale
        self.realistic_prob, self.length = realistic_prob, length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        img = Image.open(random.choice(self.files)).convert("RGB")
        p = self.hr_patch
        if img.width < p or img.height < p:
            img = img.resize((max(img.width, p), max(img.height, p)), Image.BICUBIC)
        x = random.randint(0, img.width - p)
        y = random.randint(0, img.height - p)
        hr = img.crop((x, y, x + p, y + p))
        if random.random() < 0.5:
            hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
        lr = degrade(hr, self.scale, realistic=random.random() < self.realistic_prob)
        return to_tensor(lr), to_tensor(hr)
