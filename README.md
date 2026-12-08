# SRGAN+ — Real-World 4× Perceptual Super-Resolution

A 4× image super-resolution system that takes a small, blurry, compressed photo
and reconstructs a sharper, larger version of it — trained to handle the kind
of degradation real photos actually have (blur, JPEG compression, sensor noise),
not just clean bicubic downscaling.

Built with PyTorch. Generator: BatchNorm-free residual network with PixelShuffle
upsampling. Discriminator: spectral-normalized PatchGAN. Training: two stages —
L1 pre-training first, then adversarial fine-tuning with a multi-scale VGG
perceptual loss and relativistic average GAN (RaGAN) objective.

> **Status:** Stage 1 training in progress on Kaggle (2× Tesla T4).
> The results table below will be filled only with measured numbers after
> evaluation — no placeholder metrics.

---

## Why this project

Most super-resolution demos train on bicubic-downscaled images and fall apart on
real photos. A phone photo is blurred, JPEG-compressed, and noisy; a model that
has only seen clean downscaling produces waxy, over-smoothed output.

SRGAN+ addresses this directly:

- **Realistic degradation pipeline** — half the training pairs are created with
  blur + downscale + JPEG compression + Gaussian noise, so the model learns to
  undo real-world damage, not just upscale.
- **Perception over pixel-averaging** — an L1-only model maximizes PSNR but
  looks blurry, because averaging all plausible sharp images gives a smooth one.
  The adversarial + perceptual stage trades a little PSNR for visibly sharper
  texture. This perception–distortion tradeoff is measured, not just claimed.
- **Practical size** — the generator is small enough to export to ONNX and serve
  behind a FastAPI endpoint with tiled inference for large images.

Use cases this maps to: e-commerce product photos, CCTV/ANPR frame enhancement,
scanned-document/OCR preprocessing, and old-photo restoration.

---

## Architecture

### Generator (`src/models.py`)
- Input convolution (3 → 64 channels)
- **16 residual blocks**, each: Conv → PReLU → Conv, with residual scaling 0.2
  and **no BatchNorm** (BatchNorm in SR networks causes artifacts and limits
  range flexibility; removing it follows the EDSR finding)
- Long skip connection: body output is fused with the shallow features
- **2× PixelShuffle upsampling blocks** (each doubles resolution: 64→256
  channels rearranged into 2× spatial size), giving 4× total
- Output convolution with a **linear tail** — no tanh, which saturates gradients
  near black/white. Clamping to [0, 1] happens only at evaluation/inference.

### Discriminator (`src/models.py`)
- **70×70 PatchGAN** — judges local patches instead of the whole image, which
  forces sharp local texture
- **Spectral normalization** on the middle layers for stable adversarial
  training (not on the first/last layer, following common practice)
- LeakyReLU activations, no BatchNorm (spectral norm replaces it)

### Losses (`src/losses.py`)
| Term | Weight | Purpose |
|---|---|---|
| L1 pixel loss | 0.08 | Keeps colours and structure faithful |
| Multi-scale VGG19 perceptual loss | 1.0 | Matches feature-space texture at 5 depths (conv1_2 … conv5_4), computed in fp32 to avoid overflow |
| RaGAN adversarial loss | 0.03 | Pushes output toward realistic sharpness |

Relativistic average GAN: the discriminator estimates whether a real image is
more realistic than the average fake (and vice versa), which stabilizes training
compared to the vanilla GAN objective.

---

## Data

- **Training:** DIV2K (800 train / 100 validation high-resolution images).
  Random HR patches are cropped on the fly — 128×128 in Stage 1, 192×192 in
  Stage 2.
- **Degradation:** each patch is downscaled 4× to create the LR input.
  With 50% probability the degradation is realistic: Gaussian blur → downscale →
  clamp → JPEG compression (quality sampled per sample) → Gaussian noise.
  Otherwise plain bicubic downscale, so the model handles both.
- **Evaluation benchmarks:** Set5, Set14, BSD100 (standard SR benchmarks).
  Planned stretch: TextZoom, to measure OCR accuracy before/after SR.

Download DIV2K with:

```bash
python scripts/download_data.py --out data
```

That fetches DIV2K train/validation only. The Set5/Set14/BSD100 benchmark
images are not bundled — download them from the standard SR benchmark page
and put the PNGs under `data/benchmarks/Set5/`, `data/benchmarks/Set14/`
and `data/benchmarks/BSD100/` before running evaluation.

---

## Training

Two stages, because adversarial training from scratch is unstable and slow:

### Stage 1 — L1 pre-training (80 epochs)
The generator learns the basic mapping with L1 loss only. This gives a
PSNR-strong, slightly smooth model and a stable initialization for Stage 2.
Adam, lr 2e-4, batch 16, HR patch 128.

### Stage 2 — Adversarial fine-tuning (40 epochs)
Generator + discriminator trained together with the full loss above.
Adam, lr G 1e-4 / D 5e-5, batch 8, HR patch 192, AMP mixed precision with
gradient clipping, VGG loss kept in fp32.

```bash
pip install -r requirements.txt
python scripts/download_data.py --out data
python scripts/train_stage1.py --config configs/default.yaml
python scripts/train_stage2.py --config configs/default.yaml --init checkpoints/stage1_best.pt
```

Checkpoints: each stage saves `stage{1,2}_last.pt` after every epoch and
`stage{1,2}_best.pt` at the end of training (the final-epoch weights — there
is no validation-based selection, so treat "best" as "final").

All hyperparameters live in `configs/default.yaml`. Training was run on
Kaggle's free 2× T4 GPUs; the notebook in `notebooks/` reproduces the setup
on Colab or Kaggle.

> Note for Kaggle users: launching training with `!nohup ... &` in a notebook
> cell gets the process killed when the cell ends. Launch it from a Python
> cell with `subprocess.Popen(..., start_new_session=True)` instead.

---

## Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/stage2_best.pt --benchmarks Set14 BSD100
```

Metrics: **PSNR** and windowed **SSIM** (distortion), plus **LPIPS**
(perceptual similarity) when the `lpips` package is installed. Each run
also reports the bicubic-upscale baseline on the same images. Run it once
per checkpoint — `stage1_best.pt`, then `stage2_best.pt` — so the
perception–distortion tradeoff is visible in numbers.

| Model | Set14 PSNR | Set14 SSIM | Set14 LPIPS | BSD100 PSNR | BSD100 SSIM | BSD100 LPIPS |
|---|---|---|---|---|---|---|
| Bicubic baseline | — | — | — | — | — | — |
| Stage 1 (L1) | — | — | — | — | — | — |
| Stage 2 (SRGAN+) | — | — | — | — | — | — |

*(Filled after evaluation with measured values only.)*

---

## Inference & serving

Single image:

```bash
python scripts/infer.py --checkpoint checkpoints/stage2_best.pt --input photo.jpg --output photo_sr.png
```

ONNX export (dynamic height/width):

```bash
python scripts/export_onnx.py --checkpoint checkpoints/stage2_best.pt --out srgan.onnx
```

FastAPI service with tiled inference (large images are split into overlapping
tiles so memory stays bounded):

Build from the repository root (the Dockerfile copies `requirements.txt`,
`src/` and `app/`), with `checkpoints/stage2_best.pt` present in the repo
first — checkpoints are git-ignored, so a fresh clone has none:

```bash
docker build -f app/Dockerfile -t srgan . && docker run -p 7860:7860 srgan
# POST an image file to /upscale, get the 4x PNG back
```

---

## Repository layout

```
src/
  models.py     Generator (16 residual blocks, PixelShuffle) + PatchGAN discriminator
  dataset.py    DIV2K patch sampling + realistic degradation pipeline
  losses.py     L1 + multi-scale VGG perceptual + RaGAN losses
  metrics.py    PSNR + windowed SSIM (LPIPS via the lpips package in evaluate.py)
scripts/
  download_data.py   Fetch DIV2K
  train_stage1.py    L1 pre-training
  train_stage2.py    Adversarial + perceptual fine-tuning
  evaluate.py        Benchmark evaluation (Set5/Set14/BSD100)
  infer.py           Single-image 4x upscale
  export_onnx.py     ONNX export with dynamic axes
app/
  main.py            FastAPI serving, tiled inference
  Dockerfile
configs/
  default.yaml       All hyperparameters
notebooks/
  01_colab_train.ipynb   Colab/Kaggle training notebook
tests/
  test_models.py     Shape tests for generator/discriminator
PLAN.md              Project plan, design decisions, failure modes
```

## Tests

```bash
python -m pytest tests/ -q
```

Covers generator output shape (32×32 → 128×128 at 4×) and discriminator
patch output. The full pipeline (dataset → training step → inference → ONNX
export) was smoke-tested end to end before GPU training.

---

## Design decisions worth noting

- **No BatchNorm in the generator** — EDSR showed BN hurts SR quality and
  wastes memory; residual scaling (0.2) keeps deep residual training stable.
- **No tanh output** — saturates near black/white and kills gradients there.
- **Multi-scale VGG loss in fp32** — single-layer perceptual loss misses either
  fine texture or structure; fp16 VGG features overflow.
- **RaGAN over vanilla GAN** — relativistic objective, more stable, better
  gradients for the generator.
- **50% realistic degradation** — all-realistic training hurts clean-image
  performance; the mix handles both.

## Known limitations

- 4× only; other scales need retraining.
- GAN stage can hallucinate plausible-but-wrong texture (e.g. in text) — the
  L1 term limits this but does not eliminate it.
- Trained on DIV2K natural images; faces/documents may benefit from
  domain-specific fine-tuning.

## References

- Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a
  Generative Adversarial Network* (SRGAN), CVPR 2017
- Lim et al., *Enhanced Deep Residual Networks for Single Image
  Super-Resolution* (EDSR), CVPRW 2017
- Wang et al., *ESRGAN: Enhanced Super-Resolution Generative Adversarial
  Networks*, ECCVW 2018
- Jolicoeur-Martineau, *The relativistic discriminator*, ICLR 2019

## Author

Sanjeev Kumar — DTU CSE 2026, AI/ML Engineer.
[GitHub](https://github.com/Sanjeev2004) ·
[LinkedIn](https://www.linkedin.com/in/frsanjeev/)
