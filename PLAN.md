# SRGAN+ — Real-World 4x Perceptual Super-Resolution

Chosen 2026-12-08 for portfolio/resume (Gemini 4 Neon research + KO review).

## Why this one
- Fills CV + generative DL gap; existing projects are LLM/RAG (SochSamajh) and tabular ML (FraudLens).
- Industry utility: e-commerce upscaling, CCTV/ANPR, OCR/document restoration.
- Trains on Colab/Kaggle T4 in 1–2 weeks part-time; quantitative benchmarks (PSNR/SSIM/LPIPS/FID).
- Interview hook: perception–distortion tradeoff.

Rejected: StyleGAN (compute-heavy, CelebA clone stigma), pix2pix (toy/outdated), CycleGAN (unstable, 4 networks), tabular augmentation GAN (overlaps FraudLens, weak demo).

## Data
- Train: DIV2K (800 train + 100 val), ~30k HR patches 128x128, LR 32x32 on the fly.
- Degradation: 50% bicubic (benchmark), 50% realistic (Gaussian blur + JPEG 50–95 + noise).
- Test: Set5, Set14, BSD100. Optional stretch: TextZoom OCR accuracy lift.

## Architecture
- Generator: SRResNet, 16 residual blocks, no BatchNorm, residual scaling 0.2, PixelShuffle x2 twice (4x), long skip.
- Discriminator: 70x70 PatchGAN + spectral norm.
- Loss: L1 (0.01) + VGG19 perceptual (1.0, pre-activation conv5_4) + RaGAN/hinge adversarial (5e-3).

## Plan (2 weeks part-time)
1. Days 1–2: data pipeline, pre-crop DIV2K 256x256, degradation engine.
2. Days 3–5: Stage 1 generator L1-only, 150–200 epochs, Adam lr 2e-4 cosine, batch 16 (~4–5h T4).
3. Days 6–8: Stage 2 adversarial fine-tune, 80–100 epochs, lr 1e-4 (~5–6h). Log grids every 5 epochs.
4. Days 9–10: eval Bicubic vs SRResNet vs SRGAN+ on Set5/Set14/BSD100; ONNX export + latency.
5. Days 11–14: FastAPI + Docker + React before/after slider, HF Spaces deploy, README with ablation + failure cases.

## Metrics to report (real numbers only)
PSNR, SSIM (Y-channel, 4px border), LPIPS, FID (N>=1000 patches), ONNX latency P50/P95.

## Failure modes
Mode collapse/spaghetti texture (lower adv weight), D overpowering (spectral norm, TTUR), checkerboard (PixelShuffle+ICNR, never ConvTranspose), domain gap (realistic degradation), Colab disconnects (Drive checkpoints, AMP fp16, batch 16).

## Resume line (fill real metrics after eval)
Perceptual 4x Image Super-Resolution (SRGAN+) | PyTorch, ONNX, FastAPI, Docker, React, OpenCV — two-stage L1-to-adversarial training on DIV2K, BatchNorm-free residual generator + spectral-norm PatchGAN; LPIPS/FID improvement over SRResNet baseline on Set14/BSD100; ONNX tiled inference deployed with comparison slider.
