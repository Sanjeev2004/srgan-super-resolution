# SRGAN+ — Real-World 4x Perceptual Super-Resolution

Perceptual 4x image super-resolution with a BatchNorm-free residual generator
(PixelShuffle upsampling) and a spectral-normalized PatchGAN discriminator,
trained in two stages (L1 pre-training, then adversarial + VGG perceptual
fine-tuning) on DIV2K with realistic degradations (blur + JPEG + noise).

## Quickstart
```bash
pip install -r requirements.txt
python scripts/download_data.py --out data
python scripts/train_stage1.py --config configs/default.yaml
python scripts/train_stage2.py --config configs/default.yaml --init checkpoints/stage1_best.pt
python scripts/evaluate.py --checkpoint checkpoints/stage2_best.pt --benchmarks Set14 BSD100
python scripts/infer.py --checkpoint checkpoints/stage2_best.pt --input photo.jpg --output photo_sr.png
```

## Layout
- `src/models.py` generator + discriminator
- `src/dataset.py` DIV2K patches + degradation pipeline
- `src/losses.py` L1 + VGG perceptual + RaGAN/hinge
- `src/metrics.py` PSNR / SSIM / LPIPS / FID helpers
- `scripts/` download, train stage 1/2, evaluate, infer, export ONNX
- `app/` FastAPI serving with tiled inference
- `notebooks/01_colab_train.ipynb` Colab/Kaggle training notebook

See PLAN.md for the 2-week plan, failure modes, and resume bullets.
Metrics table is filled only with measured numbers after evaluation.
