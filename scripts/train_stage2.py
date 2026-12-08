"""Stage 2: adversarial + perceptual fine-tuning from Stage 1 weights."""
import argparse, pathlib, torch, yaml
from torch.utils.data import DataLoader
import sys; sys.path.insert(0, ".")
from src.dataset import DIV2KPatches
from src.models import Generator, PatchDiscriminator
from src.losses import VGGPerceptual, ragan_d_loss, ragan_g_loss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--init", default="checkpoints/stage1_best.pt")
    args = ap.parse_args(); cfg = yaml.safe_load(open(args.config)); s2 = cfg["stage2"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = DIV2KPatches(f"{cfg['data_root']}/DIV2K_train_HR", s2.get("hr_patch", cfg["hr_patch"]), cfg["scale"], cfg["realistic_prob"])
    dl = DataLoader(ds, s2.get("batch_size", cfg["batch_size"]), shuffle=True, num_workers=cfg["num_workers"])
    gen = Generator().to(device); gen.load_state_dict(torch.load(args.init, map_location=device))
    disc = PatchDiscriminator().to(device)
    perc = VGGPerceptual().to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=s2["lr_g"], betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=s2["lr_d"], betas=(0.9, 0.999))  # TTUR
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ckpt = pathlib.Path(cfg["checkpoint_dir"]); ckpt.mkdir(exist_ok=True)
    for epoch in range(s2["epochs"]):
        for lr, hr in dl:
            lr, hr = lr.to(device), hr.to(device)
            # Generator step (VGG loss runs fp32 internally)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                sr = gen(lr)
                with torch.no_grad():
                    pred_real = disc(hr)
                g_loss = (s2["lambda_pix"] * torch.nn.functional.l1_loss(sr, hr)
                          + s2["lambda_perc"] * perc(sr, hr)
                          + s2["lambda_adv"] * ragan_g_loss(pred_real, disc(sr)))
            scaler.scale(g_loss).backward()
            scaler.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            scaler.step(opt_g)
            # Discriminator step
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                d_loss = ragan_d_loss(disc(hr), disc(sr.detach()))
            scaler.scale(d_loss).backward()
            scaler.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            scaler.step(opt_d)
            scaler.update()  # once, after both optimizers
        print(f"epoch {epoch} G {g_loss.item():.4f} D {d_loss.item():.4f}")
        torch.save(gen.state_dict(), ckpt / "stage2_last.pt")
    torch.save(gen.state_dict(), ckpt / "stage2_best.pt")

if __name__ == "__main__":
    main()
