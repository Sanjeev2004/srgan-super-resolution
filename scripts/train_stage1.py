"""Stage 1: generator only, L1 loss. Never skip - SRGAN from scratch collapses."""
import argparse, pathlib, torch, yaml
from torch.utils.data import DataLoader
import sys; sys.path.insert(0, ".")
from src.dataset import DIV2KPatches
from src.models import Generator

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/default.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = DIV2KPatches(f"{cfg['data_root']}/DIV2K_train_HR", cfg["hr_patch"], cfg["scale"], cfg["realistic_prob"])
    dl = DataLoader(ds, cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"])
    gen = Generator().to(device)
    opt = torch.optim.Adam(gen.parameters(), lr=cfg["stage1"]["lr"], betas=tuple(cfg["stage1"]["betas"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["stage1"]["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    ckpt = pathlib.Path(cfg["checkpoint_dir"]); ckpt.mkdir(exist_ok=True)
    for epoch in range(cfg["stage1"]["epochs"]):
        gen.train(); total = 0.0
        for lr, hr in dl:
            lr, hr = lr.to(device), hr.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                loss = torch.nn.functional.l1_loss(gen(lr), hr)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item()
        sched.step()
        print(f"epoch {epoch} L1 {total/len(dl):.4f}")
        torch.save(gen.state_dict(), ckpt / "stage1_last.pt")
    torch.save(gen.state_dict(), ckpt / "stage1_best.pt")

if __name__ == "__main__":
    main()
