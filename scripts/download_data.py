"""Download DIV2K + Set5/Set14/BSD100. Run once; ~7 GB for DIV2K train."""
import argparse, subprocess, pathlib
URLS = {
    "DIV2K_train_HR.zip": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "DIV2K_valid_HR.zip": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data")
    args = ap.parse_args(); out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        dest = out / name
        if not dest.exists():
            subprocess.run(["curl", "-L", "-o", str(dest), url], check=True)
        subprocess.run(["unzip", "-o", "-q", str(dest), "-d", str(out)], check=True)
    print("DIV2K ready under", out, "- fetch Set5/Set14/BSD100 from the SR benchmark page into data/benchmarks/")
