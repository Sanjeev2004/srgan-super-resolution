import argparse, torch, sys
sys.path.insert(0, ".")
from src.models import Generator
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="checkpoints/srgan.onnx")
    args = ap.parse_args()
    gen = Generator().eval(); gen.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    dummy = torch.randn(1, 3, 64, 64)
    torch.onnx.export(gen, dummy, args.out, opset_version=17,
                      input_names=["lr"], output_names=["sr"],
                      dynamic_axes={"lr": {2: "h", 3: "w"}, "sr": {2: "h4", 3: "w4"}})
    print("exported", args.out)
