"""FastAPI serving: POST /upscale with an image, returns 4x PNG + latency header."""
import io, time, torch
from fastapi import FastAPI, UploadFile
from fastapi.responses import Response
from PIL import Image
import sys; sys.path.insert(0, ".")
from src.models import Generator
from scripts.infer import infer

app = FastAPI(title="SRGAN+ Super-Resolution")
device = "cuda" if torch.cuda.is_available() else "cpu"
gen = Generator().to(device).eval()
gen.load_state_dict(torch.load("checkpoints/stage2_best.pt", map_location=device))

@app.post("/upscale")
async def upscale(file: UploadFile):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    start = time.time()
    out = infer(gen, img, device)
    buf = io.BytesIO(); out.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png",
                    headers={"X-Latency-Ms": str(int((time.time() - start) * 1000))})
