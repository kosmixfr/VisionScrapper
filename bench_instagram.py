"""Mesure le temps image -> rendu annoté (modèles déjà chargés). Usage: bench_instagram.py [image] [runs]"""
import base64, io, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OMNI = ROOT / "OmniParser"
sys.path.insert(0, str(OMNI))

import torch
from PIL import Image
from util.utils import check_ocr_box, get_yolo_model, get_caption_model_processor, get_som_labeled_img

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "instagram.png"
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 10
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Chargement (non mesuré) ---
yolo = get_yolo_model(device=device)
caption = get_caption_model_processor("florence2", str(OMNI / "weights/icon_caption_florence"), device=device)
img_bytes = src.read_bytes()  # image déjà en mémoire, comme si on la recevait


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


def run_once():
    t = {}
    sync(); t0 = time.perf_counter()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    ratio = max(image.size) / 3200
    cfg = {"text_scale": 0.8 * ratio, "text_thickness": max(int(2 * ratio), 1),
           "text_padding": max(int(3 * ratio), 1), "thickness": max(int(3 * ratio), 1)}
    t1 = time.perf_counter()
    (text, ocr_bbox), _ = check_ocr_box(image, display_img=False, output_bb_format="xyxy",
                                        easyocr_args={"paragraph": False, "text_threshold": 0.9}, use_paddleocr=os.environ.get("OCR_ENGINE", "easyocr").lower() == "paddleocr")
    sync(); t2 = time.perf_counter()
    labeled_b64, _, parsed = get_som_labeled_img(
        image, yolo, BOX_TRESHOLD=0.05, output_coord_in_ratio=True, ocr_bbox=ocr_bbox,
        draw_bbox_config=cfg, caption_model_processor=caption, ocr_text=text,
        use_local_semantics=True, iou_threshold=0.1, imgsz=640, batch_size=64)
    sync(); t3 = time.perf_counter()
    Image.open(io.BytesIO(base64.b64decode(labeled_b64))).load()  # rendu final prêt
    t4 = time.perf_counter()
    t["décodage image"] = t1 - t0
    t["OCR (" + os.environ.get("OCR_ENGINE", "easyocr") + ")"] = t2 - t1
    t["YOLO + Florence + dessin"] = t3 - t2
    t["décodage rendu"] = t4 - t3
    t["TOTAL"] = t4 - t0
    return t, len(parsed)


import contextlib, os
quiet = contextlib.redirect_stdout(open(os.devnull, "w"))

with quiet:
    warm, n = run_once()  # warm-up (init CUDA / cuDNN, compilation des kernels)
results = []
for _ in range(runs):
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        results.append(run_once()[0])

print(f"Image : {src.name}  |  {n} éléments  |  device : {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
print(f"1er passage (à froid, après chargement) : {warm['TOTAL']*1000:.0f} ms")
print(f"\n{runs} passages à chaud :")
print(f"{'étape':28s} {'médiane':>9s} {'min':>8s} {'max':>8s}")
for k in results[0]:
    v = [r[k] * 1000 for r in results]
    print(f"{k:28s} {statistics.median(v):7.0f}ms {min(v):6.0f}ms {max(v):6.0f}ms")
