"""Démo OmniParser sur instagram.png -> instagram_parsed.png + instagram_parsed.json"""
import base64, io, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OMNI = ROOT / "OmniParser"
sys.path.insert(0, str(OMNI))

import torch
from PIL import Image
from util.utils import check_ocr_box, get_yolo_model, get_caption_model_processor, get_som_labeled_img

src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "instagram.png"
device = "cuda" if torch.cuda.is_available() else "cpu"

t0 = time.time()
yolo = get_yolo_model(device=device)
caption = get_caption_model_processor("florence2", str(OMNI / "weights/icon_caption_florence"), device=device)
print(f"Modèles chargés en {time.time()-t0:.1f}s sur {device}")

image = Image.open(src).convert("RGB")
ratio = max(image.size) / 3200
draw_cfg = {
    "text_scale": 0.8 * ratio,
    "text_thickness": max(int(2 * ratio), 1),
    "text_padding": max(int(3 * ratio), 1),
    "thickness": max(int(3 * ratio), 1),
}

t0 = time.time()
(text, ocr_bbox), _ = check_ocr_box(image, display_img=False, output_bb_format="xyxy",
                                    easyocr_args={"paragraph": False, "text_threshold": 0.9}, use_paddleocr=False)
labeled_b64, coords, parsed = get_som_labeled_img(
    image, yolo, BOX_TRESHOLD=0.05, output_coord_in_ratio=True, ocr_bbox=ocr_bbox,
    draw_bbox_config=draw_cfg, caption_model_processor=caption, ocr_text=text,
    use_local_semantics=True, iou_threshold=0.1, imgsz=640, batch_size=64,
)
print(f"Parsing en {time.time()-t0:.1f}s — {len(parsed)} éléments")

out_dir = src.parent / "out"
out_dir.mkdir(exist_ok=True)
out_img = out_dir / (src.stem + "_parsed.png")
out_json = out_dir / (src.stem + "_parsed.json")
Image.open(io.BytesIO(base64.b64decode(labeled_b64))).save(out_img)
out_json.write_text(json.dumps(parsed, ensure_ascii=False, indent=2, default=float))
for i, el in enumerate(parsed):
    print(f"{i:3d} [{el['type']:4s}] {'clic' if el['interactivity'] else '    '} {el['content']}")
print("->", out_img, out_json)
