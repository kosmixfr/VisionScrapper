"""Prépare OmniParser/ pour VisionScrapper (appelé par setup.ps1 / setup.sh, avec le Python du venv).

1. Patche OmniParser/util/utils.py : les OCR (EasyOCR, PaddleOCR) ne sont plus créés à l'import
   mais à la demande par get_easyocr_reader() / get_paddle_ocr(), qu'appelle browser_agent.py
   (et paddleocr n'est importé que si OCR_ENGINE=paddleocr).
2. Télécharge les poids microsoft/OmniParser-v2.0 dans OmniParser/weights/ :
   icon_detect_v3/model.pt (YOLO) et icon_caption_florence/ (Florence-2).

Idempotent : relancer ne refait que ce qui manque.
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OMNI = ROOT / "OmniParser"
UTILS = OMNI / "util" / "utils.py"
WEIGHTS = OMNI / "weights"
REPO_ID = "microsoft/OmniParser-v2.0"

# Bloc d'origine d'OmniParser : OCR instanciés dès l'import du module
ORIGINAL_OCR = re.compile(
    r"import easyocr\s*\n"
    r"from paddleocr import PaddleOCR\s*\n"
    r"reader = easyocr\.Reader\(\['en'\]\)\s*\n"
    r"paddle_ocr = PaddleOCR\((?P<args>.*?)\)\s*\n",
    re.DOTALL,
)

LAZY_OCR = '''import functools

# OCR chargés à la demande (patch VisionScrapper, setup_omniparser.py) : importer ce module ne
# charge ni EasyOCR ni PaddleOCR, et paddlepaddle n'est requis que si on l'utilise
@functools.lru_cache(maxsize=None)
def get_easyocr_reader():
    import easyocr
    return easyocr.Reader(['en'])

@functools.lru_cache(maxsize=None)
def get_paddle_ocr():
    from paddleocr import PaddleOCR
    return PaddleOCR({args})
'''


def patch_utils() -> None:
    text = UTILS.read_text(encoding="utf-8")
    if "def get_easyocr_reader" in text and "def get_paddle_ocr" in text:
        print("[omniparser] util/utils.py déjà patché")
        return
    m = ORIGINAL_OCR.search(text)
    if not m:
        sys.exit("[omniparser] util/utils.py : bloc OCR d'origine introuvable (OmniParser a changé ?). "
                 "Ajouter à la main get_easyocr_reader() et get_paddle_ocr() (voir setup_omniparser.py).")
    args = m["args"].replace("\n", "\n    ")   # arguments d'origine, indentés dans la fonction
    text = text[:m.start()] + LAZY_OCR.format(args=args) + text[m.end():]
    text = text.replace("paddle_ocr.ocr(", "get_paddle_ocr().ocr(")
    text = text.replace("reader.readtext(", "get_easyocr_reader().readtext(")
    UTILS.write_text(text, encoding="utf-8")
    print("[omniparser] util/utils.py patché (OCR chargés à la demande)")


def download_weights() -> None:
    detect = WEIGHTS / "icon_detect_v3" / "model.pt"
    caption = WEIGHTS / "icon_caption_florence"
    if detect.is_file() and (caption / "model.safetensors").is_file():
        print("[omniparser] poids déjà présents")
        return
    from huggingface_hub import snapshot_download
    print(f"[omniparser] téléchargement des poids {REPO_ID} (~1,4 Go)...")
    snapshot_download(REPO_ID, local_dir=WEIGHTS,
                      allow_patterns=["icon_detect_v3/*", "icon_caption/*"])
    # le dépôt Hugging Face nomme le dossier Florence-2 icon_caption ; le code attend icon_caption_florence
    src = WEIGHTS / "icon_caption"
    if src.is_dir():
        if caption.exists():
            shutil.rmtree(caption)
        src.rename(caption)
    missing = [p for p in (detect, caption / "model.safetensors", caption / "config.json") if not p.is_file()]
    if missing:
        sys.exit("[omniparser] poids manquants après téléchargement : " + ", ".join(map(str, missing)))
    print("[omniparser] poids OK")


if __name__ == "__main__":
    if not UTILS.is_file():
        sys.exit(f"[omniparser] {UTILS} introuvable : cloner d'abord OmniParser à côté de browser_agent.py")
    patch_utils()
    if "--no-weights" not in sys.argv:
        download_weights()
