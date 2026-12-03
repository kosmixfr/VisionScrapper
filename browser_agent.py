"""Actions navigateur pour une IA : Chromium de l'utilisateur ou Camoufox (navigateur) + OmniParser (vision).

Boucle typique :
    with BrowserAgent() as agent:
        agent.goto("https://example.com")
        obs = agent.observe()          # capture + liste numérotée des éléments à l'écran
        agent.click(7)                 # clique l'élément n°7 de la dernière observation
        agent.type_text("bonjour", submit=True)
"""
from __future__ import annotations

import contextlib
import difflib
import inspect
import io
import unicodedata
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------------------------------- chronométrage
# TIMING=0 : aucune ligne `[timing]` ; 1 (défaut) : l'essentiel ; 2 : tout le détail (OmniParser, clics...)
_T0 = time.perf_counter()
# libellés détaillés (affichés seulement avec TIMING=2)
_DETAIL = ("OmniParser : import", "OmniParser : chargement YOLO", "OmniParser : chargement Florence",
           "OmniParser : init OCR", "OmniParser : warmup", "OmniParser : attente", "parse", "Florence-2",
           "capture", "analyse d'un écran", "click [", "type_text", "scroll", "_settle", "_scan", "fingerprint",
           "navigateur : fermeture")
_DETAIL_RE = re.compile(r"\[\d+\] (unchanged|construction|observe)")


def _timing_level() -> int:
    try:
        return int(os.environ.get("TIMING", "1"))
    except ValueError:
        return 1


def tlog(msg: str, level: int = 1):
    if _timing_level() >= level:
        print(f"[timing] {msg}", flush=True)


@contextlib.contextmanager
def timed(label: str, min_s: float = 0.0):
    """Affiche `[timing] label : X.XXs` à la sortie du bloc (même en cas d'erreur)."""
    t = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t
        if dt >= min_s:
            level = 2 if label.startswith(_DETAIL) or _DETAIL_RE.match(label) else 1
            tlog(f"{label} : {dt:.2f}s (t+{time.perf_counter() - _T0:.1f}s)", level)


def _timed_call(label: str, fn, *args, **kwargs):
    with timed(label):
        return fn(*args, **kwargs)


ROOT = Path(__file__).resolve().parent
OMNI = ROOT / "OmniParser"
# Profil dédié du navigateur Chromium automatisé (cookies et connexions conservés entre sessions)
DEFAULT_PROFILE = ROOT / ".browser-profile"


def _load_dotenv(path: Path):
    """Charge les lignes CLE=valeur d'un fichier .env dans os.environ.

    N'écrase pas une variable déjà définie dans le shell. Ignore les lignes vides et les commentaires (#).
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

# Seuil de confiance des boîtes OmniParser : plus haut = moins de boîtes = parsing plus rapide
BOX_THRESHOLD = float(os.environ.get("BOX_THRESHOLD", "0.05"))
# Périphérique forcé ("cuda" ou "cpu") ; vide = automatique (cuda si disponible)
DEVICE = os.environ.get("DEVICE") or None
# Moteur OCR : "easyocr" (défaut) ou "paddleocr" (https://github.com/PaddlePaddle/PaddleOCR)
OCR_ENGINE = os.environ.get("OCR_ENGINE", "easyocr").strip().lower()
# Nombre maximal de captures (écrans) analysées par observe() sur une page qui défile
MAX_TILES = int(os.environ.get("MAX_TILES", "15"))
# Attentes de observe() (secondes / ms) : avant d'attendre le chargement, entre deux écrans
# défilés, et durée maximale d'attente du réseau au repos
SETTLE_DELAY = float(os.environ.get("SETTLE_DELAY", "0.15"))
TILE_WAIT = float(os.environ.get("TILE_WAIT", "0.1"))
SETTLE_IDLE_MS = int(os.environ.get("SETTLE_IDLE_MS", "1500"))
# Page considérée stable quand ni le DOM ni le réseau n'ont bougé depuis SETTLE_QUIET_MS (ms)
SETTLE_QUIET_MS = int(os.environ.get("SETTLE_QUIET_MS", "200"))
# Navigateur : "chromium" (défaut, navigateur Chromium de l'utilisateur) ou "camoufox"
BROWSER = os.environ.get("BROWSER", "chromium").strip().lower()
# Dossier de profil du Chromium automatisé (BROWSER_PATH, l'exécutable, est lu par find_chromium)
BROWSER_PROFILE = os.environ.get("BROWSER_PROFILE", "").strip().strip('"') or str(DEFAULT_PROFILE)
# Se brancher sur un Chromium déjà lancé avec --remote-debugging-port (ex. http://localhost:9222)
BROWSER_CDP_URL = os.environ.get("BROWSER_CDP_URL", "").strip()
if BROWSER not in ("chromium", "camoufox"):
    # $BROWSER est aussi une variable système (ex. "firefox", "xdg-open") : ne pas planter
    print(f"[browser_agent] BROWSER={BROWSER!r} ignoré (valeurs : chromium | camoufox) -> chromium",
          file=sys.stderr)
    BROWSER = "chromium"
if OCR_ENGINE not in ("easyocr", "paddleocr"):
    raise ValueError(f"OCR_ENGINE invalide : {OCR_ENGINE!r} (attendu : easyocr ou paddleocr)")


# --------------------------------------------------------------------------- vision
@dataclass
class Element:
    """Élément d'interface détecté à l'écran (texte OCR ou icône), numéroté pour l'IA."""
    id: int
    type: str            # "text" ou "icon"
    content: str         # texte OCR ou description de l'icône
    interactive: bool
    bbox: tuple          # (x1, y1, x2, y2) en pixels CSS de la page ENTIÈRE (pas seulement de l'écran visible)
    center: tuple        # (x, y) en pixels CSS de la page entière
    fixed: bool = False  # élément collé à l'écran (en-tête fixe...) : coordonnées relatives au viewport
    # clé de l'ancre DOM (nœud sous la box au moment de la capture) : les actions relisent sa
    # position réelle au lieu de recalculer le défilement ; None = pas d'ancre, coordonnées seules
    anchor: str | None = None

    def line(self) -> str:
        """Ligne de description, ex. `[7] icon clic 'Connexion' @ (640, 120)`."""
        tag = "clic" if self.interactive else "    "
        return f"[{self.id}] {self.type:4s} {tag} {self.content.strip()!r} @ {self.center}"

    def short(self, include_coords: bool = False, width: int = 80) -> str:
        """Ligne compacte, ex. `[7] icon clic 'Connexion'` : texte tronqué à `width` caractères,
        position `@ (x, y)` seulement si `include_coords`."""
        text = " ".join(self.content.split())
        if len(text) > width:
            text = text[:width - 1] + "…"
        tag = " clic" if self.interactive else ""
        return f"[{self.id}] {self.type}{tag} {text!r}" + (f" @ {self.center}" if include_coords else "")


class ScreenParser:
    """Charge OmniParser une seule fois et transforme une capture en éléments."""

    # Nombre maximal d'entrées par cache (descriptions d'icônes, lignes de texte OCR)
    CACHE_SIZE = 8192

    def __init__(self, device: str | None = None, box_threshold=BOX_THRESHOLD, iou_threshold=0.1):
        """Charge les modèles OmniParser (YOLO de détection + Florence-2 de description).

        device : "cuda" ou "cpu" ; détecté automatiquement si None.
        box_threshold : seuil de confiance minimal des boîtes détectées.
        iou_threshold : seuil de chevauchement (IoU) pour fusionner les boîtes.
        """
        t_init = time.perf_counter()
        sys.path.insert(0, str(OMNI))
        with timed("OmniParser : import torch"):
            import torch
        with timed("OmniParser : import util.utils"), contextlib.redirect_stdout(io.StringIO()):
            from util import utils as omni
        self._omni = omni
        self._torch = torch
        self.device = device or DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device=cuda demandé mais torch ne voit pas de GPU "
                               "(vérifier l'installation de PyTorch avec CUDA)")
        print(f"[OmniParser] device={self.device} box_threshold={box_threshold} ocr={OCR_ENGINE}")
        # Les trois chargements sont indépendants : en parallèle, le démarrage prend le temps du
        # plus long au lieu de la somme (lecture des poids sur disque, init CUDA, init OCR)
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="omniparser-init") as pool:
            yolo = pool.submit(_timed_call, "OmniParser : chargement YOLO", omni.get_yolo_model, device=self.device)
            caption = pool.submit(_timed_call, "OmniParser : chargement Florence-2", omni.get_caption_model_processor,
                                  "florence2", str(OMNI / "weights/icon_caption_florence"), device=self.device)
            # créé ici (et non au premier parse) pour que tout le coût soit au démarrage
            ocr = pool.submit(_timed_call, f"OmniParser : init OCR ({OCR_ENGINE})",
                              omni.get_paddle_ocr if OCR_ENGINE == "paddleocr" else omni.get_easyocr_reader)
            self.yolo, self.caption, _ = yolo.result(), caption.result(), ocr.result()
        self.box_threshold = box_threshold
        self.iou_threshold = iou_threshold
        # Tout le travail GPU (YOLO, Florence-2) passe par ce thread unique :
        # - YOLO y tourne pendant que l'OCR (CPU pour PaddleOCR) tourne dans le thread appelant ;
        # - torch/CUDA paie ~1 s au premier appel de Florence dans chaque nouveau thread : un thread
        #   fixe, chauffé par `warmup`, évite de le repayer quel que soit le thread qui appelle `parse`
        self._gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omniparser-gpu")
        # description Florence-2 d'une icône, indexée par l'empreinte de sa vignette 64×64 : d'une
        # observation à l'autre (et entre écrans défilés qui se recouvrent) les mêmes icônes reviennent
        self._captions: dict[bytes, str] = {}
        # idem pour la reconnaissance PaddleOCR (texte, score) de chaque vignette de ligne
        self._texts: dict[bytes, tuple] = {}
        tlog(f"OmniParser : ScreenParser() prêt en {time.perf_counter() - t_init:.2f}s", 2)

    # ---- étapes
    def _cached(self, cache: dict, keys: list, compute) -> list:
        """Valeurs de `cache` pour `keys` ; `compute(indices)` calcule (dans l'ordre) celles qui manquent."""
        todo = list(dict.fromkeys(k for k in keys if k not in cache))
        if todo:
            first = {k: i for i, k in reversed(list(enumerate(keys)))}
            values = compute([first[k] for k in todo])
            if len(cache) + len(todo) > self.CACHE_SIZE:
                cache.clear()
            cache.update(zip(todo, values))
        return [cache[k] for k in keys]

    @staticmethod
    def _key(a) -> bytes:
        """Empreinte d'une vignette (tableau numpy) : mêmes pixels ⇒ même clé."""
        import hashlib
        return hashlib.blake2b(a.tobytes() + repr(a.shape).encode(), digest_size=16).digest()

    def _paddle(self, arr):
        """OCR PaddleOCR découpé en détection puis reconnaissance, la reconnaissance (≈90 % du temps,
        sur CPU) étant mise en cache par vignette de ligne. Même résultat que `PaddleOCR.ocr(arr, cls=False)`."""
        import copy
        from paddleocr.paddleocr import predict_system as ps
        ocr = self._omni.get_paddle_ocr()
        boxes, _ = ocr.text_detector(arr)
        if boxes is None or len(boxes) == 0:
            return []
        boxes = ps.sorted_boxes(boxes)
        crop = ps.get_rotate_crop_image if ocr.args.det_box_type == "quad" else ps.get_minarea_rect_crop
        crops = [crop(arr, copy.deepcopy(b)) for b in boxes]
        rec = self._cached(self._texts, [self._key(c) for c in crops],
                           lambda idx: ocr.text_recognizer([crops[i] for i in idx])[0])
        return [(b.tolist(), r) for b, r in zip(boxes, rec)]

    def _ocr(self, arr):
        """OCR de l'image (tableau numpy RGB) ; renvoie (textes, boîtes xyxy en pixels)."""
        if OCR_ENGINE == "paddleocr":
            result = [(coord, txt) for coord, (txt, score) in self._paddle(arr) if score > 0.9]
        else:
            result = [(coord, txt) for coord, txt, _ in self._omni.get_easyocr_reader().readtext(
                arr, paragraph=False, text_threshold=0.9)]
        return [t for _, t in result], [self._omni.get_xyxy(c) for c, _ in result]

    def _detect(self, image: Image.Image):
        """Boîtes YOLO des éléments d'interface, en ratio 0-1 de l'image (liste de [x1, y1, x2, y2])."""
        w, h = image.size
        xyxy, _, _ = self._omni.predict_yolo(model=self.yolo, image=image, box_threshold=self.box_threshold,
                                             imgsz=640, scale_img=False, iou_threshold=0.1)
        return (xyxy / self._torch.tensor([w, h, w, h], device=xyxy.device)).tolist()

    def _describe_icons(self, arr, boxes: list) -> list[str]:
        """Descriptions Florence-2 des icônes `boxes` (ratio 0-1) ; seules les vignettes jamais vues
        passent par le modèle, les autres viennent du cache."""
        import cv2
        h, w = arr.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            crop = arr[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            crops.append(cv2.resize(crop, (64, 64)) if crop.size else np.zeros((64, 64, 3), np.uint8))

        return self._cached(self._captions, [self._key(c) for c in crops], lambda idx: self._gpu_pool.submit(
            self._caption_batch, [crops[i] for i in idx]).result())

    # Tailles de lot Florence-2 : CUDA paie 0,6-1 s la première fois qu'il voit une nouvelle taille de
    # lot. Les lots sont complétés jusqu'à l'une de ces tailles, toutes chauffées par `warmup`.
    _CAPTION_BUCKETS = (8, 16, 32, 64)

    def _caption_batch(self, crops: list) -> list[str]:
        """Florence-2 sur des vignettes 64×64 (sans cache), par lots de 64. À appeler dans `_gpu_pool`."""
        with timed(f"Florence-2 : lot de {len(crops)} vignettes"):
            return self._caption_batch_run(crops)

    def _caption_batch_run(self, crops: list) -> list[str]:
        model, processor = self.caption["model"], self.caption["processor"]
        images = [Image.fromarray(c) for c in crops]
        texts = []
        with self._torch.inference_mode():
            for i in range(0, len(images), 64):
                batch = images[i:i + 64]
                n = len(batch)
                size = next(s for s in self._CAPTION_BUCKETS if s >= n)
                batch = batch + [batch[0]] * (size - n)          # complément, résultats ignorés
                if model.device.type == "cuda":
                    inputs = processor(images=batch, text=["<CAPTION>"] * len(batch), return_tensors="pt",
                                       do_resize=False).to(device=model.device, dtype=self._torch.float16)
                else:
                    inputs = processor(images=batch, text=["<CAPTION>"] * len(batch),
                                       return_tensors="pt").to(device=model.device)
                ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                     max_new_tokens=20, num_beams=1, do_sample=False)
                texts += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)][:n]
        return texts

    def warmup(self):
        """Premier passage à vide de chaque modèle (init CUDA/cuDNN, compilation des kernels), sinon
        payé par la première vraie analyse (plusieurs secondes)."""
        with timed("OmniParser : warmup total"):
            self._warmup()

    def _warmup(self):
        # Une image avec du texte et un « bouton » : PaddleOCR renvoie None sur une image vide
        warm = Image.new("RGB", (1280, 800), "white")
        draw = ImageDraw.Draw(warm)
        draw.text((40, 40), "Échauffement OmniParser", fill="black")
        draw.rounded_rectangle((40, 100, 200, 140), radius=8, fill=(30, 110, 230))
        with timed("OmniParser : warmup parse (OCR+YOLO)"):
            self.parse_elements(warm)
        # Florence, dans son thread, pour chaque taille de lot possible
        rng = np.random.default_rng(0)
        for size in self._CAPTION_BUCKETS:
            with timed(f"OmniParser : warmup Florence lot {size}"):
                self._gpu_pool.submit(self._caption_batch, [rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                                                            for _ in range(size)]).result()
        self._texts.clear()
        self._captions.clear()

    def parse_elements(self, image: Image.Image) -> list[dict]:
        """Analyse une capture d'écran : OCR + YOLO (en parallèle) puis description des icônes.

        Renvoie la liste brute OmniParser : dicts avec `bbox` en ratio 0-1 (x1, y1, x2, y2),
        `type` ("text" ou "icon"), `content`, `interactivity`, `source`.
        """
        image = image.convert("RGB")
        w, h = image.size
        arr = np.asarray(image)
        t0 = time.perf_counter()
        yolo = self._gpu_pool.submit(_timed_call, "parse : YOLO", self._detect, image)
        with timed("parse : OCR"):
            text, ocr_bbox = self._ocr(arr)
        t_ocr = time.perf_counter()
        icons = yolo.result()
        t_yolo_wait = time.perf_counter() - t_ocr

        area = lambda b: int(b[2] * w) - int(b[0] * w) > 0 and int(b[3] * h) - int(b[1] * h) > 0
        ocr_elems = [{"type": "text", "bbox": [b[0] / w, b[1] / h, b[2] / w, b[3] / h], "interactivity": False,
                      "content": t, "source": "box_ocr_content_ocr"} for b, t in zip(ocr_bbox, text)]
        ocr_elems = [e for e in ocr_elems if area(e["bbox"])]
        icon_elems = [{"type": "icon", "bbox": b, "interactivity": True, "content": None} for b in icons if area(b)]
        parsed = self._omni.remove_overlap_new(boxes=icon_elems, iou_threshold=self.iou_threshold,
                                               ocr_bbox=ocr_elems)
        # sans texte OCR, OmniParser renvoie les boîtes d'icônes nues (listes) au lieu de dicts
        parsed = [p if isinstance(p, dict) else {"type": "icon", "bbox": p, "interactivity": True,
                                                 "content": None, "source": "box_yolo_content_yolo"}
                  for p in parsed]
        parsed.sort(key=lambda e: e["content"] is None)       # icônes sans texte à la fin, comme OmniParser
        todo = [e for e in parsed if e["content"] is None]
        with timed(f"parse : description de {len(todo)} icônes (Florence-2, cache {len(self._captions)})"):
            captions = self._describe_icons(arr, [e["bbox"] for e in todo])
        for e, caption in zip(todo, captions):
            e["content"] = caption
        tlog(f"parse_elements : {len(parsed)} éléments en {time.perf_counter() - t0:.2f}s "
             f"(attente YOLO après OCR {t_yolo_wait:.2f}s)", 2)
        return parsed

    def parse(self, image: Image.Image):
        """Comme `parse_elements`, mais renvoie aussi l'image annotée par OmniParser (numéros des boîtes).

        Renvoie un tuple (image annotée, liste brute OmniParser). Le dessin coûte ~50-80 ms :
        `BrowserAgent` utilise `parse_elements` et dessine sa propre annotation.
        """
        parsed = self.parse_elements(image)
        image = image.convert("RGB")
        r = max(image.size) / 3200
        cfg = {"text_scale": 0.8 * r, "text_thickness": max(int(2 * r), 1),
               "text_padding": max(int(3 * r), 1), "thickness": max(int(3 * r), 1)}
        boxes = self._torch.tensor([e["bbox"] for e in parsed]).reshape(-1, 4)
        from torchvision.ops import box_convert
        frame, _ = self._omni.annotate(image_source=np.asarray(image), phrases=list(range(len(parsed))),
                                       boxes=box_convert(boxes, in_fmt="xyxy", out_fmt="cxcywh"),
                                       logits=None, **cfg)
        return Image.fromarray(frame), parsed


# --------------------------------------------------------------------------- défilement (JS)
# Trouve la zone qui défile : la fenêtre, ou à défaut le plus grand conteneur scrollable
# (beaucoup d'apps, dont Instagram, défilent dans un conteneur interne et non dans la fenêtre).
_JS_FIND_SCROLLER = """() => {
  document.querySelectorAll('[data-ba-scroller]').forEach(e => e.removeAttribute('data-ba-scroller'));
  const de = document.scrollingElement || document.documentElement;
  if (de.scrollHeight - de.clientHeight > 4) {
    const t = de.scrollTop;
    de.scrollTo({top: t + 1000000, behavior: 'instant'});
    const moved = de.scrollTop !== t;
    de.scrollTo({top: t, behavior: 'instant'});
    if (moved) return 'window';
  }
  let best = null, bestArea = 0;
  for (const e of document.querySelectorAll('*')) {
    if (e.scrollHeight - e.clientHeight <= 4) continue;
    const oy = getComputedStyle(e).overflowY;
    if (oy !== 'auto' && oy !== 'scroll' && oy !== 'overlay') continue;
    if (e.clientHeight < innerHeight * 0.4 || e.clientWidth < innerWidth * 0.4) continue;
    const area = e.clientWidth * e.clientHeight;
    if (area > bestArea) { best = e; bestArea = area; }
  }
  if (best) { best.setAttribute('data-ba-scroller', ''); return 'element'; }
  return 'none';
}"""
# [ms depuis la dernière modification du DOM, une image visible encore en chargement, readyState]
# L'observateur est posé au premier appel dans chaque document, depuis le monde JS isolé de
# Patchright : aucun script injecté ni variable visible par la page (les changements du seul
# attribut `style`, typiques des animations JS, sont ignorés)
_JS_PAGE_STATE = """() => {
  if (window.__baLastMut === undefined) {
    window.__baLastMut = performance.now();
    new MutationObserver(recs => {
      if (recs.some(r => r.type !== 'attributes' || r.attributeName !== 'style'))
        window.__baLastMut = performance.now();
    }).observe(document, {subtree: true, childList: true, attributes: true, characterData: true});
  }
  const pendingImg = Array.from(document.images).some(i => {
    if (i.complete) return false;
    const r = i.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight;
  });
  return [performance.now() - window.__baLastMut, pendingImg, document.readyState];
}"""
# Types de requêtes qui retardent la stabilité (les images sont suivies côté page, seulement si visibles)
_TRACKED_REQUESTS = {"document", "xhr", "fetch", "script", "stylesheet", "font"}
# Une requête en cours depuis plus longtemps (long-polling, streaming, analytics) n'est plus attendue
_LONG_REQUEST_S = 1.0

# Vrai si une fenêtre modale visible (bannière cookies, popup...) couvre une partie notable de l'écran
_JS_HAS_MODAL = """() => {
  for (const e of document.querySelectorAll('[role=dialog],[role=alertdialog],[aria-modal=true],dialog[open]')) {
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    if (s.display === 'none' || s.visibility === 'hidden' || +s.opacity === 0) continue;
    const w = Math.min(r.right, innerWidth) - Math.max(r.left, 0);
    const h = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
    if (w > 0 && h > 0 && w * h > innerWidth * innerHeight * 0.1) return true;
  }
  return false;
}"""
# [scrollTop, scrollHeight, haut visible, bas visible] de la zone qui défile (coordonnées viewport)
_JS_SCROLL_INFO = """() => {
  const s = document.querySelector('[data-ba-scroller]');
  if (s) { const r = s.getBoundingClientRect();
           return [s.scrollTop, s.scrollHeight, Math.max(r.top, 0), Math.min(r.bottom, innerHeight)]; }
  const de = document.scrollingElement || document.documentElement;
  return [de.scrollTop, de.scrollHeight, 0, innerHeight];
}"""
_JS_SCROLL_SET = """(y) => {
  const s = document.querySelector('[data-ba-scroller]') || document.scrollingElement || document.documentElement;
  s.scrollTo({top: y, behavior: 'instant'});
  return s.scrollTop;
}"""
# Empreinte bon marché de ce qui est affiché : URL, défilement, nombre de nœuds, texte visible
# (innerText ignore le contenu masqué) et valeurs des champs de saisie
_JS_FINGERPRINT = """() => {
  const s = document.querySelector('[data-ba-scroller]') || document.scrollingElement || document.documentElement;
  let t = document.body ? document.body.innerText : '';
  for (const e of document.querySelectorAll('input,textarea,select')) t += '\\u0001' + (e.value || '');
  let h = 0;
  for (let i = 0; i < t.length; i++) h = (Math.imul(h, 31) + t.charCodeAt(i)) | 0;
  return [location.href, Math.round(s.scrollTop), document.getElementsByTagName('*').length,
          t.length, h, innerWidth, innerHeight];
}"""
# Ancres DOM : relie chaque box détectée au nœud qu'elle recouvre, pour relire sa position au
# moment d'agir (insensible au défilement et aux petits décalages de mise en page).
# arg = {groups: [[scrollTop | null, [[clé, x, y, largeur box, hauteur box], ...]], ...], start}
# (x, y) : centre de la box dans le viewport quand la zone qui défile est à scrollTop.
# Remplace les ancres précédentes ; renvoie la liste des clés ancrées.
_JS_ANCHOR_TAG = """({groups, start}) => {
  const norm = t => (t || '').replace(/\\s+/g, ' ').trim();
  const A = window.__baAnchors = new Map();
  const s = document.querySelector('[data-ba-scroller]') || document.scrollingElement || document.documentElement;
  const SKIP = new Set(['HTML', 'BODY', 'IFRAME', 'FRAME', 'CANVAS', 'EMBED', 'OBJECT', 'VIDEO']);
  const FORM = 'input,textarea,select,[contenteditable=""],[contenteditable="true"]';
  const big = innerWidth * innerHeight / 8;
  const done = [];
  for (const [off, items] of groups) {
    if (off !== null && Math.round(s.scrollTop) !== off) s.scrollTo({top: off, behavior: 'instant'});
    for (const [key, x, y, w, h] of items) {
      let el = document.elementFromPoint(x, y);
      while (el && el.shadowRoot) {                       // descendre dans les shadow DOM
        const inner = el.shadowRoot.elementFromPoint(x, y);
        if (!inner || inner === el) break;
        el = inner;
      }
      if (el instanceof SVGElement && !(el instanceof SVGSVGElement)) el = el.closest('svg') || el;
      if (!el || SKIP.has(el.tagName)) continue;          // iframe, canvas... : coordonnées seules
      const r = el.getBoundingClientRect();
      // conteneur géant (fond dessiné en CSS...) : sa position ne dit rien de la box
      if (r.width * r.height > Math.max(40 * w * h, big) && !el.closest(FORM)) continue;
      const text = norm(el.textContent);
      A.set(key, {el, dx: x - r.left, dy: y - r.top, tag: el.tagName, text: text.length <= 200 ? text : ''});
      done.push(key);
    }
  }
  if (start !== null) s.scrollTo({top: start, behavior: 'instant'});
  return done;
}"""
# Point à viser pour l'ancre `key` : [x, y, a défilé, recouvert] dans le viewport, ou null si le
# nœud a disparu sans remplaçant unique (même balise, même texte). Fait défiler si le point est caché.
_JS_ANCHOR_POINT = """(key) => {
  const norm = t => (t || '').replace(/\\s+/g, ' ').trim();
  const a = window.__baAnchors && window.__baAnchors.get(key);
  if (!a) return null;
  if (!a.el.isConnected) {                              // nœud recréé par le framework : on le retrouve
    if (!a.text) return null;
    const c = Array.from(document.getElementsByTagName(a.tag))
      .filter(e => e.getClientRects().length && norm(e.textContent) === a.text);
    if (c.length !== 1) return null;
    a.el = c[0];
  }
  const el = a.el;
  const point = () => {
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) return null;
    return [Math.min(Math.max(r.left + a.dx, r.left + 1), r.right - 1),
            Math.min(Math.max(r.top + a.dy, r.top + 1), r.bottom - 1)];
  };
  let p = point();
  if (!p) return null;
  const s = document.querySelector('[data-ba-scroller]');
  const area = () => {
    if (!s) return [0, innerHeight];
    const r = s.getBoundingClientRect();
    return [Math.max(r.top, 0), Math.min(r.bottom, innerHeight)];
  };
  let [top, bottom] = area(), scrolled = false;
  const hidden = () => p[1] < top + 10 || p[1] > bottom - 10 || p[0] < 0 || p[0] > innerWidth;
  if (hidden()) {
    el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
    p = point(); [top, bottom] = area(); scrolled = true;
    if (p && hidden()) {                                // élément plus haut que l'écran : on centre le point
      const d = p[1] - (top + bottom) / 2;
      (s && s.contains(el) ? s : document.scrollingElement || document.documentElement)
        .scrollBy({top: d, behavior: 'instant'});
      p = point();
    }
    if (!p) return null;
  }
  let hit = document.elementFromPoint(p[0], p[1]);
  while (hit && hit.shadowRoot) {
    const inner = hit.shadowRoot.elementFromPoint(p[0], p[1]);
    if (!inner || inner === hit) break;
    hit = inner;
  }
  let n = hit, mine = false;                            // le point tombe-t-il sur l'élément (ou un descendant) ?
  while (n) { if (n === el) { mine = true; break; } n = n.parentNode || n.host; }
  if (!mine && hit) mine = hit.contains(el);            // ancêtre transparent aux clics : le clic l'atteint
  return [p[0], p[1], scrolled, !mine];
}"""


# --------------------------------------------------------------------------- annotation de l'image
# couleur selon (est une icône, est cliquable)
_COLORS = {(False, False): (0, 110, 230),    # texte
           (False, True): (0, 150, 70),      # texte cliquable
           (True, True): (230, 80, 0),       # icône cliquable
           (True, False): (140, 60, 190)}    # icône non cliquable
_LEGEND = {(False, False): "text", (False, True): "text clic",
           (True, True): "icon clic", (True, False): "icon"}


def _font(size: int):
    """Police TrueType avec accents (DejaVu/Noto/Liberation), à défaut celle de Pillow."""
    for path in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                 "/usr/share/fonts/liberation/LiberationSans-Regular.ttf", "DejaVuSans.ttf", "arial.ttf"):
        with contextlib.suppress(OSError):
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _iou(a: tuple, b: tuple) -> float:
    """Intersection sur union de deux boîtes (x1, y1, x2, y2)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area = lambda r: max(r[2] - r[0], 1) * max(r[3] - r[1], 1)
    return inter / (area(a) + area(b) - inter)


def _near(a: tuple, b: tuple, tol: int = 4) -> bool:
    """Vrai si deux boîtes coïncident à `tol` pixels près."""
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# --------------------------------------------------------------------------- recherche floue
def _norm(s: str) -> str:
    """Minuscules, sans accents, espaces normalisés (pour comparer deux textes)."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.split())


def _similarity(query: str, content: str) -> float:
    """Score de ressemblance entre 0 et 1 entre une requête et le contenu d'un élément."""
    q, c = _norm(query), _norm(content)
    if not q or not c:
        return 0.0
    if q in c:
        return 1.0
    whole = difflib.SequenceMatcher(None, q, c).ratio()
    q_words, c_words = q.split(), c.split()
    per_word = sum(
        max(difflib.SequenceMatcher(None, w, x).ratio() for x in c_words) for w in q_words
    ) / len(q_words)
    return max(whole, per_word)


# --------------------------------------------------------------------------- navigateur
def _load_parser_warm() -> ScreenParser:
    """Charge OmniParser puis fait un premier passage à vide : le premier passage réel est sinon
    plusieurs secondes plus lent (initialisation CUDA/cuDNN, compilation des kernels)."""
    with timed("OmniParser : chargement complet (modèles + warmup)"):
        parser = ScreenParser()
        parser.warmup()
    return parser


# Navigateurs Chromium reconnus (nom de l'exécutable sans extension, en minuscules)
_CHROMIUM_EXES = {"chrome", "msedge", "brave", "brave-browser", "chromium", "chromium-browser",
                  "google-chrome", "google-chrome-stable", "microsoft-edge", "vivaldi", "thorium"}


def _default_browser_exe() -> str | None:
    """Exécutable du navigateur par défaut de l'utilisateur (Windows : registre ; Linux : xdg)."""
    try:
        if sys.platform == "win32":
            import shlex
            import winreg
            assoc = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, assoc) as k:
                prog_id = winreg.QueryValueEx(k, "ProgId")[0]
            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"{prog_id}\shell\open\command") as k:
                cmd = winreg.QueryValueEx(k, "")[0]
            return shlex.split(cmd, posix=False)[0].strip('"')
        if sys.platform.startswith("linux"):
            import shutil
            import subprocess
            desktop = subprocess.run(["xdg-settings", "get", "default-web-browser"],
                                     capture_output=True, text=True, timeout=5).stdout.strip()
            return shutil.which(desktop.removesuffix(".desktop")) if desktop else None
    except Exception:
        return None
    return None


def _chromium_candidates() -> list[str]:
    """Emplacements habituels des navigateurs Chromium, par ordre de préférence."""
    if sys.platform == "win32":
        bases = [os.environ.get(v) for v in ("LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)")]
        rel = [r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe",
               r"BraveSoftware\Brave-Browser\Application\brave.exe", r"Chromium\Application\chrome.exe",
               r"Vivaldi\Application\vivaldi.exe"]
        return [str(Path(b) / r) for r in rel for b in bases if b]
    if sys.platform == "darwin":
        apps = ["Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium", "Vivaldi"]
        return [f"/Applications/{a}.app/Contents/MacOS/{a}" for a in apps]
    import shutil
    names = ["google-chrome", "google-chrome-stable", "microsoft-edge", "brave-browser", "brave",
             "chromium", "chromium-browser", "vivaldi"]
    return [p for p in (shutil.which(n) for n in names) if p]


def find_chromium() -> str | None:
    """Navigateur Chromium de l'utilisateur : BROWSER_PATH, sinon le navigateur par défaut s'il est
    basé sur Chromium, sinon le premier Chrome/Edge/Brave/Chromium/Vivaldi installé.
    None = aucun trouvé (Patchright utilisera alors son propre Chromium, s'il est installé)."""
    explicit = os.environ.get("BROWSER_PATH", "").strip().strip('"')
    if explicit:
        if not Path(explicit).is_file():
            raise FileNotFoundError(f"BROWSER_PATH introuvable : {explicit}")
        return explicit
    default = _default_browser_exe()
    if default and Path(default).is_file() and Path(default).stem.lower() in _CHROMIUM_EXES:
        return default
    return next((p for p in _chromium_candidates() if Path(p).is_file()), None)


# Dossier de données habituel de chaque navigateur Chromium : (noms d'exécutable, Windows, macOS, Linux)
_USER_DATA = [
    ({"brave", "brave-browser"}, r"BraveSoftware\Brave-Browser\User Data",
     "BraveSoftware/Brave-Browser", "BraveSoftware/Brave-Browser"),
    ({"chrome", "google-chrome", "google-chrome-stable"}, r"Google\Chrome\User Data",
     "Google/Chrome", "google-chrome"),
    ({"msedge", "microsoft-edge"}, r"Microsoft\Edge\User Data", "Microsoft Edge", "microsoft-edge"),
    ({"chromium", "chromium-browser"}, r"Chromium\User Data", "Chromium", "chromium"),
    ({"vivaldi"}, r"Vivaldi\User Data", "Vivaldi", "vivaldi"),
]


def _user_data_dir(entry) -> Path:
    """Dossier de données d'une ligne de `_USER_DATA` pour le système courant."""
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", "")) / entry[1]
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support" / entry[2]
    return Path.home() / ".config" / entry[3]


def real_profile_root(profile: str | Path | None, exe: str | None) -> Path | None:
    r"""Dossier de données habituel du navigateur si `profile` le désigne, sinon None.

    `profile` = "default" : celui du navigateur `exe` ; un chemin : le dossier de données habituel
    qui le contient (`…\User Data` ou un de ses profils, ex. `…\User Data\Default`).
    """
    if not profile:
        return None
    if str(profile).strip().lower() == "default":
        stem = Path(exe).stem.lower() if exe else ""
        entry = next((e for e in _USER_DATA if stem in e[0]), None)
        if entry is None:
            raise ValueError(f"BROWSER_PROFILE=default : dossier de données inconnu pour {exe!r}")
        return _user_data_dir(entry)
    p = Path(profile).expanduser().resolve()
    for entry in _USER_DATA:
        root = _user_data_dir(entry)
        if p == root.resolve() or root.resolve() in p.parents:
            return root
    return None


def _port_open(port: int) -> bool:
    """Vrai si un serveur écoute sur 127.0.0.1:`port`."""
    import socket
    with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=0.5):
        return True
    return False


def _devtools_endpoint(root: Path) -> str | None:
    """Adresse WebSocket du débogage à distance du navigateur ouvert sur `root`, ou None.

    Activé depuis la page `<navigateur>://inspect/#remote-debugging`, le navigateur écrit le
    port et le chemin du point d'accès dans `<root>/DevToolsActivePort`.
    """
    with contextlib.suppress(OSError, ValueError, IndexError):
        port, path = (root / "DevToolsActivePort").read_text().split()[:2]
        if _port_open(int(port)):
            return f"ws://127.0.0.1:{int(port)}{path}"
    return None


def _browser_running(exe: str) -> bool:
    """Vrai si un processus de l'exécutable `exe` tourne."""
    import subprocess
    name = Path(exe).name
    with contextlib.suppress(Exception):
        if sys.platform == "win32":
            out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH"],
                                 capture_output=True, text=True, timeout=10).stdout
            return name.lower() in out.lower()
        return subprocess.run(["pgrep", "-f", exe], capture_output=True, timeout=10).returncode == 0
    return False


def _camoufox_real_executable() -> str | None:
    """Chemin réel (junctions/liens résolus) de camoufox.exe, ou None s'il est introuvable.

    Sous Windows, lancer camoufox.exe via une junction (ex. `%LOCALAPPDATA%\\camoufox` redirigé
    hors d'AppData) fait échouer le chargement SxS : « Assembly dépendant mozglue introuvable ».
    Le lancer par son chemin réel évite l'erreur.
    """
    try:
        from camoufox.pkgman import launch_path
        return os.path.realpath(launch_path())
    except Exception:
        return None


class BrowserAgent:
    """Pilote un navigateur (Chromium de l'utilisateur ou Camoufox) : observe l'écran et agit par
    numéro d'élément ou coordonnées.

    Utilisable comme gestionnaire de contexte (`with BrowserAgent() as agent:`).
    """

    def __init__(self, headless: bool = False, window: tuple = (1280, 800), humanize: bool = True,
                 locale: str = "fr-FR", parser: ScreenParser | None = None,
                 log_dir: str | Path | None = ROOT / "out/agent", browser: str = BROWSER,
                 executable_path: str | None = None, profile_dir: str | Path | None = BROWSER_PROFILE,
                 cdp_url: str | None = BROWSER_CDP_URL or None):
        """Prépare l'agent sans lancer le navigateur (voir `start`).

        headless : navigateur sans fenêtre visible (ignoré avec `cdp_url`).
        window : taille fixe (largeur, hauteur) du viewport en pixels.
        humanize : mouvements de souris/frappe réalistes (Camoufox seulement).
        locale : langue du navigateur.
        parser : instance de `ScreenParser` à réutiliser ; sinon créée à la première observation.
        log_dir : dossier où sauvegarder une capture annotée par étape ; None désactive le log.
        browser : "chromium" (navigateur Chromium installé : Chrome, Edge, Brave...) ou "camoufox".
        executable_path : exécutable Chromium ; None = `find_chromium()` (navigateur par défaut).
        profile_dir : profil persistant du Chromium (cookies, connexions) ; None = profil
          temporaire. "default" (ou le chemin du profil habituel, ex. `…/Brave-Browser/User Data`)
          = profil habituel : l'agent se branche sur le navigateur de l'utilisateur (lancé s'il
          est fermé), où le débogage à distance doit être activé (brave://inspect/#remote-debugging).
        cdp_url : se brancher sur un Chromium déjà ouvert (lancé avec --remote-debugging-port)
          au lieu d'en lancer un ; l'agent y ouvre son propre onglet.
        """
        if browser not in ("chromium", "camoufox"):
            raise ValueError(f"browser={browser!r} inconnu : 'chromium' ou 'camoufox'")
        self.kind = browser
        self.executable_path, self.profile_dir, self.cdp_url = executable_path, profile_dir, cdp_url
        self.opts = dict(headless=headless, window=window, humanize=humanize, locale=locale)
        self._parser = parser
        self.log_dir = Path(log_dir) if log_dir else None
        self.elements: list[Element] = []
        self.step = 0
        self.page_height = 0
        self.truncated = False
        self.modal = False
        self.full_page = False
        # (full_page, empreinte de la page) de la dernière observation ; None = à refaire
        self._obs_key: tuple | None = None
        self._cm = self.browser = self._page = None
        self._pw = self.context = None
        self._attached = False                         # branché sur un navigateur déjà ouvert
        # un seul worker : les modèles GPU ne sont pas appelés en parallèle, seulement en
        # recouvrement avec le défilement/les captures du thread principal
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omniparser")
        self._parser_future = None

    # ---- cycle de vie
    def start(self):
        """Lance le navigateur, ouvre une page au viewport fixe et crée le dossier de logs. Renvoie `self`."""
        # Charge OmniParser en parallèle du lancement du navigateur (les deux sont indépendants)
        if self._parser is None and self._parser_future is None:
            self._parser_future = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omniparser-load").submit(_load_parser_warm)
        # Viewport fixe : sinon un WM en tuiles (Wayland) peut réduire la fenêtre et donc la page
        w, h = self.opts["window"]
        try:
            with timed(f"navigateur : lancement ({self.kind})"):
                if self.kind == "camoufox":
                    self._start_camoufox(w, h)
                else:
                    self._start_chromium(w, h)
        except BaseException:
            self.close()
            raise
        self._watch_activity(self._page)
        self._new_tabs: list = []
        if self.context is not None:
            self.context.on("page", lambda pg: self._new_tabs.append(pg))
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            for f in self.log_dir.glob("step_*.png"):      # nouvelle session : on repart d'un dossier vide
                with contextlib.suppress(OSError):
                    f.unlink()
        return self

    def _start_camoufox(self, w: int, h: int):
        """Lance Camoufox (Firefox furtif) et ouvre une page."""
        from camoufox.sync_api import Camoufox
        opts = dict(self.opts)
        exe = _camoufox_real_executable()
        if exe and "executable_path" not in opts:
            opts["executable_path"] = exe
        self._cm = Camoufox(**opts)
        self.browser = self._cm.__enter__()
        self.context = self.browser.contexts[0] if self.browser.contexts else None
        self._page = self.browser.new_page(viewport={"width": w, "height": h})

    def _start_chromium(self, w: int, h: int):
        """Lance le Chromium de l'utilisateur via Patchright (ou s'y branche par CDP) et ouvre une page."""
        from patchright.sync_api import sync_playwright
        exe = self.executable_path or find_chromium()
        endpoint = self.cdp_url
        root = None if endpoint else real_profile_root(self.profile_dir, exe)
        if root:
            # Profil habituel : il ne s'ouvre que dans un seul processus (un second lancement est
            # transmis à la fenêtre déjà ouverte), donc on se branche sur le navigateur de l'utilisateur
            endpoint = self._user_browser_endpoint(exe, root)
        self._pw = sync_playwright().start()
        if endpoint:
            # délai large : le navigateur demande d'autoriser la connexion (bouton « Autoriser »)
            self.browser = self._pw.chromium.connect_over_cdp(endpoint, timeout=120_000)
            self._attached = True
            self.context = self.browser.contexts[0] if self.browser.contexts else self.browser.new_context()
            self._page = self.context.new_page()
            self._page.set_viewport_size({"width": w, "height": h})
            print(f"[browser] branché sur {'le profil ' + str(root) if root else endpoint}")
            return
        locale = self.opts["locale"]
        # les drapeaux anti-détection (AutomationControlled, enable-automation...) sont gérés par Patchright
        args = [
            f"--lang={locale}",
            f"--window-size={w + 16},{h + 140}",      # fenêtre ajustée au viewport (+ barres)
            "--no-first-run", "--no-default-browser-check", "--hide-crash-restore-bubble",
        ]
        opts = dict(executable_path=exe, headless=self.opts["headless"], locale=locale,
                    viewport={"width": w, "height": h}, args=args,
                    accept_downloads=True)
        if self.profile_dir:
            Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
            self.context = self._pw.chromium.launch_persistent_context(str(self.profile_dir), **opts)
        else:
            self.browser = self._pw.chromium.launch(
                **{k: v for k, v in opts.items() if k in ("executable_path", "headless", "args")})
            self.context = self.browser.new_context(
                locale=locale, viewport={"width": w, "height": h}, accept_downloads=True)
        # le contexte persistant ouvre déjà un onglet vide : on le réutilise
        if not self.context.pages:
            time.sleep(0.5)
        self._page = self.context.pages[0] if self.context.pages else self.context.new_page()
        with timed("navigateur : fermeture des onglets parasites"):
            self._close_extra_tabs()
        print(f"[browser] {exe or 'Chromium de Patchright'} (profil : {self.profile_dir or 'temporaire'})")

    def _follow_tabs(self) -> None:
        """Suit le dernier onglet ouvert (clic sur un lien target=_blank, window.open) et revient à
        l'onglet précédent quand l'onglet courant se ferme tout seul (popup de connexion, etc.)."""
        if self.context is None or self._page is None:
            return
        tabs, self._new_tabs[:] = [t for t in self._new_tabs if not t.is_closed()], []
        target = tabs[-1] if tabs else None
        if target is None and self._page.is_closed():
            alive = [p for p in self.context.pages if not p.is_closed()]
            target = alive[-1] if alive else None
        if target is None or target is self._page:
            return
        print(f"[onglet] bascule vers {target.url or 'nouvel onglet'}")
        self._page = target
        with contextlib.suppress(Exception):
            target.wait_for_load_state("domcontentloaded", timeout=8000)
        with contextlib.suppress(Exception):
            target.bring_to_front()
        self._watch_activity(target)
        self.invalidate()

    def _close_extra_tabs(self, settle_s: float = 1.5):
        """Ferme les onglets ouverts au démarrage (restauration de session, Rewards, accueil de Brave...)."""
        deadline = time.monotonic() + settle_s
        while True:
            for pg in list(self.context.pages):
                if pg is not self._page:
                    with contextlib.suppress(Exception):
                        pg.close()
            if time.monotonic() >= deadline:
                return
            time.sleep(0.3)

    @staticmethod
    def _user_browser_endpoint(exe: str | None, root: Path, wait_s: float = 30.0) -> str:
        """Point d'accès du navigateur de l'utilisateur ouvert sur son profil habituel `root` ;
        lance le navigateur normalement s'il est fermé. Le débogage à distance doit y être activé."""
        endpoint = _devtools_endpoint(root)
        if endpoint:
            return endpoint
        stem = Path(exe).stem.lower() if exe else ""
        scheme = "brave" if "brave" in stem else "edge" if "edge" in stem else "chrome"
        how = (f"Active le débogage à distance dans le navigateur : ouvre {scheme}://inspect/#remote-debugging, "
               f"autorise le débogage, puis relance l'action et clique « Autoriser » dans le navigateur.")
        if not exe:
            raise RuntimeError(f"Navigateur introuvable pour le profil {root} : définir BROWSER_PATH")
        if not _browser_running(exe):
            import subprocess
            print(f"[browser] lancement de {exe} sur le profil habituel")
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen([exe], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                time.sleep(0.5)
                endpoint = _devtools_endpoint(root)
                if endpoint:
                    return endpoint
        raise RuntimeError(f"Débogage à distance inactif sur le profil {root}. {how}")

    def close(self):
        """Ferme le navigateur et libère les ressources. Sans danger à appeler plusieurs fois.

        Branché sur un navigateur déjà ouvert, ne ferme que l'onglet de l'agent."""
        with contextlib.suppress(Exception):
            if self._cm:
                self._cm.__exit__(None, None, None)
            elif self._attached:
                if self._page:
                    self._page.close()
            elif self.context and not self.browser:     # contexte persistant
                self.context.close()
            elif self.browser:
                self.browser.close()
        with contextlib.suppress(Exception):
            if self._pw:
                self._pw.stop()
        self._cm = self.browser = self._page = self._pw = self.context = None
        self._attached = False

    def __enter__(self):
        """Démarre le navigateur (via `start`) et renvoie l'agent."""
        return self.start()

    def __exit__(self, *exc):
        """Ferme le navigateur (via `close`) à la sortie du bloc `with`."""
        self.close()

    @property
    def parser(self) -> ScreenParser:
        """Parseur OmniParser, chargé paresseusement à la première utilisation."""
        if self._parser is None:          # chargé une seule fois (préchargé par start() si possible)
            if self._parser_future is not None:
                with timed("OmniParser : attente du chargement en arrière-plan"):
                    self._parser = self._parser_future.result()
            else:
                self._parser = _load_parser_warm()
        return self._parser

    # ---- accès direct à la page (Patchright)
    @property
    def page(self):
        """Objet `Page` Patchright sous-jacent, pour les cas que les actions de haut niveau ne couvrent pas.

        Lève `RuntimeError` si le navigateur n'est pas lancé (appeler `start` ou utiliser `with`).
        """
        if self._page is None:
            raise RuntimeError("Navigateur non lancé : appelle start() ou utilise `with BrowserAgent()`")
        return self._page

    def evaluate(self, script: str, arg=None):
        """Exécute du JavaScript dans la page et renvoie son résultat (sérialisé en Python).

        Le script tourne dans un monde isolé : il voit le DOM, pas les variables JS de la page."""
        return self.page.evaluate(script, arg)

    def locator(self, selector: str):
        """Locator Patchright sur un sélecteur CSS, XPath ou texte (ex. `"text=Connexion"`, `"#login"`)."""
        return self.page.locator(selector)

    def html(self) -> str:
        """HTML complet de la page courante."""
        return self.page.content()

    def wait_for(self, selector: str, timeout_ms: int = 10000, state: str = "visible"):
        """Attend qu'un élément correspondant à `selector` atteigne `state` (visible, attached, hidden...)."""
        return self.page.wait_for_selector(selector, timeout=timeout_ms, state=state)

    # ---- perception
    def screenshot(self, path: str | Path | None = None) -> Image.Image:
        """Capture la page courante en image PIL ; l'enregistre dans `path` si fourni."""
        with timed("capture d'écran"):
            img = Image.open(io.BytesIO(self._page.screenshot()))
        if path:
            img.save(path)
        return img

    def observe(self, full_page: bool = False, **describe_opts) -> str:
        """Capture la page, détecte les éléments et renvoie une description texte pour l'IA.

        full_page : si False (défaut), analyse seulement l'écran visible. Si True, fait défiler
        la page de haut en bas et analyse chaque écran, pour voir aussi ce qui dépasse sous (ou
        au-dessus de) la zone visible (lent sur les longues pages).
        describe_opts : options transmises à `describe` (max_elements, offset, include_coords...).

        Les coordonnées des éléments sont celles de la page entière ; `click`, `hover` et
        `type_text` font défiler automatiquement jusqu'à l'élément. Remplace `self.elements`
        (les numéros [id] sont valides jusqu'à la prochaine observation), incrémente `self.step`,
        sauvegarde dans `log_dir` (si défini) `step_NNN.png` : la capture où chaque élément est
        surligné avec son id, son type et s'il est cliquable. L'image est aussi
        mémorisée dans `self.last_annotated`. La position de défilement initiale est restaurée.

        Console : une seule ligne, `[observe] step_NNN.png — N éléments en X.XXs`. La liste des
        éléments n'est pas affichée ; elle est dans la valeur renvoyée (pour l'IA).
        """
        t0 = time.perf_counter()
        caller = inspect.currentframe().f_back
        where = f"{Path(caller.f_code.co_filename).name}:{caller.f_lineno} ({caller.f_code.co_name})"
        self._follow_tabs()
        self._settle()
        self._follow_tabs()
        t_settled = time.perf_counter()
        annotated, self.elements = self._scan(full_page)
        self.full_page = full_page and not self.modal
        self._obs_key = (self.full_page, self.fingerprint())
        t_scanned = time.perf_counter()
        self.step += 1
        name = f"step_{self.step:03d}.png"
        if self.log_dir:
            # PNG peu compressé : 3-4× plus rapide à écrire qu'au niveau par défaut, fichier ~30 % plus gros
            annotated.save(self.log_dir / name, compress_level=1)
        self.last_annotated = annotated
        print(f"[observe] {name if self.log_dir else '(pas de log)'} — {len(self.elements)} éléments "
              f"en {time.perf_counter() - t0:.2f}s (attente page {t_settled - t0:.2f}s, "
              f"analyse {t_scanned - t_settled:.2f}s) ({where})")
        return self.describe(**describe_opts)

    def fingerprint(self) -> tuple:
        """Empreinte de l'état affiché (URL, défilement, DOM, texte visible, champs) ; pas de capture."""
        with timed("fingerprint", min_s=0.05):
            return tuple(self._evaluate_stable(_JS_FINGERPRINT))

    def unchanged(self, full_page: bool = False) -> bool:
        """Vrai si la dernière observation est encore valable : page stable et identique, et analyse
        au moins aussi complète que `full_page` (une analyse de toute la page vaut pour l'écran
        visible). Ne fait ni capture ni OCR ; les [id] connus restent alors valides."""
        if self._obs_key is None or (full_page and not self._obs_key[0]):
            return False
        self._settle()
        old, now = self._obs_key[1], self.fingerprint()
        if self._obs_key[0] and not self.truncated:
            # page entière analysée : un simple défilement ne change ni la liste ni les [id]
            # (coordonnées de la page entière + ancres DOM) ; on ignore donc scrollTop
            return old[:1] + old[2:] == now[:1] + now[2:]
        return old == now

    def invalidate(self):
        """Oublie l'empreinte de la dernière observation (la prochaine refera une analyse)."""
        self._obs_key = None

    def _evaluate_stable(self, script: str, arg=None, retries: int = 3):
        """`page.evaluate` qui survit à une navigation en cours (page rechargée ou redirigée).

        Patchright lève « Execution context was destroyed » si la page change pendant le script :
        on attend alors la fin du chargement de la nouvelle page et on relance le script.
        """
        for attempt in range(retries + 1):
            try:
                return self._page.evaluate(script, arg)
            except Exception as e:
                if "Execution context was destroyed" not in str(e) or attempt == retries:
                    raise
                print(f"[browser] navigation pendant l'analyse, nouvel essai ({attempt + 1}/{retries})")
                self._settle()

    def _scroll_info(self) -> tuple:
        """(scrollTop, hauteur totale, haut visible, bas visible) de la zone qui défile."""
        # le navigateur renvoie des flottants (scrollTop fractionnaire, DPI) : PIL et range() veulent des entiers
        return tuple(int(round(v)) for v in self._evaluate_stable(_JS_SCROLL_INFO))

    def _scroll_set(self, y: int) -> int:
        """Fait défiler la zone principale à `y` (clampé par le navigateur) ; renvoie la position réelle."""
        return int(self._evaluate_stable(_JS_SCROLL_SET, max(int(y), 0)))

    def _parse_tile(self, img: Image.Image, vw: int, vh: int):
        """Analyse une capture ; renvoie (None, liste de dicts avec `box` en pixels du viewport)."""
        parser = self.parser
        with timed("analyse d'un écran (parse_elements)"):
            parsed = parser.parse_elements(img)
        out = []
        for el in parsed:
            x1, y1, x2, y2 = el["bbox"]
            out.append({"box": (round(x1 * vw), round(y1 * vh), round(x2 * vw), round(y2 * vh)),
                        "type": el["type"], "content": str(el["content"] or ""),
                        "interactive": bool(el["interactivity"])})
        return None, out

    def _scan(self, full_page: bool):
        """Analyse la page (un écran ou toute la hauteur) ; renvoie (image annotée, éléments)."""
        vw, vh = self._viewport()
        with timed("_scan : détection du conteneur défilant"):
            self._evaluate_stable(_JS_FIND_SCROLLER)
        start, total, top, bottom = self._scroll_info()
        view_h = max(bottom - top, 1)
        self.page_height, self.truncated = max(total, vh), False
        # Fenêtre modale ouverte : elle reste fixe pendant le défilement (elle serait recollée à
        # chaque écran) et la page derrière n'est pas cliquable → on n'analyse que l'écran visible
        self.modal = bool(full_page and self._evaluate_stable(_JS_HAS_MODAL))

        if not full_page or self.modal or total - view_h <= 4:      # un seul écran suffit
            img = self.screenshot()
            _, parsed = self._parse_tile(img, vw, vh)
            elements = [Element(
                id=i, type=p["type"], content=p["content"], interactive=p["interactive"],
                bbox=(p["box"][0], p["box"][1] + start, p["box"][2], p["box"][3] + start),
                center=((p["box"][0] + p["box"][2]) // 2, (p["box"][1] + p["box"][3]) // 2 + start))
                for i, p in enumerate(parsed)]
            self._anchor([(None, [(e, p["box"]) for e, p in zip(elements, parsed)])])
            return self._stitch([(start, img, parsed)], elements, vw, origin=start), elements

        # Plusieurs écrans : on défile du haut vers le bas avec un recouvrement de 30 %.
        # L'analyse OmniParser (GPU) d'un écran tourne dans un thread pendant que le thread
        # principal (seul autorisé à piloter le navigateur) défile et capture l'écran suivant.
        step = max(int(view_h * 0.7), 1)
        shots, y = [], 0                              # (offset, capture, future des éléments parsés)
        try:
            while True:
                off = self._scroll_set(y)
                self._wait_paint(TILE_WAIT)           # laisse charger/peindre le contenu paresseux
                _, total, top, bottom = self._scroll_info()
                img = self.screenshot()
                shots.append((off, img, self._pool.submit(self._parse_tile, img, vw, vh)))
                if off + view_h >= total - 2:
                    break
                if len(shots) >= MAX_TILES:
                    self.truncated = True
                    break
                nxt = min(off + step, max(total - view_h, 0))
                if nxt <= off:
                    break
                y = nxt
        finally:
            self._scroll_set(start)
        tiles = [(off, img, fut.result()[1]) for off, img, fut in shots]
        self.page_height = max(total, vh)

        elements: list[Element] = []
        first = tiles[0][2]
        fixed_els: list[Element] = []
        src: dict[int, tuple] = {}                    # id(élément) -> (défilement de son écran, box viewport)
        last = len(tiles) - 1
        for idx, (off, _img, parsed) in enumerate(tiles):
            for p in parsed:
                x1, y1, x2, y2 = p["box"]
                outside = y2 <= top or y1 >= bottom   # hors de la zone qui défile (en-tête fixe...)
                if idx == 0 and outside:
                    el = Element(0, p["type"], p["content"], p["interactive"], p["box"],
                                 ((x1 + x2) // 2, (y1 + y2) // 2), fixed=True)
                    fixed_els.append(el)
                    src[id(el)] = (tiles[0][0], p["box"])
                    continue
                if idx > 0:
                    if outside:
                        continue
                    twin = next((q for q in first if q["content"] == p["content"]
                                 and _near(q["box"], p["box"])), None)
                    if twin is not None:              # même position à l'écran à deux défilements : élément collé
                        if not any(f.bbox == twin["box"] and f.content == twin["content"] for f in fixed_els):
                            el = Element(0, twin["type"], twin["content"], twin["interactive"],
                                         twin["box"], ((twin["box"][0] + twin["box"][2]) // 2,
                                                       (twin["box"][1] + twin["box"][3]) // 2), fixed=True)
                            fixed_els.append(el)
                            src[id(el)] = (tiles[0][0], twin["box"])
                        continue
                # éléments coupés par le bord d'un écran : l'écran voisin les montre en entier
                if (idx > 0 and y1 <= top + 2) or (idx < last and y2 >= bottom - 2):
                    continue
                box = (x1, y1 + off, x2, y2 + off)
                if any(_iou(box, e.bbox) > 0.4 or (
                        _norm(e.content) == _norm(p["content"]) and abs(e.center[1] - (box[1] + box[3]) // 2) < 15
                        and abs(e.center[0] - (box[0] + box[2]) // 2) < 15) for e in elements):
                    continue
                el = Element(0, p["type"], p["content"], p["interactive"], box,
                             ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2))
                elements.append(el)
                src[id(el)] = (off, p["box"])
        # un élément collé repéré à l'écran 0 ne doit pas aussi figurer comme élément normal
        fixed_boxes = [(f.content, f.bbox) for f in fixed_els]
        elements = [e for e in elements[:] if not any(
            c == e.content and _near(b, e.bbox, 4) for c, b in fixed_boxes)]
        elements.sort(key=lambda e: (e.center[1], e.center[0]))
        elements = fixed_els + elements
        for i, e in enumerate(elements):
            e.id = i
        groups: dict[int, list] = {}
        for e in elements:
            off, vbox = src[id(e)]
            groups.setdefault(off, []).append((e, vbox))
        self._anchor(sorted(groups.items()), start)
        return self._stitch(tiles, elements, vw), elements

    def _anchor(self, groups, start: int | None = None):
        """Ancre chaque élément au nœud DOM sous le centre de sa box (voir `_JS_ANCHOR_TAG`).

        groups : [(défilement de l'écran où la box a été vue | None = position actuelle,
                   [(Element, box dans le viewport), ...]), ...]. Les écrans sont revisités par un
        défilement instantané (sans capture) puis la position `start` est restaurée.
        Les éléments ancrés reçoivent `anchor` ; les autres gardent leurs seules coordonnées.
        """
        gen = self.step + 1                           # les ancres d'une observation périmée ne servent plus
        payload = [[off, [[f"{gen}:{e.id}", (b[0] + b[2]) / 2, (b[1] + b[3]) / 2,
                           max(b[2] - b[0], 1), max(b[3] - b[1], 1)] for e, b in items]]
                   for off, items in groups]
        try:
            done = set(self._evaluate_stable(_JS_ANCHOR_TAG, {"groups": payload, "start": start}))
        except Exception as exc:
            print(f"[observe] ancres DOM indisponibles ({exc}) : coordonnées seules")
            return
        for _off, items in groups:
            for e, _b in items:
                key = f"{gen}:{e.id}"
                if key in done:
                    e.anchor = key

    @staticmethod
    def _stitch(tiles, elements: list[Element], vw: int, origin: int = 0) -> Image.Image:
        """Assemble les captures en une image haute et y annote chaque élément.

        Chaque élément est surligné (couleur selon type et cliquable, voir `_COLORS` et la légende
        en haut à droite) avec une étiquette `id type clic` (+ la description pour les icônes ; le texte OCR
        n'est pas réécrit par-dessus le texte de la page).

        Les captures sont en pixels physiques (×devicePixelRatio, ex. 1536 px de large pour un
        viewport de 1280 avec un zoom écran de 120 %) alors que les décalages et les boîtes sont
        en pixels CSS : on ramène chaque capture à la taille CSS avant de la coller.
        origin : ordonnée (page) du haut de l'image, quand seul un écran défilé est montré.
        """
        tiles = [(off, img if img.width == vw else
                  img.resize((vw, round(img.height * vw / img.width)), Image.LANCZOS), p)
                 for off, img, p in tiles]
        height = int(max(off - origin + img.height for off, img, _ in tiles))
        canvas = Image.new("RGB", (vw, height))
        for off, img, _ in tiles:
            canvas.paste(img.convert("RGB"), (0, off - origin))
        font = _font(12)

        def box_of(e):
            if e.fixed:
                return e.bbox
            return (e.bbox[0], e.bbox[1] - origin, e.bbox[2], e.bbox[3] - origin)

        # 1) surlignage semi-transparent de toutes les zones capturées
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for e in elements:
            c = _COLORS[(e.type == "icon", e.interactive)]
            od.rectangle(box_of(e), fill=c + (60,), outline=c + (255,), width=2)
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")

        # 2) étiquettes : au-dessus de la boîte, sinon dessous, sinon dedans, en évitant les autres
        draw = ImageDraw.Draw(canvas)
        placed: list[tuple] = []
        lh = 15
        for e in elements:
            c = _COLORS[(e.type == "icon", e.interactive)]
            x1, y1, x2, y2 = box_of(e)
            content = " ".join(e.content.split())
            label = f"{e.id} {e.type}{' clic' if e.interactive else ''}"
            if e.type == "icon":                      # la description d'une icône n'est pas visible sur la page
                label += " · " + (content[:29] + "…" if len(content) > 30 else content)
            else:                                     # texte : pas réécrit par-dessus, seulement sa longueur
                label += f" · {len(content)} car."
            tw = int(draw.textlength(label, font=font)) + 6
            ax = max(0, min(x1, vw - tw))
            # à gauche de la boîte (dans la marge), à droite, au-dessus, en dessous, dedans
            spots = [(x1 - tw - 2, y1), (x2 + 2, y1), (ax, y1 - lh), (ax, y2), (ax, y1)]
            spots = [(x, y) for x, y in spots if 0 <= x <= vw - tw and 0 <= y <= height - lh]
            hit = lambda r, rs: any(r[0] < q[2] and r[2] > q[0] and r[1] < q[3] and r[3] > q[1] for q in rs)
            others = [box_of(o) for o in elements if o is not e]
            rects = [(x, y, x + tw, y + lh) for x, y in spots]
            rect = (next((r for r in rects if not hit(r, placed) and not hit(r, others)), None)
                    or next((r for r in rects if not hit(r, placed)), None)
                    or (ax, max(y1 - lh, 0), ax + tw, max(y1 - lh, 0) + lh))
            lx, ly = rect[0], rect[1]
            placed.append(rect)
            draw.rectangle(rect, fill=c)
            draw.text((lx + 3, ly + 1), label, fill=(255, 255, 255), font=font)

        # 3) légende
        legend = [(k, v) for k, v in _LEGEND.items()]
        lw = max(int(draw.textlength(t, font=font)) for _, t in legend) + 26
        x0, y0 = vw - lw - 8, 8
        draw.rectangle((x0, y0, x0 + lw, y0 + 8 + lh * len(legend)), fill=(255, 255, 255), outline=(0, 0, 0))
        for i, (k, t) in enumerate(legend):
            yy = y0 + 4 + i * lh
            draw.rectangle((x0 + 6, yy + 2, x0 + 18, yy + 12), fill=_COLORS[k])
            draw.text((x0 + 23, yy), t, fill=(0, 0, 0), font=font)
        return canvas

    def listed_elements(self) -> list[Element]:
        """Éléments utiles à lister : tous les interactifs, et les non-interactifs dont le texte
        n'est pas déjà apparu (textes identiques dédupliqués, textes vides ignorés). Les ids sont
        ceux de `self.elements`."""
        seen, out = set(), []
        for e in self.elements:
            if not e.interactive:
                key = _norm(e.content)
                if not key or key in seen:
                    continue
                seen.add(key)
            out.append(e)
        return out

    def describe(self, max_elements: int | None = None, offset: int = 0,
                 include_coords: bool = False, max_chars: int | None = None, width: int = 80) -> str:
        """Texte compact décrivant la page (sans nouvelle capture) : une ligne d'en-tête
        `URL: … | Titre: … | N éléments (écran visible)` puis une ligne par élément utile
        (voir `listed_elements`), texte tronqué à `width` caractères.

        max_elements : nombre maximal de lignes renvoyées, en-tête et pied compris (None = pas de limite).
        offset : position dans la liste du premier élément affiché (pagination).
        include_coords : ajoute `@ (x, y)` (pixels de la page entière) à chaque ligne.
        max_chars : taille maximale du texte renvoyé ; la liste s'arrête avant de la dépasser.
        Si la liste est coupée, la dernière ligne indique l'offset à utiliser pour la suite.
        """
        title = " ".join((self._page.title() or "").split())
        if len(title) > width:
            title = title[:width - 1] + "…"
        listed = self.listed_elements()
        scope = f"page entière, {self.page_height}px" if self.full_page else "écran visible"
        hidden = len(self.elements) - len(listed)
        head = (f"URL: {self._page.url} | Titre: {title} | {len(self.elements)} éléments ({scope})"
                + (f", {hidden} textes en double masqués" if hidden else ""))
        if self.truncated:
            head += f"\nATTENTION : page tronquée après {MAX_TILES} écrans (scroll puis observe pour la suite)."
        if self.modal:
            head += "\nFenêtre modale ouverte : seul l'écran visible est analysé (la fermer puis observe)."
        offset = max(int(offset), 0)
        if offset >= len(listed) and listed:
            return f"{head}\n(aucun élément à partir de offset={offset} ; {len(listed)} au total)"
        # lignes d'en-tête et ligne de pagination comptent dans max_elements
        slots = None if max_elements is None else max(int(max_elements) - head.count("\n") - 2, 1)
        stop = len(listed) if slots is None else min(len(listed), offset + slots)
        # place réservée à la ligne de pagination éventuelle
        budget = None if max_chars is None else max_chars - len(head) - 110
        lines, size, end = [], 0, offset
        for e in listed[offset:stop]:
            line = e.short(include_coords, width)
            if budget is not None and lines and size + len(line) + 1 > budget:
                break
            lines.append(line)
            size += len(line) + 1
            end += 1
        out = "\n".join([head] + (lines or ["(aucun élément)"]))
        if end < len(listed) or offset > 0:
            more = f", utilise offset={end} pour la suite" if end < len(listed) else ""
            out += f"\n… ({len(listed)} éléments au total, affichés {offset + 1}–{end}{more})"
        return out

    def find(self, text: str) -> Element | None:
        """Élément dont le contenu contient `text` (insensible à la casse et aux accents).

        Priorité : contenu exactement égal à `text`, puis éléments cliquables, puis contenu
        le plus court. Ainsi `find("Envoyer")` renvoie le bouton « Envoyer » et non la phrase
        « En appuyant sur Envoyer, vous acceptez… ».
        """
        t = _norm(text)
        hits = [e for e in self.elements if t in _norm(e.content)]
        if not hits:
            return None
        return min(hits, key=lambda e: (_norm(e.content).strip(" .:") != t, not e.interactive,
                                        len(e.content)))

    def find_fuzzy(self, text: str, cutoff: float = 0.6) -> Element | None:
        """Élément dont le contenu ressemble le plus à `text`, même si le texte n'est pas exact.

        Ignore la casse et les accents. Le score (entre 0 et 1) est le meilleur entre :
        - la ressemblance globale des deux chaînes ;
        - la ressemblance moyenne de chaque mot de `text` avec le mot le plus proche du contenu
          (tolère les fautes de frappe, les mots manquants ou dans un autre ordre).
        Un contenu qui contient `text` telle quelle obtient le score 1.0.

        cutoff : score minimal pour accepter un résultat. Renvoie None si aucun élément n'atteint ce seuil.
        """
        scored = [(_similarity(text, e.content), e) for e in self.elements]
        if not scored:
            return None
        best_score, best = max(scored, key=lambda pair: pair[0])
        return best if best_score >= cutoff else None

    # ---- actions
    def goto(self, url: str) -> str:
        """Ouvre `url` (https:// ajouté si aucun schéma) et attend le DOM. Renvoie un message."""
        if "://" not in url:
            url = "https://" + url
        self.invalidate()
        with timed(f"goto {url[:60]}"):
            self._page.goto(url, wait_until="domcontentloaded")
        return f"Page ouverte : {self._page.url}"

    def back(self) -> str:
        """Revient à la page précédente dans l'historique."""
        self.invalidate()
        with timed("back"):
            self._page.go_back(wait_until="domcontentloaded")
        return f"Retour : {self._page.url}"

    def reload(self) -> str:
        """Recharge la page courante."""
        self.invalidate()
        self._page.reload(wait_until="domcontentloaded")
        return "Page rechargée"

    def _element(self, element_id: "int | Element") -> Element:
        """Renvoie l'élément `element_id` de la dernière observation.

        Accepte aussi directement un `Element` (renvoyé par `find`...) : ses coordonnées sont
        utilisées telles quelles, même après une nouvelle observation qui a renuméroté les ids.
        Lève `ValueError` si l'identifiant n'existe pas dans la liste courante.
        """
        if isinstance(element_id, Element):
            return element_id
        if not 0 <= element_id < len(self.elements):
            raise ValueError(f"Élément {element_id} inconnu : appelle observe() d'abord "
                             f"({len(self.elements)} éléments connus)")
        return self.elements[element_id]

    def _point(self, el: Element) -> tuple:
        """Point (x, y) du viewport où viser `el`, et vrai s'il semble recouvert par autre chose.

        Utilise l'ancre DOM si elle existe : la position est relue dans la page au moment même
        (défilement, décalages de mise en page et nœud recréé à l'identique sont gérés).
        Sinon, ou si le nœud a disparu, retombe sur les coordonnées de la capture (`_reveal`).
        """
        if el.anchor:
            try:
                r = self._page.evaluate(_JS_ANCHOR_POINT, el.anchor)
                if r and r[2]:                        # on a défilé : laisser peindre puis relire
                    self._wait_paint(0.1)
                    r = self._page.evaluate(_JS_ANCHOR_POINT, el.anchor) or r
            except Exception:
                r = None
            if r:
                return (int(round(r[0])), int(round(r[1]))), bool(r[3])
        return self._reveal(el), False

    @staticmethod
    def _covered_note(covered: bool) -> str:
        return " (attention : un autre élément le recouvre, popup ?)" if covered else ""

    def _reveal(self, el: Element) -> tuple:
        """Fait défiler jusqu'à ce que `el` soit visible ; renvoie son centre (x, y) dans le viewport."""
        if el.fixed:
            return el.center
        pos, _total, top, bottom = self._scroll_info()
        vy = el.center[1] - pos
        if not top + 10 <= vy <= bottom - 10:         # hors de la zone visible : on le centre
            pos = self._scroll_set(el.center[1] - (top + bottom) // 2)
            self._wait_paint(0.1)
            vy = el.center[1] - pos
        return el.center[0], vy

    def click(self, element_id: "int | Element", double: bool = False) -> str:
        """Clique au centre de l'élément `element_id` (id ou `Element`, double-clic si `double`)."""
        el = self._element(element_id)
        with timed(f"click [{el.id}] : positionnement"):
            (x, y), covered = self._point(el)
        with timed(f"click [{el.id}] : souris"):
            self.click_xy(x, y, double=double)
        return f"Clic sur [{el.id}]" + self._covered_note(covered)

    def click_xy(self, x: int, y: int, double: bool = False) -> str:
        """Clique aux coordonnées (x, y) de la page, en pixels CSS (double-clic si `double`)."""
        self._page.mouse.click(x, y, click_count=2 if double else 1)
        return f"Clic en ({x}, {y})"

    def hover(self, element_id: int) -> str:
        """Déplace la souris au centre de l'élément `element_id` sans cliquer."""
        el = self._element(element_id)
        (x, y), covered = self._point(el)
        self._page.mouse.move(x, y)
        return f"Survol de [{el.id}]" + self._covered_note(covered)

    def type_text(self, text: str, element_id: int | None = None, clear: bool = False,
                  submit: bool = False, delay_ms: int = 40) -> str:
        """Saisit `text` au clavier, avec un délai de `delay_ms` ms entre les touches.

        element_id : clique d'abord ce champ si fourni.
        clear : vide le champ avant (Ctrl+A puis Retour arrière ; sous macOS, Cmd serait requis).
        submit : appuie sur Entrée après la saisie.
        """
        if element_id is not None:
            self.click(element_id)
            element_id = self._element(element_id).id
        if clear:
            self._page.keyboard.press("Control+A")
            self._page.keyboard.press("Backspace")
        with timed(f"type_text : {len(text)} caractères"):
            self._page.keyboard.type(text, delay=delay_ms)
        if submit:
            self._page.keyboard.press("Enter")
        where = f" dans [{element_id}]" if element_id is not None else ""
        return f"Texte saisi{where} : {len(text)} caractères" + (" + Entrée" if submit else "")

    def fill(self, element_id: "int | Element", text: str, submit: bool = False) -> str:
        """Clique le champ `element_id`, vide son contenu puis y saisit `text`.

        Raccourci de `type_text(text, element_id, clear=True)` ; `submit` appuie sur Entrée ensuite.
        """
        return self.type_text(text, element_id, clear=True, submit=submit)

    # noms courts acceptés par `press`, traduits en noms de touches Patchright
    _KEY_ALIASES = {"Down": "ArrowDown", "Up": "ArrowUp", "Left": "ArrowLeft", "Right": "ArrowRight",
                    "Return": "Enter", "Esc": "Escape"}

    def press(self, key: str) -> str:
        """Touche Patchright : Enter, Escape, Tab, ArrowDown, Control+L, etc.

        Les noms courts `Down`, `Up`, `Left`, `Right`, `Return`, `Esc` sont acceptés (traduits).
        """
        key = self._KEY_ALIASES.get(key, key)
        self._page.keyboard.press(key)
        return f"Touche {key}"

    def scroll(self, direction: str = "down", amount: int = 600) -> str:
        """Fait défiler la page de `amount` pixels dans `direction` (up, down, left, right).

        Le défilement se fait au centre du viewport. Une direction inconnue ne fait rien.
        """
        dy = {"down": amount, "up": -amount}.get(direction, 0)
        dx = {"right": amount, "left": -amount}.get(direction, 0)
        self._settle()
        vw, vh = self._viewport()
        with timed(f"scroll {direction}"):
            self._page.mouse.move(vw // 2, vh // 2)
            self._page.mouse.wheel(dx, dy)
        return f"Défilement {direction} de {amount}px"

    def wait(self, seconds: float = 1.0) -> str:
        """Met l'agent en pause pendant `seconds` secondes (utile après une action qui charge)."""
        time.sleep(seconds)
        return f"Attente {seconds}s"

    def _viewport(self):
        """Renvoie la taille (largeur, hauteur) du viewport en pixels."""
        vp = self._page.viewport_size
        return (vp["width"], vp["height"]) if vp else tuple(
            self._page.evaluate("[window.innerWidth, window.innerHeight]"))

    def _wait_paint(self, extra: float = 0.0):
        """Attend que le navigateur ait peint deux frames (+ `extra` secondes pour le contenu paresseux)."""
        with contextlib.suppress(Exception):
            self._page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        if extra > 0:
            time.sleep(extra)

    def _watch_activity(self, page):
        """Suit l'activité de `page` pour `_settle` : modifications du DOM (voir `_JS_PAGE_STATE`) et
        requêtes réseau en cours (événements Patchright)."""
        self._inflight: dict = {}                     # requête -> instant de départ
        self._last_net = time.monotonic()

        def started(req):
            if req.resource_type in _TRACKED_REQUESTS:
                self._inflight[req] = time.monotonic()
                self._last_net = time.monotonic()

        def ended(req):
            if self._inflight.pop(req, None) is not None:
                self._last_net = time.monotonic()

        page.on("request", started)
        page.on("requestfinished", ended)
        page.on("requestfailed", ended)

    def _settle(self, timeout_ms: int = 5000):
        with timed("_settle (attente page stable)", min_s=0.05):
            self._settle_run(timeout_ms)

    def _settle_run(self, timeout_ms: int = 5000):
        """Laisse à une éventuelle navigation le temps de démarrer, attend `load`, puis attend que
        la page soit stable : DOM inchangé et aucune requête utile depuis SETTLE_QUIET_MS, images
        visibles chargées. Borné à SETTLE_IDLE_MS.

        Remplace `networkidle` de Patchright, qui exige 500 ms sans aucune connexion et n'arrive
        jamais sur les sites qui gardent des connexions ouvertes (Instagram, Google, analytics) :
        il coûtait 0,5 à 1,5 s par observation. Ici les requêtes ouvertes depuis plus de
        `_LONG_REQUEST_S` (long-polling, streaming) sont ignorées.
        """
        time.sleep(SETTLE_DELAY)
        with contextlib.suppress(Exception):
            self._page.wait_for_load_state("load", timeout=timeout_ms)
        quiet = SETTLE_QUIET_MS / 1000
        deadline = time.monotonic() + SETTLE_IDLE_MS / 1000
        while time.monotonic() < deadline:
            try:
                dom_quiet_ms, img_pending, ready = self._page.evaluate(_JS_PAGE_STATE)
            except Exception:                         # navigation en cours : contexte JS détruit
                with contextlib.suppress(Exception):
                    self._page.wait_for_load_state("load", timeout=timeout_ms)
                time.sleep(0.03)
                continue
            now = time.monotonic()
            for req in [r for r, t in self._inflight.items() if now - t > 60]:
                del self._inflight[req]               # connexions qui ne se terminent jamais
            net_busy = any(now - t < _LONG_REQUEST_S for t in self._inflight.values())
            if (ready == "complete" and dom_quiet_ms >= SETTLE_QUIET_MS and not img_pending
                    and not net_busy and now - self._last_net >= quiet):
                break
            self._page.wait_for_timeout(30)           # laisse Patchright traiter les événements réseau
        self._wait_paint()
