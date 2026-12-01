"""Actions navigateur pour une IA : Camoufox (navigateur) + OmniParser (vision).

Boucle typique :
    with BrowserAgent() as agent:
        agent.goto("https://example.com")
        obs = agent.observe()          # capture + liste numérotée des éléments à l'écran
        agent.click(7)                 # clique l'élément n°7 de la dernière observation
        agent.type_text("bonjour", submit=True)
"""
from __future__ import annotations

import base64
import contextlib
import difflib
import inspect
import io
import unicodedata
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OMNI = ROOT / "OmniParser"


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

    def line(self) -> str:
        """Ligne de description, ex. `[7] icon clic 'Connexion' @ (640, 120)`."""
        tag = "clic" if self.interactive else "    "
        return f"[{self.id}] {self.type:4s} {tag} {self.content.strip()!r} @ {self.center}"


class ScreenParser:
    """Charge OmniParser une seule fois et transforme une capture en éléments."""

    def __init__(self, device: str | None = None, box_threshold=BOX_THRESHOLD, iou_threshold=0.1):
        """Charge les modèles OmniParser (YOLO de détection + Florence-2 de description).

        device : "cuda" ou "cpu" ; détecté automatiquement si None.
        box_threshold : seuil de confiance minimal des boîtes détectées.
        iou_threshold : seuil de chevauchement (IoU) pour fusionner les boîtes.
        """
        sys.path.insert(0, str(OMNI))
        import torch
        with contextlib.redirect_stdout(io.StringIO()):
            from util.utils import (check_ocr_box, get_caption_model_processor,
                                    get_easyocr_reader, get_paddle_ocr,
                                    get_som_labeled_img, get_yolo_model)
        self._check_ocr_box = check_ocr_box
        self._som = get_som_labeled_img
        self.device = device or DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device=cuda demandé mais torch ne voit pas de GPU "
                               "(vérifier l'installation de PyTorch avec CUDA)")
        print(f"[OmniParser] device={self.device} box_threshold={box_threshold} ocr={OCR_ENGINE}")
        self.yolo = get_yolo_model(device=self.device)
        self.caption = get_caption_model_processor(
            "florence2", str(OMNI / "weights/icon_caption_florence"), device=self.device)
        # Le moteur OCR est créé ici (et non au premier parse) pour que tout le coût soit au démarrage
        (get_paddle_ocr if OCR_ENGINE == "paddleocr" else get_easyocr_reader)()
        self.box_threshold = box_threshold
        self.iou_threshold = iou_threshold

    def parse(self, image: Image.Image):
        """Analyse une capture d'écran.

        Lance l'OCR, la détection des boîtes (YOLO) et la description des icônes (Florence-2).
        Renvoie un tuple (image annotée avec les numéros, liste brute OmniParser) ; chaque
        élément de la liste est un dict avec `bbox` en ratio 0-1, `type`, `content`, `interactivity`.
        """
        image = image.convert("RGB")
        r = max(image.size) / 3200
        cfg = {"text_scale": 0.8 * r, "text_thickness": max(int(2 * r), 1),
               "text_padding": max(int(3 * r), 1), "thickness": max(int(3 * r), 1)}
        with contextlib.redirect_stdout(io.StringIO()):
            (text, ocr_bbox), _ = self._check_ocr_box(
                image, display_img=False, output_bb_format="xyxy",
                easyocr_args={"paragraph": False, "text_threshold": 0.9},
                use_paddleocr=OCR_ENGINE == "paddleocr")
            labeled_b64, _, parsed = self._som(
                image, self.yolo, BOX_TRESHOLD=self.box_threshold, output_coord_in_ratio=True,
                ocr_bbox=ocr_bbox, draw_bbox_config=cfg, caption_model_processor=self.caption,
                ocr_text=text, use_local_semantics=True, iou_threshold=self.iou_threshold,
                imgsz=640, batch_size=64)
        annotated = Image.open(io.BytesIO(base64.b64decode(labeled_b64)))
        return annotated, parsed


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
    parser = ScreenParser()
    # Une image avec du texte : PaddleOCR renvoie None (pas de liste) sur une image vide
    warm = Image.new("RGB", (640, 400), "white")
    ImageDraw.Draw(warm).text((40, 40), "Échauffement OmniParser", fill="black")
    parser.parse(warm)
    return parser


class BrowserAgent:
    """Pilote un navigateur Camoufox : observe l'écran et agit par numéro d'élément ou coordonnées.

    Utilisable comme gestionnaire de contexte (`with BrowserAgent() as agent:`).
    """

    def __init__(self, headless: bool = False, window: tuple = (1280, 800), humanize: bool = True,
                 locale: str = "fr-FR", parser: ScreenParser | None = None,
                 log_dir: str | Path | None = ROOT / "out/agent"):
        """Prépare l'agent sans lancer le navigateur (voir `start`).

        headless : navigateur sans fenêtre visible.
        window : taille fixe (largeur, hauteur) du viewport en pixels.
        humanize : active les mouvements de souris/frappe réalistes de Camoufox.
        locale : langue du navigateur.
        parser : instance de `ScreenParser` à réutiliser ; sinon créée à la première observation.
        log_dir : dossier où sauvegarder une capture annotée par étape ; None désactive le log.
        """
        self.opts = dict(headless=headless, window=window, humanize=humanize, locale=locale)
        self._parser = parser
        self.log_dir = Path(log_dir) if log_dir else None
        self.elements: list[Element] = []
        self.step = 0
        self.page_height = 0
        self.truncated = False
        self.modal = False
        self._cm = self.browser = self._page = None
        # un seul worker : les modèles GPU ne sont pas appelés en parallèle, seulement en
        # recouvrement avec le défilement/les captures du thread principal
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omniparser")
        self._parser_future = None

    # ---- cycle de vie
    def start(self):
        """Lance Camoufox, ouvre une page au viewport fixe et crée le dossier de logs. Renvoie `self`."""
        # Charge OmniParser en parallèle du lancement du navigateur (les deux sont indépendants)
        if self._parser is None and self._parser_future is None:
            self._parser_future = ThreadPoolExecutor(max_workers=1, thread_name_prefix="omniparser-load").submit(_load_parser_warm)
        from camoufox.sync_api import Camoufox
        self._cm = Camoufox(**self.opts)
        self.browser = self._cm.__enter__()
        # Viewport fixe : sinon un WM en tuiles (Wayland) peut réduire la fenêtre et donc la page
        w, h = self.opts["window"]
        self._page = self.browser.new_page(viewport={"width": w, "height": h})
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        return self

    def close(self):
        """Ferme le navigateur et libère les ressources. Sans danger à appeler plusieurs fois."""
        if self._cm:
            self._cm.__exit__(None, None, None)
        self._cm = self.browser = self._page = None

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
                self._parser = self._parser_future.result()
            else:
                self._parser = ScreenParser()
        return self._parser

    # ---- accès direct à la page (Playwright)
    @property
    def page(self):
        """Objet `Page` Playwright sous-jacent, pour les cas que les actions de haut niveau ne couvrent pas.

        Lève `RuntimeError` si le navigateur n'est pas lancé (appeler `start` ou utiliser `with`).
        """
        if self._page is None:
            raise RuntimeError("Navigateur non lancé : appelle start() ou utilise `with BrowserAgent()`")
        return self._page

    def evaluate(self, script: str, arg=None):
        """Exécute du JavaScript dans la page et renvoie son résultat (sérialisé en Python)."""
        return self.page.evaluate(script, arg)

    def locator(self, selector: str):
        """Locator Playwright sur un sélecteur CSS, XPath ou texte (ex. `"text=Connexion"`, `"#login"`)."""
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
        img = Image.open(io.BytesIO(self._page.screenshot()))
        if path:
            img.save(path)
        return img

    def observe(self, full_page: bool = True) -> str:
        """Capture la page, détecte les éléments et renvoie une description texte pour l'IA.

        full_page : si True (défaut), fait défiler la page de haut en bas et analyse chaque écran,
        pour voir aussi ce qui dépasse sous (ou au-dessus de) la zone visible. Si False, analyse
        seulement l'écran visible.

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
        self._settle()
        annotated, self.elements = self._scan(full_page)
        self.step += 1
        name = f"step_{self.step:03d}.png"
        if self.log_dir:
            annotated.save(self.log_dir / name)
        self.last_annotated = annotated
        print(f"[observe] {name if self.log_dir else '(pas de log)'} — {len(self.elements)} éléments "
              f"en {time.perf_counter() - t0:.2f}s ({where})")
        return self.describe()

    def _evaluate_stable(self, script: str, arg=None, retries: int = 3):
        """`page.evaluate` qui survit à une navigation en cours (page rechargée ou redirigée).

        Playwright lève « Execution context was destroyed » si la page change pendant le script :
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
        return tuple(self._evaluate_stable(_JS_SCROLL_INFO))

    def _scroll_set(self, y: int) -> int:
        """Fait défiler la zone principale à `y` (clampé par le navigateur) ; renvoie la position réelle."""
        return int(self._evaluate_stable(_JS_SCROLL_SET, max(int(y), 0)))

    def _parse_tile(self, img: Image.Image, vw: int, vh: int):
        """Analyse une capture ; renvoie (image annotée, liste de dicts avec `box` en pixels du viewport)."""
        annotated, parsed = self.parser.parse(img)
        out = []
        for el in parsed:
            x1, y1, x2, y2 = el["bbox"]
            out.append({"box": (round(x1 * vw), round(y1 * vh), round(x2 * vw), round(y2 * vh)),
                        "type": el["type"], "content": str(el["content"] or ""),
                        "interactive": bool(el["interactivity"])})
        return annotated, out

    def _scan(self, full_page: bool):
        """Analyse la page (un écran ou toute la hauteur) ; renvoie (image annotée, éléments)."""
        vw, vh = self._viewport()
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
            return self._stitch([(start, img, parsed)], elements, vw, origin=start), elements

        # Plusieurs écrans : on défile du haut vers le bas avec un recouvrement de 30 %.
        # L'analyse OmniParser (GPU) d'un écran tourne dans un thread pendant que le thread
        # principal (seul autorisé à piloter Playwright) défile et capture l'écran suivant.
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
        last = len(tiles) - 1
        for idx, (off, _img, parsed) in enumerate(tiles):
            for p in parsed:
                x1, y1, x2, y2 = p["box"]
                outside = y2 <= top or y1 >= bottom   # hors de la zone qui défile (en-tête fixe...)
                if idx == 0 and outside:
                    el = Element(0, p["type"], p["content"], p["interactive"], p["box"],
                                 ((x1 + x2) // 2, (y1 + y2) // 2), fixed=True)
                    fixed_els.append(el)
                    continue
                if idx > 0:
                    if outside:
                        continue
                    twin = next((q for q in first if q["content"] == p["content"]
                                 and _near(q["box"], p["box"])), None)
                    if twin is not None:              # même position à l'écran à deux défilements : élément collé
                        if not any(f.bbox == twin["box"] and f.content == twin["content"] for f in fixed_els):
                            fixed_els.append(Element(0, twin["type"], twin["content"], twin["interactive"],
                                                     twin["box"], ((twin["box"][0] + twin["box"][2]) // 2,
                                                                   (twin["box"][1] + twin["box"][3]) // 2),
                                                     fixed=True))
                        continue
                # éléments coupés par le bord d'un écran : l'écran voisin les montre en entier
                if (idx > 0 and y1 <= top + 2) or (idx < last and y2 >= bottom - 2):
                    continue
                box = (x1, y1 + off, x2, y2 + off)
                if any(_iou(box, e.bbox) > 0.4 or (
                        _norm(e.content) == _norm(p["content"]) and abs(e.center[1] - (box[1] + box[3]) // 2) < 15
                        and abs(e.center[0] - (box[0] + box[2]) // 2) < 15) for e in elements):
                    continue
                elements.append(Element(0, p["type"], p["content"], p["interactive"], box,
                                        ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)))
        # un élément collé repéré à l'écran 0 ne doit pas aussi figurer comme élément normal
        fixed_boxes = [(f.content, f.bbox) for f in fixed_els]
        elements = [e for e in elements[:] if not any(
            c == e.content and _near(b, e.bbox, 4) for c, b in fixed_boxes)]
        elements.sort(key=lambda e: (e.center[1], e.center[0]))
        elements = fixed_els + elements
        for i, e in enumerate(elements):
            e.id = i
        return self._stitch(tiles, elements, vw), elements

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
        height = max(off - origin + img.height for off, img, _ in tiles)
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

    def describe(self) -> str:
        """Texte décrivant la page : URL, titre et liste des éléments connus (sans nouvelle capture)."""
        vh = self._viewport()[1]
        head = (f"URL: {self._page.url}\nTitre: {self._page.title()}\n"
                f"Page : {self.page_height}px de haut (écran visible : {vh}px). Les positions @ (x, y) sont "
                f"celles de la page entière ; click/hover/type_text défilent tout seuls jusqu'à l'élément."
                + (f"\nATTENTION : page tronquée après {MAX_TILES} écrans, scroll() puis observe() pour la suite."
                   if self.truncated else "")
                + ("\nFenêtre modale ouverte (popup, cookies...) : seul l'écran visible est analysé ; "
                   "la fermer puis observe() pour voir toute la page." if self.modal else "")
                + f"\nÉléments ({len(self.elements)}):")
        return "\n".join([head] + [e.line() for e in self.elements])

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
        self._page.goto(url, wait_until="domcontentloaded")
        return f"Page ouverte : {self._page.url}"

    def back(self) -> str:
        """Revient à la page précédente dans l'historique."""
        self._page.go_back(wait_until="domcontentloaded")
        return f"Retour : {self._page.url}"

    def reload(self) -> str:
        """Recharge la page courante."""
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
        self.click_xy(*self._reveal(el), double=double)
        return f"Clic sur [{el.id}]"

    def click_xy(self, x: int, y: int, double: bool = False) -> str:
        """Clique aux coordonnées (x, y) de la page, en pixels CSS (double-clic si `double`)."""
        self._page.mouse.click(x, y, click_count=2 if double else 1)
        return f"Clic en ({x}, {y})"

    def hover(self, element_id: int) -> str:
        """Déplace la souris au centre de l'élément `element_id` sans cliquer."""
        el = self._element(element_id)
        self._page.mouse.move(*self._reveal(el))
        return f"Survol de [{el.id}]"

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

    # noms courts acceptés par `press`, traduits en noms de touches Playwright
    _KEY_ALIASES = {"Down": "ArrowDown", "Up": "ArrowUp", "Left": "ArrowLeft", "Right": "ArrowRight",
                    "Return": "Enter", "Esc": "Escape"}

    def press(self, key: str) -> str:
        """Touche Playwright : Enter, Escape, Tab, ArrowDown, Control+L, etc.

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

    def _settle(self, timeout_ms: int = 5000):
        """Laisse à une éventuelle navigation le temps de démarrer, puis attend la fin du chargement.

        `networkidle` est borné à SETTLE_IDLE_MS : les sites qui gardent des connexions ouvertes
        (Instagram, sites avec websockets/analytics) n'y arrivent jamais et bloqueraient sinon 5 s.
        """
        time.sleep(SETTLE_DELAY)
        with contextlib.suppress(Exception):
            self._page.wait_for_load_state("load", timeout=timeout_ms)
        with contextlib.suppress(Exception):
            self._page.wait_for_load_state("networkidle", timeout=SETTLE_IDLE_MS)
        self._wait_paint()
