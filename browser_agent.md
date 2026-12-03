# browser_agent.py

Actions navigateur pour une IA : **Patchright** (Playwright patché anti-détection) pour piloter le navigateur Chromium de l'utilisateur (ou **Camoufox**), **OmniParser** pour comprendre l'écran.

L'agent observe la page sous forme d'une liste numérotée d'éléments visibles (`[id]`), puis agit sur ces éléments par leur numéro ou par coordonnées.

## Utilisation

```python
from browser_agent import BrowserAgent

with BrowserAgent() as agent:
    agent.goto("https://example.com")
    obs = agent.observe()          # capture + liste numérotée des éléments à l'écran
    agent.click(7)                 # clique l'élément n°7 de la dernière observation
    agent.type_text("bonjour", submit=True)
```

## Prérequis

- `patchright` (pilote le navigateur Chromium installé) ; `camoufox` seulement avec `BROWSER=camoufox`
- `PIL` (Pillow) et `torch`
- Le dossier `OmniParser/` à côté de ce fichier, avec ses poids dans `OmniParser/weights/icon_caption_florence`

## Variables d'environnement (`.env` ou shell)

| Variable | Défaut | Rôle |
|---|---|---|
| `OCR_ENGINE` | `easyocr` | Moteur OCR : `easyocr` ou `paddleocr` ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)) |
| `PADDLE_REC_BATCH` | `6` | Taille des lots de reconnaissance PaddleOCR (6 = le plus rapide sur CPU) |
| `PADDLE_DET_SCORE` | `slow` | Score des boîtes de texte PaddleOCR : `slow` (plus précis) ou `fast` |
| `BROWSER` | `chromium` | Navigateur : `chromium` (Chrome, Edge, Brave… installé) ou `camoufox` |
| `BROWSER_PATH` | auto | Exécutable Chromium ; vide = navigateur par défaut s'il est basé sur Chromium, sinon le premier Chrome/Edge/Brave/Chromium/Vivaldi trouvé |
| `BROWSER_PROFILE` | `ROOT/.browser-profile` | Profil persistant du Chromium automatisé (cookies, connexions). `default` = profil habituel : branchement sur le navigateur de l'utilisateur (débogage à distance à activer sur `brave://inspect/#remote-debugging`) |
| `BROWSER_CDP_URL` | vide | Se brancher sur un Chromium déjà lancé avec `--remote-debugging-port` (ex. `http://localhost:9222`) |
| `SETTLE_QUIET_MS` | `200` | `observe()` attend que ni le DOM ni le réseau n'aient bougé depuis ce délai (ms), au plus `SETTLE_IDLE_MS` |

## Constantes

| Nom | Valeur | Rôle |
|---|---|---|
| `ROOT` | dossier de ce fichier | Racine du projet |
| `OMNI` | `ROOT / "OmniParser"` | Dossier d'OmniParser |

---

## Vision

### `class Element` (dataclass)

Élément d'interface détecté à l'écran (texte OCR ou icône), numéroté pour l'IA.

| Champ | Type | Description |
|---|---|---|
| `id` | `int` | Numéro de l'élément dans l'observation courante |
| `type` | `str` | `"text"` ou `"icon"` |
| `content` | `str` | Texte OCR ou description de l'icône |
| `interactive` | `bool` | `True` si l'élément est cliquable |
| `bbox` | `tuple` | `(x1, y1, x2, y2)` en pixels CSS de la page |
| `center` | `tuple` | `(x, y)` en pixels CSS de la page |

#### `Element.line() -> str`

Renvoie la ligne de description de l'élément, par exemple :

```
[7] icon clic 'Connexion' @ (640, 120)
```

Le marqueur `clic` n'apparaît que si l'élément est interactif.

### `class ScreenParser`

Charge OmniParser une seule fois et transforme une capture d'écran en éléments.

#### `ScreenParser.__init__(device=None, box_threshold=0.05, iou_threshold=0.1)`

Charge les modèles OmniParser : YOLO pour la détection des boîtes et Florence-2 pour la description des icônes.

| Paramètre | Défaut | Description |
|---|---|---|
| `device` | `None` | `"cuda"` ou `"cpu"`. Détecté automatiquement si `None`. |
| `box_threshold` | `0.05` | Seuil de confiance minimal des boîtes détectées |
| `iou_threshold` | `0.1` | Seuil de chevauchement (IoU) pour fusionner les boîtes |

#### `ScreenParser.parse_elements(image) -> list`

Analyse une capture d'écran : OCR (CPU) et détection des boîtes YOLO (GPU) en parallèle, puis description des icônes (Florence-2).

- **Entrée** : `image` (PIL `Image`)
- **Sortie** : liste brute ; chaque élément est un dict avec les clés `bbox` (ratio 0-1), `type`, `content`, `interactivity` et `source`.
- Les lignes de texte (reconnaissance PaddleOCR) et les descriptions d'icônes sont mises en cache par vignette : un écran déjà vu (nouvelle observation de la même page, écrans défilés qui se recouvrent) ne repasse pas par les modèles.

#### `ScreenParser.parse(image) -> (Image, list)`

Comme `parse_elements`, plus l'image annotée par OmniParser (numéros des boîtes). Le dessin coûte ~50-80 ms ; `BrowserAgent` ne l'utilise pas (il dessine sa propre annotation).

#### `ScreenParser.warmup()`

Premier passage à vide de chaque modèle (init CUDA, une fois par taille de lot Florence-2). Appelé par `BrowserAgent` au chargement, en parallèle du lancement du navigateur.

---

## Navigateur

### `class BrowserAgent`

Pilote un navigateur (Chromium de l'utilisateur ou Camoufox). Il observe l'écran et agit par numéro d'élément ou par coordonnées. S'utilise comme gestionnaire de contexte (`with BrowserAgent() as agent:`).

#### `BrowserAgent.__init__(headless=False, window=(1280, 800), humanize=True, locale="fr-FR", parser=None, log_dir=ROOT/"out/agent", browser=BROWSER, executable_path=None, profile_dir=BROWSER_PROFILE, cdp_url=BROWSER_CDP_URL)`

Prépare l'agent sans lancer le navigateur (voir `start`).

| Paramètre | Défaut | Description |
|---|---|---|
| `headless` | `False` | Navigateur sans fenêtre visible |
| `window` | `(1280, 800)` | Taille fixe du viewport `(largeur, hauteur)` en pixels |
| `humanize` | `True` | Mouvements de souris et frappe réalistes (Camoufox seulement) |
| `locale` | `"fr-FR"` | Langue du navigateur |
| `parser` | `None` | Instance de `ScreenParser` à réutiliser. Sinon créée à la première observation. |
| `log_dir` | `ROOT/"out/agent"` | Dossier des captures annotées par étape. `None` désactive le log. |
| `browser` | `BROWSER` (`chromium`) | `chromium` ou `camoufox` |
| `executable_path` | `None` | Exécutable Chromium ; `None` = `find_chromium()` |
| `profile_dir` | `BROWSER_PROFILE` | Profil persistant ; `None` = profil temporaire ; `\"default\"` (ou le chemin du dossier de données habituel) = se brancher sur le navigateur de l'utilisateur, lancé normalement s'il est fermé |
| `cdp_url` | `BROWSER_CDP_URL` | Se brancher sur un Chromium ouvert ; l'agent y ouvre son onglet et `close()` ne ferme que celui-ci |

#### Cycle de vie

- **`start() -> BrowserAgent`** : lance le navigateur (ou s'y branche par CDP), ouvre une page au viewport fixe et crée le dossier de logs. Renvoie `self`.
- **`close()`** : ferme le navigateur et libère les ressources. Sans danger à appeler plusieurs fois.
- **`__enter__()`** : appelle `start`.
- **`__exit__(*exc)`** : appelle `close`.
- **`parser` (propriété)** : renvoie le `ScreenParser`, chargé paresseusement à la première utilisation.

> Le viewport est fixé pour éviter qu'un gestionnaire de fenêtres en tuiles (Wayland) réduise la page.

#### Perception

- **`screenshot(path=None) -> Image`** : capture la page courante en image PIL. L'enregistre dans `path` si fourni.

- **`observe(full_page=False, **describe_opts) -> str`** : capture la page, détecte les éléments et renvoie une description texte pour l'IA (via `describe(**describe_opts)`).
  - Par défaut, n'analyse que l'écran visible. `full_page=True` défile de haut en bas (fenêtre ou conteneur interne) et analyse chaque écran ; les éléments hors cadre sont donc listés, avec des coordonnées de page entière (max `MAX_TILES` écrans, 15 par défaut, variable d'environnement).
  - Mémorise une empreinte de la page (`fingerprint()` : URL, défilement, DOM, texte visible, champs) ; `unchanged(full_page=False)` dit sans capture ni OCR si cette observation est encore valable (après une analyse complète de la page, un simple défilement ne l'invalide pas), `invalidate()` l'oublie (fait par `goto`, `back`, `reload`).
  - `click`, `hover` et `type_text` défilent automatiquement jusqu'à l'élément ; les éléments collés à l'écran (en-tête fixe) sont repérés (`Element.fixed`).
  - Ancres DOM : chaque box est reliée au nœud qu'elle recouvre (`Element.anchor`, via `elementFromPoint`). `click`, `hover` et `type_text` relisent la position réelle de ce nœud au moment d'agir : un défilement, un décalage de mise en page ou un nœud recréé à l'identique (même balise, même texte) ne faussent plus le clic, sans nouvelle observation. Si le point visé est recouvert (popup), le message de retour le signale. Sans ancre (iframe, canvas, grand conteneur) ou si le nœud a disparu, les coordonnées de la capture sont utilisées.
  - Attend le chargement de la page (`_settle`).
  - Remplace `self.elements`. Les numéros `[id]` ne sont valides que jusqu'à la prochaine observation.
  - Incrémente `self.step`.
  - Sauvegarde `step_NNN.png` dans `log_dir` si défini.
  - Mémorise l'image annotée dans `self.last_annotated`.

- **`describe(max_elements=None, offset=0, include_coords=False, max_chars=None, width=80) -> str`** : sans nouvelle capture, renvoie une ligne d'en-tête `URL: … | Titre: … | N éléments (écran visible)` puis une ligne compacte par élément (`Element.short()`, ex. `[7] icon clic 'Connexion'`, texte tronqué à `width`). Liste tous les éléments cliquables et les textes non cliquables distincts (`listed_elements()`), paginée par `max_elements`/`offset` et bornée à `max_chars` ; la dernière ligne donne l'offset de la suite.

- **`find(text) -> Element | None`** : renvoie le premier élément dont le contenu contient `text` (insensible à la casse), ou `None`.
- **`find_fuzzy(text, cutoff=0.6) -> Element | None`** : recherche floue, pour quand le texte n'est pas exact. Renvoie l'élément le plus ressemblant, si son score atteint `cutoff` (entre 0 et 1), sinon `None`. Ignore la casse et les accents, tolère les fautes de frappe et les mots dans un autre ordre. Un contenu qui contient `text` obtient 1.0.

#### Actions

Les actions qui cherchent un élément lèvent `ValueError` si son `id` n'existe pas dans la dernière observation.

- **`goto(url) -> str`** : ouvre l'URL et attend le DOM. Ajoute `https://` si aucun schéma n'est donné.
- **`back() -> str`** : revient à la page précédente.
- **`reload() -> str`** : recharge la page courante.
- **`click(element_id, double=False) -> str`** : clique au centre de l'élément.
- **`click_xy(x, y, double=False) -> str`** : clique aux coordonnées de la page, en pixels CSS.
- **`hover(element_id) -> str`** : déplace la souris sur l'élément sans cliquer.
- **`type_text(text, element_id=None, clear=False, submit=False, delay_ms=40) -> str`** : saisit le texte au clavier.
  - `element_id` : clique d'abord ce champ.
  - `clear` : vide le champ avant (Ctrl+A puis Retour arrière). Sous macOS, Cmd serait nécessaire.
  - `submit` : appuie sur Entrée après la saisie.
- **`press(key) -> str`** : appuie sur une touche Patchright, par exemple `Enter`, `Escape`, `Tab`, `ArrowDown`, `Control+L`.
- **`scroll(direction="down", amount=600) -> str`** : fait défiler la page de `amount` pixels. `direction` vaut `up`, `down`, `left` ou `right`. Le défilement se fait au centre du viewport. Une direction inconnue ne fait rien.
- **`wait(seconds=1.0) -> str`** : met en pause pendant `seconds` secondes.

#### Accès direct à la page

Pour ce que les actions de haut niveau ne couvrent pas, on accède directement à la page Patchright. Ces méthodes lèvent `RuntimeError` si le navigateur n'est pas lancé.

- **`page` (propriété)** : renvoie l'objet `Page` Patchright sous-jacent. Toute l'API Patchright reste disponible (`agent.page.get_by_role(...)`, `agent.page.wait_for_url(...)`, etc.).
- **`evaluate(script, arg=None) -> Any`** : exécute du JavaScript dans la page et renvoie son résultat, par exemple `agent.evaluate("document.title")`.
- **`locator(selector) -> Locator`** : locator Patchright sur un sélecteur CSS, XPath ou texte, par exemple `agent.locator("#login").fill("bob")`.
- **`html() -> str`** : HTML complet de la page courante.
- **`wait_for(selector, timeout_ms=10000, state="visible")`** : attend qu'un élément atteigne `state` (`visible`, `attached`, `hidden`, `detached`).

> Les éléments trouvés par ces méthodes ne sont pas numérotés et n'entrent pas dans `self.elements`. Les numéros `[id]` restent liés à la dernière `observe()`.

#### Méthodes privées

- **`_viewport() -> (int, int)`** (privée) : taille du viewport en pixels.
- **`_settle(timeout_ms=5000)`** (privée) : laisse démarrer une éventuelle navigation, attend `load`, puis que la page soit stable : DOM inchangé et aucune requête utile depuis `SETTLE_QUIET_MS`, images visibles chargées (au plus `SETTLE_IDLE_MS`). Les requêtes ouvertes depuis plus d'1 s (long-polling, streaming) sont ignorées. Remplace `networkidle`, qui coûtait 0,5 à 1,5 s par observation.
- **`_element(element_id) -> Element`** (privée) : renvoie l'élément de la dernière observation. Lève `ValueError` s'il n'existe pas.

---
