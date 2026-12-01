# automatedBot

Agent navigateur pour une IA : **Camoufox** pilote le navigateur (Firefox furtif), **OmniParser** (YOLO + Florence-2 + OCR) transforme l'écran en liste numérotée d'éléments cliquables. Voir [browser_agent.md](browser_agent.md) pour l'API.

## 1. Prérequis système

- Linux / macOS / Windows, ~10 Go d'espace disque (PyTorch, modèles, navigateur)
- **Python 3.10 – 3.12 recommandé** (le projet a été développé avec 3.14, mais `torch`, `paddlepaddle` et `ultralytics` supportent mal les versions très récentes ; en cas d'échec d'installation, utiliser 3.12)
- `git`
- Optionnel : GPU NVIDIA + pilotes CUDA (beaucoup plus rapide ; sinon le CPU est utilisé automatiquement)

## 2. Installation

```bash
git clone <url-du-depot> automatedBot
cd automatedBot

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install --upgrade pip
```

### PyTorch

Choisir la commande adaptée sur <https://pytorch.org/get-started/locally/>. Exemples :

```bash
# CPU uniquement
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU NVIDIA (CUDA 12.x)
pip install torch torchvision
```

### OmniParser (dépôt tiers, non versionné)

Le dossier `OmniParser/` est ignoré par git : il faut le cloner à côté de `browser_agent.py`.

```bash
git clone https://github.com/microsoft/OmniParser.git OmniParser
```

### Dépendances Python

```bash
pip install camoufox pillow numpy==1.26.4 opencv-python opencv-python-headless \
    easyocr supervision==0.18.0 ultralytics==8.3.70 transformers \
    huggingface_hub accelerate timm einops==0.8.0 dill openai==1.3.5
```

> `OmniParser/requirements.txt` contient aussi des paquets inutiles ici (gradio, azure, boto3, pyautogui…) : inutile de l'installer en entier.

### Navigateur Camoufox

```bash
python -m camoufox fetch
```

Télécharge le binaire Firefox patché de Camoufox. Sous Linux, si des bibliothèques manquent (GTK, etc.), installer les paquets système correspondants (ex. Arch : `sudo pacman -S gtk3 libxt`; Debian/Ubuntu : `sudo apt install libgtk-3-0 libx11-xcb1 libasound2`).

### Poids des modèles OmniParser

À placer dans `OmniParser/weights/` :

```
OmniParser/weights/
├── icon_detect_v3/model.pt              # détection des icônes (YOLO)
└── icon_caption_florence/
    ├── config.json
    ├── generation_config.json
    └── model.safetensors                # légendes des icônes (Florence-2)
```

Téléchargement depuis Hugging Face (modèles officiels `microsoft/OmniParser-v2.0`) :

```bash
pip install -U "huggingface_hub[cli]"
hf download microsoft/OmniParser-v2.0 --local-dir OmniParser/weights
# Le dépôt nomme les dossiers icon_detect et icon_caption ; les renommer :
mv OmniParser/weights/icon_detect  OmniParser/weights/icon_detect_v3
mv OmniParser/weights/icon_caption OmniParser/weights/icon_caption_florence
```

> Vérifie que les noms de dossiers finaux correspondent exactement à l'arborescence ci-dessus : le code les référence en dur (`icon_detect_v3`, `icon_caption_florence`). Si `icon_caption_florence` ne contient pas de `config.json` ou de code Florence-2, le chargement échouera ; reprends alors les fichiers du dépôt `microsoft/OmniParser-v2.0` (dossier `icon_caption`).

### OCR (optionnel : PaddleOCR)

EasyOCR (installé ci-dessus) est le moteur par défaut. Pour PaddleOCR :

```bash
pip install paddlepaddle paddleocr      # ou paddlepaddle-gpu
```

puis `OCR_ENGINE=paddleocr` dans `.env`.

## 3. Configuration (`.env`)

Créer un fichier `.env` à la racine (ignoré par git) :

```env
# Identifiants pour demo_browser_agent.py (compte Instagram de test)
INSTA_EMAIL=ton_email
INSTA_PASSWORD=ton_mot_de_passe

# Réglages optionnels
BOX_THRESHOLD=0.05     # seuil de confiance YOLO (plus haut = moins de boîtes, plus rapide)
DEVICE=                # cuda | cpu | vide = automatique
OCR_ENGINE=easyocr     # easyocr | paddleocr
PADDLE_REC_BATCH=6     # lots de reconnaissance PaddleOCR (6 = le plus rapide sur CPU)
MAX_TILES=15           # nb max d'écrans analysés par observe()
```

Une variable déjà définie dans le shell est prioritaire sur le `.env`.

## 4. Vérifier l'installation

```bash
python demo_browser_agent.py --headless   # ouvre Wikipédia, tape « Firefox », fait défiler
```

Les captures et résultats sont écrits dans `out/agent/`. Autres scripts :

| Script | Rôle |
|---|---|
| `demo_browser_agent.py` | Démo de `BrowserAgent` (sans LLM) |
| `demo_instagram.py` | Test d'OmniParser sur une capture Instagram |
| `bench_instagram.py` | Benchmark des étapes (OCR, détection, légendes) |

## 5. Utilisation

```python
from browser_agent import BrowserAgent

with BrowserAgent() as agent:
    agent.goto("https://example.com")
    print(agent.observe())
    agent.click(7)
```

## 6. Serveur MCP (opencode, Claude Code…)

`mcp_server.py` expose `BrowserAgent` en serveur MCP (stdio) pour qu'une IA navigue sur internet : `browser_goto`, `browser_observe`, `browser_click`, `browser_type`, `browser_press`, `browser_scroll`, `browser_read_text`, `browser_screenshot`, `browser_find`, `browser_evaluate`… Le navigateur se lance au premier appel et reste ouvert.

```bash
pip install mcp
```

Dans `~/.config/opencode/opencode.json` :

```json
"mcp": {
  "browser-agent": {
    "type": "local",
    "command": ["/chemin/vers/.venv/bin/python", "/chemin/vers/automatedBot/mcp_server.py"],
    "enabled": true,
    "timeout": 30000
  }
}
```

Variables : `MCP_HEADLESS=1` (sans fenêtre, défaut 0), `MCP_WINDOW=1280x800`, `MCP_LOCALE=fr-FR`, `MCP_IMAGE_MAX=1600` (hauteur max des images renvoyées).

## Dépannage

- **`ModuleNotFoundError: util`** : le dossier `OmniParser/` est absent ou mal placé (doit être à côté de `browser_agent.py`).
- **Erreur de poids / `model.pt` introuvable** : vérifier l'arborescence `OmniParser/weights/` ci-dessus.
- **Lent** : utiliser un GPU, ou augmenter `BOX_THRESHOLD`, réduire `MAX_TILES`.
- **Camoufox ne démarre pas** : relancer `python -m camoufox fetch` et installer les bibliothèques système manquantes.
