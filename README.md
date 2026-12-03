# automatedBot

Agent navigateur pour une IA : **Patchright** (Playwright patché anti-détection) pilote le navigateur Chromium de l'utilisateur (Chrome, Edge, Brave…, ou **Camoufox** en option), **OmniParser** (YOLO + Florence-2 + OCR) transforme l'écran en liste numérotée d'éléments cliquables. Voir [browser_agent.md](browser_agent.md) pour l'API.

## 1. Prérequis système

- Linux / macOS / Windows, ~10 Go d'espace disque (PyTorch, modèles, navigateur)
- **Python 3.12** (sous 3.15, `torch` plante dès que plusieurs threads l'utilisent et `paddlepaddle` n'existe pas)
- `git`
- Optionnel : GPU NVIDIA + pilotes CUDA (beaucoup plus rapide ; sinon le CPU est utilisé automatiquement)

## 2. Installation

### Automatique (recommandé)

Depuis le clone du dépôt :

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

```bash
# Linux / macOS
./setup.sh
```

Le script trouve Python 3.12, crée `.venv`, installe PyTorch (CUDA si un GPU NVIDIA est détecté, sinon CPU) et `requirements.txt`, clone OmniParser, le patche (`setup_omniparser.py` : OCR chargés à la demande), télécharge les poids (~1,4 Go) et crée `.env` depuis `.env.example`. Relancer ne refait que ce qui manque. Options : `-Cpu` / `--cpu`, `-Python <chemin>` / `--python <chemin>`, `-Recreate` / `--recreate`, `-NoWeights` / `--no-weights`.

### Manuelle

Les étapes ci-dessous détaillent ce que fait le script.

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

# GPU NVIDIA (CUDA 13)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

### OmniParser (dépôt tiers, non versionné)

Le dossier `OmniParser/` est ignoré par git : il faut le cloner à côté de `browser_agent.py`.

```bash
git clone https://github.com/microsoft/OmniParser.git OmniParser
```

### Dépendances Python

```bash
pip install --prefer-binary -r requirements.txt
python setup_omniparser.py     # patche OmniParser/util/utils.py et télécharge les poids
```

> `OmniParser/requirements.txt` contient aussi des paquets inutiles ici (gradio, azure, boto3, pyautogui…) : inutile de l'installer en entier.

### Navigateur

Par défaut, l'agent pilote le **navigateur Chromium déjà installé** (Chrome, Edge, Brave, Chromium, Vivaldi) : le navigateur par défaut s'il est basé sur Chromium, sinon le premier trouvé. Rien à télécharger. Sans navigateur Chromium installé : `python -m patchright install chromium`.

| Variable | Défaut | Rôle |
|---|---|---|
| `BROWSER` | `chromium` | `chromium` ou `camoufox` |
| `BROWSER_PATH` | auto | Exécutable à utiliser (ex. `C:\Program Files\Google\Chrome\Application\chrome.exe`) |
| `BROWSER_PROFILE` | `.browser-profile/` | Profil dédié et persistant (connexions gardées d'une session à l'autre), ou `default` pour votre profil habituel (voir ci-dessous) |
| `BROWSER_CDP_URL` | vide | Se brancher sur un navigateur déjà ouvert au lieu d'en lancer un (voir ci-dessous) |

#### Votre profil habituel (`BROWSER_PROFILE=default`)

L'agent travaille alors dans **votre** navigateur, avec vos connexions, vos cookies et vos extensions, même si vos fenêtres sont ouvertes. Un profil ne pouvant être ouvert que par un seul processus, l'agent ne lance pas un second navigateur : il se branche sur celui qui est ouvert (et le lance normalement s'il est fermé), ouvre son propre onglet et ne ferme que celui-ci.

Une fois pour toutes, dans le navigateur : ouvrir `brave://inspect/#remote-debugging` (`chrome://…` sous Chrome, `edge://…` sous Edge) et autoriser le débogage à distance. À chaque démarrage du serveur MCP, le navigateur demande d'autoriser la connexion : cliquer **Autoriser**.

> L'IA a alors accès à tout le profil (onglets, cookies, sessions connectées). Un chemin vers le dossier de données (ex. `…\Brave-Browser\User Data` ou `…\User Data\Default`) équivaut à `default`.

#### Navigateur lancé à la main

Pour piloter un navigateur lancé avec un port de débogage et un profil à part, utiliser `BROWSER_CDP_URL=http://localhost:9222` (l'agent ouvre son propre onglet et ne ferme pas le navigateur) :

```powershell
& "C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe" --remote-debugging-port=9222 --user-data-dir="$env:LOCALAPPDATA\brave-agent"
```

#### Camoufox (optionnel)

```bash
pip install camoufox
python -m camoufox fetch
```

Puis `BROWSER=camoufox`. Télécharge le binaire Firefox patché de Camoufox. Sous Linux, si des bibliothèques manquent (GTK, etc.), installer les paquets système correspondants (ex. Arch : `sudo pacman -S gtk3 libxt`; Debian/Ubuntu : `sudo apt install libgtk-3-0 libx11-xcb1 libasound2`).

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

EasyOCR est le moteur par défaut. PaddleOCR est installé par `requirements.txt` (`paddlepaddle==2.6.2` : la 3.x casse `paddleocr` 2.x) ; l'activer avec `OCR_ENGINE=paddleocr` dans `.env`.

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

Variables : `BROWSER*` (voir [Navigateur](#navigateur)), `MCP_HEADLESS=1` (sans fenêtre, défaut 0), `MCP_WINDOW=1280x800`, `MCP_LOCALE=fr-FR`, `MCP_IMAGE_MAX=1600` (hauteur max des images renvoyées).

## 7. Documents de l'ENT CESI

`cesi_scraper.py` se connecte à ent.cesi.fr avec `BrowserAgent`, parcourt le site et télécharge les documents (dossiers de synthèse, plannings, règlements, chartes…). Il pilote la page par le DOM : OmniParser et ses modèles ne sont pas chargés.

Ajouter `CESI_EMAIL` et `CESI_PASSWORD` dans `.env`, puis :

```bash
python cesi_scraper.py              # résultat dans out/cesi/{notes,documents}/
python cesi_scraper.py --visible    # avec fenêtre
python cesi_scraper.py --out ~/Documents/cesi --max-pages 200
```

Relancer le script ne réécrit que les fichiers nouveaux ou modifiés. Moodle (moodle.cesi.fr) n'est pas parcouru.

## Dépannage

- **`ModuleNotFoundError: util`** : le dossier `OmniParser/` est absent ou mal placé (doit être à côté de `browser_agent.py`).
- **Erreur de poids / `model.pt` introuvable** : vérifier l'arborescence `OmniParser/weights/` ci-dessus.
- **Lent** : utiliser un GPU, ou augmenter `BOX_THRESHOLD`, réduire `MAX_TILES`.
- **« Débogage à distance inactif sur le profil… »** (`BROWSER_PROFILE=default`) : activer le débogage à distance sur `brave://inspect/#remote-debugging`, puis relancer l'action. Si rien ne se passe, une demande « Autoriser » attend sans doute dans la fenêtre du navigateur.
- **Le navigateur Chromium ne démarre pas** : fermer les fenêtres restées ouvertes sur `.browser-profile/` (profil verrouillé), ou choisir un autre exécutable avec `BROWSER_PATH`.
- **Camoufox ne démarre pas** : relancer `python -m camoufox fetch` et installer les bibliothèques système manquantes.
