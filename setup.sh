#!/usr/bin/env bash
# VisionScrapper - installation complète depuis un clone du dépôt (Linux / macOS).
#
#   ./setup.sh                    # GPU NVIDIA détecté auto, sinon CPU (macOS : MPS)
#   ./setup.sh --cpu              # forcer PyTorch CPU
#   ./setup.sh --python /chemin/python3.12
#   ./setup.sh --recreate         # refaire le venv de zéro
#   ./setup.sh --no-weights       # sans télécharger les poids (~1,4 Go)
#
# Idempotent : relancer ne refait que ce qui manque.
set -euo pipefail

PY_VERSION="3.12"
PYTHON=""
CPU=0
RECREATE=0
NO_WEIGHTS=0

while [ $# -gt 0 ]; do
    case "$1" in
        --python) PYTHON="$2"; shift 2 ;;
        --cpu) CPU=1; shift ;;
        --recreate) RECREATE=1; shift ;;
        --no-weights) NO_WEIGHTS=1; shift ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "option inconnue : $1" >&2; exit 2 ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
VENV="$ROOT/.venv"
export PYTHONUTF8=1   # accents corrects dans les messages Python (console Windows / Git Bash)

step() { printf '\n\033[36m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31mERREUR : %s\033[0m\n' "$*" >&2; exit 1; }
py_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true; }
venv_python() {
    # .venv/bin/python (Linux, macOS) ou .venv/Scripts/python.exe (Git Bash sous Windows)
    if [ -x "$VENV/bin/python" ]; then echo "$VENV/bin/python"
    elif [ -x "$VENV/Scripts/python.exe" ]; then echo "$VENV/Scripts/python.exe"
    fi
}

# --- 1. Python 3.12
step "Recherche de Python $PY_VERSION"
if [ -z "$PYTHON" ]; then
    for c in "python$PY_VERSION" python3 python; do
        p="$(command -v "$c" 2>/dev/null || true)"
        # ignorer le Python du .venv lui-même (venv activé dans ce terminal)
        case "$p" in ""|"$VENV"/*) continue ;; esac
        if [ "$(py_version "$p")" = "$PY_VERSION" ]; then PYTHON="$p"; break; fi
    done
    if [ -z "$PYTHON" ] && command -v py >/dev/null 2>&1; then     # lanceur py (Git Bash sous Windows)
        PYTHON="$(py "-$PY_VERSION" -c 'import sys; print(sys._base_executable)' 2>/dev/null | tr -d '\r' || true)"
    fi
fi
[ -n "$PYTHON" ] || fail "Python $PY_VERSION introuvable. L'installer (Debian/Ubuntu : sudo apt install python3.12 python3.12-venv ; Arch : pyenv / uv ; macOS : brew install python@3.12) puis relancer, ou passer --python <chemin>."
V="$(py_version "$PYTHON")"
[ "$V" = "$PY_VERSION" ] || echo "Attention : $PYTHON est en Python $V (testé avec $PY_VERSION ; 3.13+ : torch/paddle instables)"
echo "Python : $PYTHON ($V)"

# --- 2. venv
step "Environnement virtuel .venv"
VPY="$(venv_python)"
if [ -n "$VPY" ] && [ "$RECREATE" = 0 ] && [ "$(py_version "$VPY")" != "$V" ]; then
    echo ".venv est en Python $(py_version "$VPY") : recréation en $V"; RECREATE=1
fi
if [ "$RECREATE" = 1 ] && [ -d "$VENV" ]; then rm -rf "$VENV"; fi
if [ -z "$(venv_python)" ]; then
    "$PYTHON" -m venv "$VENV" || fail "création du venv impossible (Debian/Ubuntu : sudo apt install python$PY_VERSION-venv)"
fi
VPY="$(venv_python)"
"$VPY" -m pip install --upgrade pip --quiet

# --- 3. PyTorch
step "PyTorch"
GPU=0
if [ "$CPU" = 0 ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then GPU=1; fi
HAS_TORCH=0
if "$VPY" -c 'import torch' >/dev/null 2>&1; then
    HAS_TORCH=1
    if [ "$GPU" = 1 ] && ! "$VPY" -c 'import torch, sys; sys.exit(not torch.cuda.is_available())' >/dev/null 2>&1; then
        echo "torch installé sans CUDA alors qu'un GPU est présent : réinstallation"; HAS_TORCH=0
    fi
fi
if [ "$HAS_TORCH" = 0 ]; then
    if [ "$(uname -s)" = "Darwin" ]; then
        echo "macOS : torch PyPI (MPS / CPU)"
        "$VPY" -m pip install --quiet torch torchvision || fail "installation de PyTorch impossible"
    elif [ "$GPU" = 1 ]; then
        # du plus récent au plus ancien : le premier compatible avec ce Python / ce pilote est retenu
        ok=0
        for cu in cu130 cu128 cu126; do
            echo "GPU NVIDIA détecté : torch $cu"
            if "$VPY" -m pip install --quiet --force-reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$cu"; then ok=1; break; fi
        done
        [ "$ok" = 1 ] || fail "installation de PyTorch CUDA impossible (relancer avec --cpu pour la version CPU)"
    else
        echo "Pas de GPU NVIDIA (ou --cpu) : torch CPU"
        "$VPY" -m pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu \
            || fail "installation de PyTorch impossible"
    fi
fi
"$VPY" -c 'import torch; print("torch", torch.__version__, "| cuda :", torch.cuda.is_available())'

# --- 4. Dépendances
step "Dépendances (requirements.txt)"
"$VPY" -m pip install --quiet --prefer-binary -r "$ROOT/requirements.txt" || fail "installation de requirements.txt"
"$VPY" -m pip check || fail "dépendances incohérentes (pip check)"

# --- 5. OmniParser
step "OmniParser"
if [ ! -f "$ROOT/OmniParser/util/utils.py" ]; then
    command -v git >/dev/null 2>&1 || fail "git introuvable (nécessaire pour cloner OmniParser)"
    git clone --depth 1 https://github.com/microsoft/OmniParser.git "$ROOT/OmniParser" || fail "clonage d'OmniParser"
else
    echo "OmniParser déjà cloné"
fi
OMNI_ARGS=()
[ "$NO_WEIGHTS" = 1 ] && OMNI_ARGS+=(--no-weights)
"$VPY" "$ROOT/setup_omniparser.py" "${OMNI_ARGS[@]+"${OMNI_ARGS[@]}"}" || fail "préparation d'OmniParser"

# --- 6. .env
step "Configuration .env"
if [ ! -f "$ROOT/.env" ]; then
    cp "$ROOT/.env.example" "$ROOT/.env"
    echo ".env créé depuis .env.example : à compléter (clés API, identifiants)"
else
    echo ".env déjà présent (non modifié)"
fi

# --- 7. Vérification
step "Vérification"
"$VPY" -c 'import browser_agent, jev_agent, mcp_server; print("imports OK")' || fail "import des modules du projet"

printf '\n\033[32mInstallation terminée.\033[0m\n'
echo "Activer le venv : source .venv/bin/activate"
echo "Tester          : .venv/bin/python jev_agent.py \"Cherche patchright\" duckduckgo.com --max-steps 15"
echo "Serveur MCP     : .venv/bin/python mcp_server.py"
