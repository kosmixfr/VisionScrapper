# VisionScrapper - installation complète depuis un clone du dépôt (Windows).
#
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1            # GPU NVIDIA détecté auto, sinon CPU
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Cpu       # forcer PyTorch CPU
#   .\setup.ps1 -Python "C:\chemin\python.exe"                      # interpréteur 3.12 précis
#   .\setup.ps1 -Recreate                                           # refaire le venv de zéro
#   .\setup.ps1 -NoWeights                                          # sans télécharger les poids (~1,4 Go)
#
# Idempotent : relancer ne refait que ce qui manque.
param(
    [string]$Python = "",
    [switch]$Cpu,
    [switch]$Recreate,
    [switch]$NoWeights
)

# "Continue" : sous Windows PowerShell 5.1, "Stop" transforme la moindre sortie stderr d'un exécutable
# (warnings de pip...) en erreur fatale ; les codes de retour sont vérifiés explicitement par Run
$ErrorActionPreference = "Continue"
$Root = $PSScriptRoot
Set-Location $Root
$PyVersion = "3.12"
$Venv = Join-Path $Root ".venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$env:PYTHONUTF8 = "1"   # accents corrects dans les messages Python

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "ERREUR : $msg" -ForegroundColor Red; exit 1 }
# fonctions simples (sans param()) : $args transmet tel quel "-m", "-c"... à l'exécutable
function Run {
    # lance une commande native et s'arrête si elle échoue
    $exe = $args[0]; $rest = @($args | Select-Object -Skip 1)
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { Fail "échec ($LASTEXITCODE) : $exe $($rest -join ' ')" }
}
function Test-Native {
    # vrai si la commande native réussit (sortie masquée)
    $exe = $args[0]; $rest = @($args | Select-Object -Skip 1)
    & $exe @rest *> $null
    return ($LASTEXITCODE -eq 0)
}
function Get-PyVersion($exe) {
    $v = & $exe -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -eq 0) { return "$v".Trim() }
    return $null
}

# --- 1. Python 3.12
Step "Recherche de Python $PyVersion"
if (-not $Python) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        # _base_executable : le Python installé, même si un venv est activé dans ce terminal
        $found = & py "-$PyVersion" -c "import sys; print(sys._base_executable)" 2>$null
        if ($LASTEXITCODE -eq 0) { $Python = "$found".Trim() }
    }
    if (-not $Python) {
        foreach ($c in "python$PyVersion", "python", "python3") {
            $cmd = Get-Command $c -ErrorAction SilentlyContinue
            # ignorer le Python du .venv lui-même (venv activé dans ce terminal)
            if (-not $cmd -or $cmd.Source.StartsWith($Venv, [StringComparison]::OrdinalIgnoreCase)) { continue }
            if ((Get-PyVersion $cmd.Source) -eq $PyVersion) { $Python = $cmd.Source; break }
        }
    }
}
if (-not $Python) {
    Fail "Python $PyVersion introuvable. L'installer (https://www.python.org/downloads/ ou ``winget install Python.Python.3.12``) puis relancer, ou passer -Python <chemin>."
}
$v = Get-PyVersion $Python
if ($v -ne $PyVersion) { Write-Host "Attention : $Python est en Python $v (testé avec $PyVersion ; 3.13+ : torch/paddle instables)" -ForegroundColor Yellow }
Write-Host "Python : $Python ($v)"

# --- 2. venv
Step "Environnement virtuel .venv"
if ((Test-Path $VenvPy) -and -not $Recreate) {
    $cur = Get-PyVersion $VenvPy
    if ($cur -ne $v) { Write-Host ".venv est en Python $cur : recréation en $v"; $Recreate = $true }
}
if ($Recreate -and (Test-Path $Venv)) {
    try { Remove-Item -Recurse -Force $Venv -Confirm:$false -ErrorAction Stop }
    catch { Fail "impossible de supprimer .venv (fichier ouvert ? fermer l'IDE / les terminaux qui l'utilisent) : $_" }
}
if (-not (Test-Path $VenvPy)) { Run $Python -m venv $Venv }
Run $VenvPy -m pip install --upgrade pip --quiet

# --- 3. PyTorch
Step "PyTorch"
$hasTorch = Test-Native $VenvPy -c "import torch"
$gpu = (-not $Cpu) -and [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and (Test-Native nvidia-smi -L)
if ($hasTorch) {
    $cudaOk = (& $VenvPy -c "import torch; print(torch.cuda.is_available())" 2>$null) -match "True"
    if ($gpu -and -not $cudaOk) { Write-Host "torch installé sans CUDA alors qu'un GPU est présent : réinstallation"; $hasTorch = $false }
}
if (-not $hasTorch) {
    if ($gpu) {
        # du plus récent au plus ancien : le premier compatible avec ce Python est retenu
        $ok = $false
        foreach ($cu in "cu130", "cu128", "cu126") {
            Write-Host "GPU NVIDIA détecté : torch $cu"
            & $VenvPy -m pip install --quiet --force-reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$cu"
            if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        }
        if (-not $ok) { Fail "installation de PyTorch CUDA impossible (relancer avec -Cpu pour la version CPU)" }
    } else {
        Write-Host "Pas de GPU NVIDIA (ou -Cpu) : torch CPU"
        Run $VenvPy -m pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu
    }
}
& $VenvPy -c "import torch; print('torch', torch.__version__, '| cuda :', torch.cuda.is_available())"

# --- 4. Dépendances
Step "Dépendances (requirements.txt)"
Run $VenvPy -m pip install --quiet --prefer-binary -r (Join-Path $Root "requirements.txt")
Run $VenvPy -m pip check

# --- 5. OmniParser
Step "OmniParser"
if (-not (Test-Path (Join-Path $Root "OmniParser\util\utils.py"))) {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "git introuvable (nécessaire pour cloner OmniParser)" }
    Run git clone --depth 1 https://github.com/microsoft/OmniParser.git (Join-Path $Root "OmniParser")
} else { Write-Host "OmniParser déjà cloné" }
$omniArgs = @((Join-Path $Root "setup_omniparser.py"))
if ($NoWeights) { $omniArgs += "--no-weights" }
Run $VenvPy @omniArgs

# --- 6. .env
Step "Configuration .env"
if (-not (Test-Path (Join-Path $Root ".env"))) {
    Copy-Item (Join-Path $Root ".env.example") (Join-Path $Root ".env")
    Write-Host ".env créé depuis .env.example : à compléter (clés API, identifiants)"
} else { Write-Host ".env déjà présent (non modifié)" }

# --- 7. Vérification
Step "Vérification"
Run $VenvPy -c "import browser_agent, jev_agent, mcp_server; print('imports OK')"

Write-Host "`nInstallation terminée." -ForegroundColor Green
Write-Host "Activer le venv : .\.venv\Scripts\Activate.ps1"
Write-Host "Tester          : .\.venv\Scripts\python.exe jev_agent.py `"Cherche patchright`" duckduckgo.com --max-steps 15"
Write-Host "Serveur MCP     : .\.venv\Scripts\python.exe mcp_server.py"
