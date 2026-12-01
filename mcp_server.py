"""Serveur MCP (stdio) exposant BrowserAgent : une IA peut naviguer sur internet.

Le navigateur (par défaut le Chromium de l'utilisateur : Chrome, Edge, Brave… piloté par
Playwright ; BROWSER=camoufox pour Camoufox) est lancé à la première action et reste ouvert
entre les appels.
Toutes les opérations Playwright passent par un thread unique (l'API sync de Playwright est
liée au thread qui l'a démarrée).

Usage :
    OmniParser/.venv/bin/python mcp_server.py

Variables d'environnement (en plus de celles de browser_agent.py) :
    MCP_HEADLESS=1        navigateur sans fenêtre (défaut : 0, fenêtre visible)
    MCP_WINDOW=1280x800   taille du viewport
    MCP_LOCALE=fr-FR      langue du navigateur
    MCP_IMAGE_MAX=1600    hauteur max (px) des images renvoyées par observe(with_image=True)
    MCP_MAX_ELEMENTS=60   nombre max d'éléments listés par browser_observe (pagination par offset)
    MCP_MAX_CHARS=4000    taille max (caractères) d'une sortie de browser_observe
    MCP_COORDS=0          1 = affiche les positions @ (x, y) des éléments
    MCP_MAX_LINKS=50      nombre max de liens listés par browser_links

Navigateur (lues par browser_agent.py) :
    BROWSER=chromium      chromium (défaut) | camoufox
    BROWSER_PATH=         exécutable Chromium ; vide = navigateur par défaut s'il est Chromium,
                          sinon Chrome / Edge / Brave / Chromium / Vivaldi installé
    BROWSER_PROFILE=      profil persistant (défaut : .browser-profile/ à côté du script) ;
                          default = profil habituel (branchement sur le navigateur ouvert)
    BROWSER_CDP_URL=      ex. http://localhost:9222 : se brancher sur un navigateur déjà ouvert
"""
from __future__ import annotations

import asyncio
import io
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlparse

# stdout transporte le protocole MCP : tout print() (browser_agent, OmniParser, torch…) doit
# aller sur stderr. On garde une copie du vrai stdout pour le transport, puis fd 1 -> stderr
# (attrape aussi les écritures C des bibliothèques natives).
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import anyio  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp.server.mcpserver.utilities.types import Image  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402

from browser_agent import BrowserAgent  # noqa: E402

_w, _h = (int(v) for v in os.environ.get("MCP_WINDOW", "1280x800").lower().split("x"))
HEADLESS = os.environ.get("MCP_HEADLESS", "0").strip().lower() in ("1", "true", "yes")
LOCALE = os.environ.get("MCP_LOCALE", "fr-FR")
IMAGE_MAX = int(os.environ.get("MCP_IMAGE_MAX", "1600"))
MAX_ELEMENTS = int(os.environ.get("MCP_MAX_ELEMENTS", "60"))
MAX_CHARS = int(os.environ.get("MCP_MAX_CHARS", "4000"))
COORDS = os.environ.get("MCP_COORDS", "0").strip().lower() in ("1", "true", "yes")
MAX_LINKS = int(os.environ.get("MCP_MAX_LINKS", "50"))
# place laissée au compteur de taille ajouté en fin de sortie
_SIZE_TAG = 30

INSTRUCTIONS = """Navigateur web piloté par vision (Chromium/Camoufox + OmniParser).
Boucle de travail :
1. browser_goto(url) pour ouvrir une page (rapide, sans analyse visuelle).
2. browser_observe() : liste numérotée des éléments de l'ÉCRAN VISIBLE, ex. `[7] icon clic 'Connexion'`
   (au plus 60 lignes ; offset=60 pour la suite). full_page=True analyse toute la page : lent et verbeux,
   à réserver aux cas où scroll + observe ne suffit pas.
3. Agir par numéro : browser_click(7), browser_type(text, element_id=3, submit=True), browser_scroll…
   click/hover/type défilent tout seuls jusqu'à l'élément.
4. Les numéros [id] ne valent que pour la DERNIÈRE observation. Après une action, passe observe=true
   (ou rappelle browser_observe) : si la page n'a pas changé, la réponse est un court
   « Page inchangée » et les [id] restent valides ; sinon l'écran est réanalysé.
Pour économiser le contexte, préfère :
- browser_find(text) pour retrouver un élément par son texte dans la dernière observation ;
- browser_links(pattern) pour les liens (texte + href), y compris hors écran ou dans les menus ;
  toujours avec un motif (ex. "pdf|document") sur les pages chargées ;
- browser_download(url, path) pour enregistrer un fichier (PDF...) avec la session du navigateur.
with_image=True joint une capture (coûteux : ~1,5 à 3k tokens) : seulement si le texte ne suffit pas.
Fermer les popups (cookies…) avant d'observer."""

mcp = MCPServer("browser-agent", instructions=INSTRUCTIONS)

_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser")
_agent: BrowserAgent | None = None


def _get_agent() -> BrowserAgent:
    """Renvoie l'agent, en lançant le navigateur au premier appel (ou s'il a été fermé)."""
    global _agent
    if _agent is not None:
        try:
            if _agent.page.is_closed():  # onglet ou fenêtre fermé par l'utilisateur ?
                raise RuntimeError("page fermée")
        except Exception:
            _agent.close()
            _agent = None
    if _agent is None:
        _agent = BrowserAgent(headless=HEADLESS, window=(_w, _h), locale=LOCALE).start()
    return _agent


async def _run(fn, *args, **kwargs):
    """Exécute `fn(agent, ...)` dans le thread du navigateur ; l'erreur est renvoyée lisible à l'IA."""
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(_exec, lambda: fn(_get_agent(), *args, **kwargs))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}") from e


def _png(img, max_h: int = IMAGE_MAX, max_w: int = 1280) -> Image:
    """Image PIL -> Image MCP (PNG), réduite pour rester raisonnable en tokens."""
    img = img.convert("RGB")
    if img.height > max_h:
        img = img.crop((0, 0, img.width, max_h))
    if img.width > max_w:
        img = img.resize((max_w, round(img.height * max_w / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return Image(data=buf.getvalue(), format="png")


def _sized(text: str) -> str:
    """Ajoute à la sortie un compteur de taille, ex. `[~3.2k caractères]`, pour rendre son coût visible."""
    n = len(text)
    # sur la dernière ligne : ne compte pas dans les plafonds de lignes
    return f"{text} [~{n / 1000:.1f}k caractères]" if n >= 1000 else f"{text} [{n} caractères]"


def _observation(agent: BrowserAgent, full_page: bool = False, max_elements: int = MAX_ELEMENTS,
                 offset: int = 0, include_coords: bool = COORDS, force: bool = False,
                 max_chars: int = MAX_CHARS) -> str:
    """Liste des éléments, en réutilisant la dernière observation si la page n'a pas changé.

    Page inchangée (même URL, défilement, DOM et texte visible) : pas de capture ni d'OCR ; à
    offset=0 un message court suffit (les [id] déjà reçus restent valides), sinon la page
    demandée est tirée de la liste en mémoire. force=True réanalyse dans tous les cas.
    """
    opts = dict(max_elements=max_elements, offset=offset, include_coords=include_coords,
                max_chars=max_chars - _SIZE_TAG)
    if not force and agent.unchanged(full_page):
        print(f"[cache] page inchangée, {len(agent.elements)} éléments réutilisés")
        if offset == 0:
            return (f"Page inchangée ({len(agent.elements)} éléments, IDs toujours valides) | "
                    f"URL: {agent.page.url}")
        return agent.describe(**opts)
    return agent.observe(full_page=full_page, **opts)


def _after(agent: BrowserAgent, msg: str, observe: bool) -> str:
    """Message d'action + URL courante ; avec observe, la liste des éléments de l'écran visible
    (sans nouvelle analyse si la page n'a pas changé depuis la dernière observation)."""
    if observe:            # une ligne de moins pour le message d'action
        return _sized(f"{msg}\n{_observation(agent, max_elements=MAX_ELEMENTS - 1)}")
    return f"{msg}\nURL: {agent.page.url}"


# --------------------------------------------------------------------------- outils
@mcp.tool(structured_output=False)
async def browser_goto(url: str, observe: bool = False) -> str:
    """Ouvre une URL (https:// ajouté si absent) et renvoie l'URL finale.

    observe=True ajoute l'analyse de l'écran visible. Sinon, appelle browser_observe() ensuite.
    """
    return await _run(lambda a: _after(a, a.goto(url), observe))


@mcp.tool(structured_output=False)
async def browser_observe(full_page: bool = False, with_image: bool = False,
                          max_elements: int = MAX_ELEMENTS, offset: int = 0,
                          include_coords: bool = COORDS, force: bool = False,
                          max_chars: int = MAX_CHARS) -> list:
    """Analyse la page et renvoie la liste numérotée des éléments ([id], type, cliquable, texte).

    full_page : False (défaut) = écran visible seulement ; True = défile et analyse toute la page
      (lent et verbeux : préférer browser_scroll puis observe, browser_find ou browser_links).
    max_elements, offset : pagination ; max_elements = nombre max de lignes renvoyées (60 par
      défaut, en-tête compris) ; la dernière ligne donne l'offset de la suite.
      Textes en double non cliquables masqués, textes tronqués à 80 caractères.
    include_coords : ajoute la position @ (x, y) de chaque élément (inutile pour cliquer par [id]).
    with_image : joint la capture annotée (numéros dessinés) ; coûteux, ~1,5 à 3k tokens.
    force : réanalyse même si la page n'a pas changé (sinon réponse courte « Page inchangée »).
    max_chars : taille max de la sortie texte.
    Les [id] ne restent valides que jusqu'à la prochaine observation qui réanalyse la page.
    """
    def go(a: BrowserAgent):
        text = _sized(_observation(a, full_page, max_elements, offset, include_coords, force, max_chars))
        return [text, _png(a.last_annotated)] if with_image else [text]
    return await _run(go)




@mcp.tool(structured_output=False)
async def browser_find(text: str) -> str:
    """Cherche un élément par son texte dans la dernière observation (exact puis approximatif)."""
    def go(a: BrowserAgent):
        el = a.find(text) or a.find_fuzzy(text)
        return el.line() if el else f"Aucun élément ne correspond à {text!r} (observe d'abord ?)"
    return await _run(go)


@mcp.tool(structured_output=False)
async def browser_click(element_id: int, double: bool = False, observe: bool = False) -> str:
    """Clique l'élément [element_id] de la dernière observation."""
    return await _run(lambda a: _after(a, a.click(element_id, double=double), observe))





@mcp.tool(structured_output=False)
async def browser_hover(element_id: int, observe: bool = False) -> str:
    """Survole l'élément [element_id] (menus déroulants, infobulles)."""
    return await _run(lambda a: _after(a, a.hover(element_id), observe))




@mcp.tool(structured_output=False)
async def browser_type(text: str, element_id: int | None = None, clear: bool = False,
                       submit: bool = False, observe: bool = False) -> str:
    """Tape du texte au clavier.

    element_id : clique d'abord ce champ (sinon tape dans le champ qui a le focus).
    clear : vide le champ avant. submit : appuie sur Entrée après.
    """
    return await _run(lambda a: _after(
        a, a.type_text(text, element_id=element_id, clear=clear, submit=submit), observe))




@mcp.tool(structured_output=False)
async def browser_press(key: str, observe: bool = False) -> str:
    """Appuie sur une touche : Enter, Escape, Tab, ArrowDown, Backspace, Control+A, etc."""
    return await _run(lambda a: _after(a, a.press(key), observe))




@mcp.tool(structured_output=False)
async def browser_scroll(direction: str = "down", amount: int = 600, observe: bool = False) -> str:
    """Fait défiler la page : direction = up, down, left ou right ; amount en pixels."""
    return await _run(lambda a: _after(a, a.scroll(direction, amount), observe))



@mcp.tool(structured_output=False)
async def browser_back(observe: bool = False) -> str:
    """Revient à la page précédente."""
    return await _run(lambda a: _after(a, a.back(), observe))




@mcp.tool(structured_output=False)
async def browser_reload(observe: bool = False) -> str:
    """Recharge la page."""
    return await _run(lambda a: _after(a, a.reload(), observe))


@mcp.tool(structured_output=False)
async def browser_wait(seconds: float = 1.0, observe: bool = False) -> str:
    """Attend `seconds` secondes (chargement lent, animation)."""
    return await _run(lambda a: _after(a, a.wait(min(seconds, 30.0)), observe))



def _link_hints(links: list[dict], n: int = 5) -> list[str]:
    """Motifs de filtre suggérés : segments de chemin d'URL les plus fréquents parmi `links`."""
    counts: dict[str, int] = {}
    for link in links:
        parts = [p for p in urlparse(link["href"]).path.split("/") if p]
        for key in {"/".join(parts[:2]), parts[0] if parts else ""} - {""}:
            counts[key] = counts.get(key, 0) + 1
    common = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [f'"{re.escape(k)}" ({c})' for k, c in common if c > 1][:n]


@mcp.tool(structured_output=False)
async def browser_links(pattern: str = "", limit: int = MAX_LINKS, offset: int = 0) -> str:
    """Liste les liens de la page courante (texte et URL), avec un filtre optionnel.

    pattern : regex insensible à la casse appliquée au texte ET à l'URL (ex. "pdf|document").
      À utiliser dès que la page est chargée : sans motif, la liste est coupée à `limit` (50).
    limit, offset : pagination ; limit = nombre max de lignes renvoyées (50 par défaut, en-tête
      compris), sortie bornée à ~4000 caractères. Liens dédupliqués par URL, textes tronqués à 80 car.
    Contrairement à observe(), voit les liens cachés dans les menus ou hors écran.
    """
    def go(a: BrowserAgent):
        raw = a.evaluate(r"""() => Array.from(document.querySelectorAll('a[href]')).map(a => ({
            text: (a.innerText || a.textContent || '').trim().replace(/\s+/g, ' '),
            href: a.href
        }))""") or []
        by_href: dict[str, dict] = {}
        for link in raw:                             # un lien par URL, le premier texte non vide
            seen = by_href.setdefault(link["href"], link)
            if not seen["text"] and link["text"]:
                seen["text"] = link["text"]
        links = list(by_href.values())
        if pattern:
            try:
                rx = re.compile(pattern, re.I)
            except re.error as e:
                raise ValueError(f"Regex invalide : {e}") from e
            links = [link for link in links
                     if rx.search(link["href"]) or rx.search(link["text"])]
        def cut(t: str) -> str:
            return t if len(t) <= 80 else t[:79] + "…"
        head = (f"URL: {a.page.url} | {len(links)} liens"
                + (f" (motif {pattern!r})" if pattern else "") + f" sur {len(raw)} balises <a> :")
        # en-tête et ligne de pied comptent dans `limit` ; place réservée au pied (~300 car.)
        start, budget = max(offset, 0), MAX_CHARS - _SIZE_TAG - len(head) - 300
        lines, size = [], 0
        for i, link in enumerate(links[start:start + max(limit - 2, 1)], start):
            line = f"[{i}] {cut(link['text'])!r} -> {link['href']}"
            if lines and size + len(line) + 1 > budget:
                break
            lines.append(line)
            size += len(line) + 1
        end = start + len(lines)
        out = head + "\n" + ("\n".join(lines) if lines else "(aucun)")
        if end < len(links) or start > 0:
            out += (f"\n… ({len(links)} liens au total, affichés {start + 1}–{end}"
                    + (f", utilise offset={end} pour la suite" if end < len(links) else "") + ")")
        if end < len(links):
            hints = _link_hints(links[end:])
            out += (" Liste tronquée : filtre avec pattern=..., ex. "
                    + (", ".join(hints) if hints else '"pdf|document"') + " (nb de liens)")
        return _sized(out)
    return await _run(go)


@mcp.tool(structured_output=False)
async def browser_download(url: str, path: str, timeout_ms: int = 30000) -> str:
    """Télécharge une URL et l'enregistre dans `path`, avec la session du navigateur.

    Les cookies du navigateur (y compris HttpOnly) sont envoyés automatiquement : fonctionne
    pour les fichiers protégés par une connexion (PDF, documents...). Les URL relatives sont
    résolues contre la page courante, et les dossiers parents sont créés. Le type du fichier
    est détecté pour signaler une éventuelle page de connexion reçue à la place du document.
    """
    def go(a: BrowserAgent):
        final_url = urljoin(a.page.url, url) if "://" not in url else url
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        response = a.page.request.get(final_url, timeout=timeout_ms)
        body = response.body()
        head = body[:16].lstrip()
        if head.startswith(b"%PDF-"):
            kind = "PDF"
        elif head.startswith(b"\x89PNG\r\n\x1a\n"):
            kind = "PNG"
        elif head.startswith(b"\xff\xd8\xff"):
            kind = "JPEG"
        elif head.startswith((b"<html", b"<!DOCTYPE", b"<?xml")):
            kind = "HTML/XML (probablement une page de connexion ou d'erreur)"
        else:
            kind = "binaire"
        target.write_bytes(body)
        warning = "" if response.ok else f"\nATTENTION : statut HTTP {response.status}"
        return (f"Téléchargé {len(body)} octets ({kind}) -> {target}\n"
                f"URL: {final_url}{warning}")
    return await _run(go)


@mcp.tool(structured_output=False)
async def browser_close() -> str:
    """Ferme le navigateur (il sera relancé automatiquement à la prochaine action)."""
    def go():
        global _agent
        if _agent is not None:
            _agent.close()
            _agent = None
        return "Navigateur fermé"
    return await asyncio.get_running_loop().run_in_executor(_exec, go)


# --------------------------------------------------------------------------- démarrage
async def _main():
    proto_out = anyio.wrap_file(io.TextIOWrapper(os.fdopen(_PROTO_FD, "wb"), encoding="utf-8"))
    try:
        async with stdio_server(stdout=proto_out) as (read_stream, write_stream):
            low = mcp._lowlevel_server
            await low.run(read_stream, write_stream, low.create_initialization_options())
    finally:
        await asyncio.get_running_loop().run_in_executor(_exec, lambda: _agent and _agent.close())


if __name__ == "__main__":
    anyio.run(_main)
