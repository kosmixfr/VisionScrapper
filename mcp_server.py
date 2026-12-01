"""Serveur MCP (stdio) exposant BrowserAgent : une IA peut naviguer sur internet.

Le navigateur Camoufox est lancé à la première action et reste ouvert entre les appels.
Toutes les opérations Playwright passent par un thread unique (l'API sync de Playwright est
liée au thread qui l'a démarrée).

Usage :
    OmniParser/.venv/bin/python mcp_server.py

Variables d'environnement (en plus de celles de browser_agent.py) :
    MCP_HEADLESS=1        navigateur sans fenêtre (défaut : 0, fenêtre visible)
    MCP_WINDOW=1280x800   taille du viewport
    MCP_LOCALE=fr-FR      langue du navigateur
    MCP_IMAGE_MAX=1600    hauteur max (px) des images renvoyées par observe(with_image=True)
"""
from __future__ import annotations

import asyncio
import io
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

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

INSTRUCTIONS = """Navigateur web piloté par vision (Camoufox + OmniParser).
Boucle de travail :
1. browser_goto(url) pour ouvrir une page.
2. browser_observe() : renvoie la liste numérotée des éléments visibles, ex. `[7] icon clic 'Connexion' @ (640, 120)`.
3. Agir par numéro : browser_click(7), browser_type(text, element_id=3, submit=True), browser_scroll…
4. Les numéros [id] ne valent que pour la DERNIÈRE observation : après une action qui change la page,
   rappelle browser_observe() (ou passe observe=true à l'action) avant d'utiliser de nouveaux numéros.
Pour lire le contenu d'une page (article, résultats), browser_read_text est bien plus rapide qu'observe.
browser_find(text) cherche un élément par son texte dans la dernière observation.
browser_links(pattern) liste les liens (texte + href) avec un filtre optionnel : indispensable quand
les liens ne sont pas visibles à l'écran (menus, documents, sessions...).
browser_download(url, path) enregistre un fichier (PDF...) avec la session du navigateur : utile
pour les documents protégés par une connexion, sans quitter la page courante.
Fermer les popups (cookies…) avant d'observer toute la page."""

mcp = MCPServer("browser-agent", instructions=INSTRUCTIONS)

_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser")
_agent: BrowserAgent | None = None


def _get_agent() -> BrowserAgent:
    """Renvoie l'agent, en lançant le navigateur au premier appel (ou s'il a été fermé)."""
    global _agent
    if _agent is not None:
        try:
            _agent.page.url  # navigateur toujours vivant ?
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


def _after(agent: BrowserAgent, msg: str, observe: bool) -> str:
    """Message d'action + URL courante, et une nouvelle observation si demandée."""
    if observe:
        return f"{msg}\n\n{agent.observe()}"
    return f"{msg}\nURL: {agent.page.url}"


# --------------------------------------------------------------------------- outils
@mcp.tool(structured_output=False)
async def browser_goto(url: str, observe: bool = True) -> str:
    """Ouvre une URL (https:// ajouté si absent). Par défaut, renvoie aussi l'observation de la page."""
    return await _run(lambda a: _after(a, a.goto(url), observe))


@mcp.tool(structured_output=False)
async def browser_observe(full_page: bool = True, with_image: bool = False) -> list:
    """Analyse la page et renvoie la liste numérotée des éléments ([id], type, texte, cliquable, position).

    full_page : défile toute la page (lent sur les longues pages) ; False = écran visible seulement.
    with_image : joint la capture annotée (numéros dessinés sur les éléments).
    Les [id] ne restent valides que jusqu'à la prochaine observation.
    """
    def go(a: BrowserAgent):
        text = a.observe(full_page=full_page)
        return [text, _png(a.last_annotated)] if with_image else [text]
    return await _run(go)


@mcp.tool(structured_output=False)
async def browser_screenshot() -> list:
    """Capture brute de l'écran visible (sans analyse ni numéros). Coordonnées = celles de browser_click_xy."""
    return await _run(lambda a: [f"URL: {a.page.url}", _png(a.screenshot())])


@mcp.tool(structured_output=False)
async def browser_read_text(max_chars: int = 20000) -> str:
    """Texte lisible de la page (document.body.innerText), sans vision. Idéal pour lire un article ou des résultats."""
    def go(a: BrowserAgent):
        text = a.evaluate("() => document.body ? document.body.innerText : ''") or ""
        cut = f"\n… (tronqué, {len(text)} caractères au total)" if len(text) > max_chars else ""
        return f"URL: {a.page.url}\nTitre: {a.page.title()}\n\n{text[:max_chars]}{cut}"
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
async def browser_click_xy(x: int, y: int, double: bool = False, observe: bool = False) -> str:
    """Clique aux coordonnées (x, y) de l'écran visible, en pixels CSS (comme sur browser_screenshot)."""
    return await _run(lambda a: _after(a, a.click_xy(x, y, double=double), observe))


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


# @mcp.tool(structured_output=False)
# async def browser_evaluate(script: str, arg: object = None) -> str:
#     """Exécute du JavaScript dans la page et renvoie le résultat. Ex. "() => document.title".

#     `arg` est transmis comme unique argument au script, ce qui évite d'injecter des valeurs
#     dans le code (ex. script="u => fetch(u).then(r => r.text())", arg="https://exemple.fr").
#     """
#     return await _run(lambda a: repr(a.evaluate(script, arg)))


@mcp.tool(structured_output=False)
async def browser_links(pattern: str = "", limit: int = 200) -> str:
    """Liste les liens de la page courante (texte et URL), avec un filtre optionnel.

    pattern : regex insensible à la casse appliquée au texte ET à l'URL (ex. "pdf|document").
    Contrairement à observe(), voit les liens cachés dans les menus ou hors écran.
    """
    def go(a: BrowserAgent):
        links = a.evaluate(r"""() => Array.from(document.querySelectorAll('a[href]')).map(a => ({
            text: (a.innerText || a.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 120),
            href: a.href
        }))""") or []
        if pattern:
            try:
                rx = re.compile(pattern, re.I)
            except re.error as e:
                raise ValueError(f"Regex invalide : {e}") from e
            links = [link for link in links
                     if rx.search(link["href"]) or rx.search(link["text"])]
        lines = [f"[{i}] {link['text']!r} -> {link['href']}"
                 for i, link in enumerate(links[:limit])]
        cut = (f"\n… ({len(links)} liens au total, tronqué à {limit})"
               if len(links) > limit else "")
        return (f"URL: {a.page.url}\nLiens ({len(links)}) :\n"
                + ("\n".join(lines) if lines else "(aucun)") + cut)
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
