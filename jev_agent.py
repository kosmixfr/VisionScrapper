"""Agent autonome : une instruction + une URL de départ, puis boucle observe -> Jev -> action.

    python jev_agent.py "Trouve le prix du vol Zurich-Londres le 20 septembre" https://www.google.com/travel/flights
    python jev_agent.py "Cherche \"patchright\" puis ouvre le premier résultat" duckduckgo.com --max-steps 15

À chaque tour : `BrowserAgent.observe()` (capture + OmniParser -> liste numérotée [id]), puis UNE
requête à Jev (TypeSafe System One) qui répond à plusieurs questions à la fois :
  action        : CLICK, TYPE, PRESS_ENTER, SCROLL_DOWN, SCROLL_UP, BACK, WAIT, DONE, BLOCKED
  click_target  : l'élément [id] à cliquer
  type_target   : le champ [id] où saisir
  text          : le texte à saisir, choisi parmi les textes entre guillemets de l'instruction
  submit        : appuyer sur Entrée après la saisie (oui/non)
Jev classe, il ne génère pas de texte : le texte à saisir vient donc de l'instruction (entre
guillemets), sinon d'un LLM compatible OpenAI (TEXT_MODEL_*), sinon il est demandé au clavier.

Variables (.env) :
  DECISION_API_URL, DECISION_MODEL_NAME, DECISION_API_KEY, DECISION_API_FORMAT  modèle décisionnel
                     (voir decider.py ; Jev par défaut, ou tout LLM compatible OpenAI)
  JEV_MIN_CONF       confiance minimale de l'action (défaut 0.5) ; en dessous : on patiente
  TEXT_MODEL_URL, TEXT_MODEL_KEY, TEXT_MODEL   LLM optionnel (API chat/completions) pour le texte libre
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from browser_agent import BrowserAgent  # charge aussi le .env
from decider import JevError, build_questions, decide

MIN_CONF       confiance minimale de l'action (défaut 0.5) ; en dessous : on patiente
  TEXT_MODEL_URL, TEXT_MODEL_KEY, TEXT_MODEL   LLM optionnel (API chat/completions) pour le texte libre
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from browser_agent import BrowserAgent  # charge aussi le .env
from decider import JevError, build_questions, decide

API_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = os.environ.get("JEV_MODEL", "jev-latest")
MIN_CONF = float(os.environ.get("JEV_MIN_CONF", "0.5"))
MAX_TARGETS = 255          # cardinalité maximale d'une question `choice`
MAX_STATE_CHARS = 60_000   # ~15k tokens ; limite de l'API : 32k tokens par question

# --------------------------------------------------------------------------- texte à saisir
def quoted_texts(instruction: str) -> list[str]:
    """Textes entre guillemets ("...", «...», “...”) de l'instruction (pas les ', confondus avec les apostrophes)."""
    found = re.findall(r'"([^"]+)"|«\s*([^»]+?)\s*»|“([^”]+)”', instruction)
    return [next(g for g in groups if g) for groups in found]


def llm_text(instruction: str, page: str, field: str) -> str | None:
    """Texte libre via un LLM compatible OpenAI, si TEXT_MODEL_URL/KEY sont définis."""
    url, key = os.environ.get("TEXT_MODEL_URL"), os.environ.get("TEXT_MODEL_KEY")
    if not (url and key):
        return None
    payload = {"model": os.environ.get("TEXT_MODEL", ""), "messages": [
        {"role": "system", "content": "Réponds uniquement par le texte exact à saisir dans le champ, sans guillemets."},
        {"role": "user", "content": f"Objectif : {instruction}\nChamp : {field}\nPage :\n{page[:4000]}"}]}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["choices"][0]["message"]["content"].strip()
    except Exception as e:  # noqa: BLE001 - repli sur la saisie manuelle
        print(f"[texte] LLM indisponible : {e}")
        return None


def pick_text(instruction: str, page: str, field: str, answers: dict) -> str:
    cands = quoted_texts(instruction)
    if cands and "text" in answers:
        return answers["text"]["choice"]
    return llm_text(instruction, page, field) or input(f"Texte à saisir dans {field!r} : ")


# --------------------------------------------------------------------------- boucle
def run(instruction: str, url: str, max_steps: int = 20, headless: bool = False) -> bool:
    history: list[str] = []
    texts = quoted_texts(instruction)
    with BrowserAgent(headless=headless) as agent:
        print(agent.goto(url))
        page, low_conf = "", 0
        for step in range(1, max_steps + 1):
            # page inchangée : on garde la description (et les [id]) sans refaire l'OCR
            if not (page and agent.unchanged()):
                page = agent.observe(max_elements=MAX_TARGETS + 5, max_chars=MAX_STATE_CHARS)
            interactive = [e for e in agent.listed_elements() if e.interactive][:MAX_TARGETS]
            targets = {str(e.id): " ".join(e.content.split())[:80] or f"(sans texte, {e.type})" for e in interactive}
            state = {"goal": instruction, "step": step, "history": history[-8:], "page": page}
            ans = decide(state, build_questions(targets, texts))

            act, conf = ans["action"]["choice"], ans["action"]["confidence"]
            print(f"[{step}/{max_steps}] Jev -> {act} (conf {conf:.2f})")
            if conf < MIN_CONF and act not in ("DONE", "BLOCKED"):
                low_conf += 1
                if low_conf >= 3:
                    print("Jev hésite trop longtemps : arrêt.")
                    return False
                history.append(f"{act} ignoré (confiance faible), j'attends")
                time.sleep(1)
                continue
            low_conf = 0

            if act == "DONE":
                print("Objectif atteint.\n" + page)
                return True
            if act == "BLOCKED":
                print("Jev est bloqué.\n" + page)
                return False
            try:
                msg = act_on(agent, act, ans, instruction, page, history)
            except (ValueError, KeyError) as e:
                msg = f"échec {act} : {e}"
            print("   ", msg)
            history.append(msg)
            if act in ("CLICK", "TYPE", "PRESS_ENTER", "BACK"):
                agent.invalidate()
    print("Nombre maximal d'étapes atteint.")
    return False


def act_on(agent: BrowserAgent, act: str, ans: dict, instruction: str, page: str, history: list) -> str:
    if act == "CLICK":
        eid = int(ans["click_target"]["choice"])
        label = agent._element(eid).short()
        return f"CLICK {label} -> {agent.click(eid)}"
    if act == "TYPE":
        eid = int(ans["type_target"]["choice"])
        field = agent._element(eid).short()
        text = pick_text(instruction, page, field, ans)
        submit = ans["submit"]["noul"] > 0.5
        return f"TYPE {text!r} dans {field}{' + Entrée' if submit else ''} -> " + \
               agent.type_text(text, element_id=eid, clear=True, submit=submit)
    if act == "PRESS_ENTER":
        return "PRESS_ENTER -> " + agent.press("Enter")
    if act == "SCROLL_DOWN":
        return "SCROLL_DOWN -> " + agent.scroll("down")
    if act == "SCROLL_UP":
        return "SCROLL_UP -> " + agent.scroll("up")
    if act == "BACK":
        return "BACK -> " + agent.back()
    return "WAIT -> " + agent.wait(2)


def main():
    p = argparse.ArgumentParser(description="Agent navigateur piloté par Jev (TypeSafe System One)")
    p.add_argument("instruction", help="ce qu'il faut faire (textes à saisir entre guillemets)")
    p.add_argument("url", help="URL de départ")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    try:
        ok = run(a.instruction, a.url, a.max_steps, a.headless)
    except JevError as e:
        sys.exit(f"Erreur : {e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
