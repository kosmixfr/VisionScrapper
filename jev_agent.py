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
  DATA_<NOM>, DATA_<SITE>__<NOM>   données que l'agent peut saisir (identifiants, adresse...) ; à chaque
                     nouvelle page, Jev dit lesquelles ont un champ ici (voir load_data)
  JEV_MIN_CONF       confiance minimale de l'action (défaut 0.3) ; en dessous : on patiente
  TEXT_MODEL_URL, TEXT_MODEL_KEY, TEXT_MODEL   LLM optionnel (API chat/completions) pour le texte libre
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from browser_agent import BrowserAgent, timed  # charge aussi le .env
from decider import JevError, build_questions, config, decide, image_data_url, cost_begin, cost_report

MIN_CONF = float(os.environ.get("JEV_MIN_CONF", "0.3"))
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


# --------------------------------------------------------------------------- journal des rounds
LOG_FILE = os.environ.get("JEV_LOG_FILE", "jev_rounds.jsonl")


def _brief(a: dict) -> str:
    if "choice" in a:
        return f"{a['choice']!r}({a.get('confidence', 0):.2f})"
    return f"{a.get('noul', 0):.2f}"


def log_round(step: int, state: dict, questions: dict, answers: dict | None = None,
              error: str | None = None, dt: float = 0.0) -> None:
    """Ajoute un round d'appel au modèle décisionnel dans LOG_FILE (JSONL) : requête, réponse ou erreur."""
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "duration_s": round(dt, 2),
           "state": state, "questions": questions, "answers": answers, "error": error}
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[log] écriture impossible : {e}")


# --------------------------------------------------------------------------- données saisissables + plan de page
MAX_DATA = 8   # nombre maximal de données proposées à Jev par page (2 questions chacune)


def load_data() -> list[dict]:
    """Données du .env que l'agent a le droit de saisir : variables DATA_<NOM> (valable partout) ou
    DATA_<SITE>__<NOM> (seulement sur les pages dont le nom d'hôte contient SITE). <NOM> sert de
    description à Jev : choisir un nom parlant (DATA_CESI__IDENTIFIANT, DATA_ADRESSE_EMAIL...)."""
    out = []
    for key, value in os.environ.items():
        m = re.fullmatch(r"DATA_(?:([A-Z0-9]+)__)?([A-Z0-9_]+)", key)
        if m and value:
            scope, name = m.group(1), m.group(2)
            out.append({"key": key, "scope": (scope or "").lower(), "label": name.replace("_", " ").lower(),
                        "value": value})
    return out


def data_for_url(data: list[dict], url: str) -> list[dict]:
    """Données utilisables sur `url` : globales + celles dont le site apparaît dans le nom d'hôte."""
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return [d for d in data if not d["scope"] or d["scope"] in host][:MAX_DATA]


def plan_page(instruction: str, page: str, targets: dict, data: list[dict], step: int) -> list[dict]:
    """Première étape à chaque nouvelle page : on demande à Jev lesquelles des données du .env peuvent
    être saisies ici et dans quel champ. Renvoie la file des saisies (une par tour, sans nouvel appel au
    modèle). Les valeurs ne quittent jamais le .env : Jev et le journal ne voient que les libellés."""
    q = {}
    for i, d in enumerate(data):
        q[f"d{i}_present"] = {"type": "noul", "instructions":
                              f"Cette page a un champ où saisir la donnée « {d['label']} »"}
        if targets:
            q[f"d{i}_field"] = {"type": "choice", "instructions":
                                f"Le champ où saisir la donnée « {d['label']} »", "criteria": targets}
    q["submit"] = {"type": "noul", "instructions": "Faut-il appuyer sur Entrée après la dernière saisie "
                                                  "(formulaire de connexion ou de recherche à valider)"}
    state = {"goal": instruction, "step": step, "phase": "plan", "page": page,
             "data_available": [d["label"] for d in data]}
    t0 = time.time()
    try:
        ans = decide(state, q)
    except JevError as e:
        log_round(step, state, q, error=str(e), dt=time.time() - t0)
        raise
    dt = time.time() - t0
    log_round(step, state, q, answers=ans, dt=dt)
    print(f"[plan] {dt:.1f}s " + " ".join(f"{k}={_brief(v)}" for k, v in ans.items()))
    plan = [{"data": d, "eid": int(ans[f"d{i}_field"]["choice"])}
            for i, d in enumerate(data)
            if ans.get(f"d{i}_present", {}).get("noul", 0) > 0.5 and f"d{i}_field" in ans]
    plan.sort(key=lambda st: st["eid"])          # ordre de la page (haut en bas)
    if plan:
        plan[-1]["submit"] = ans["submit"]["noul"] > 0.5
    print(f"[plan] {len(plan)} saisie(s) : "
          + (" -> ".join(f"{st['data']['label']} [{st['eid']}]" for st in plan) or "aucune"))
    return plan


def run_plan_step(agent: BrowserAgent, st: dict) -> str:
    field = agent._element(st["eid"]).short()
    submit = st.get("submit", False)
    msg = agent.type_text(st["data"]["value"], element_id=st["eid"], clear=True, submit=submit)
    return f"TYPE <{st['data']['label']}> dans {field}{' + Entrée' if submit else ''} -> {msg}"


# --------------------------------------------------------------------------- boucle
class _KeepOpenAgent(BrowserAgent):
    """Laisse le navigateur ouvert à la fin de Jev jusqu'à ce que l'utilisateur appuie sur Entrée."""
    def __exit__(self, *exc):
        if exc[0] is None and sys.stdin.isatty():
            try:
                input("\nJev a terminé : navigateur laissé ouvert. Entrée pour le fermer... ")
            except (EOFError, KeyboardInterrupt):
                pass
        return super().__exit__(*exc)


def run(instruction: str, url: str, max_steps: int = 20, headless: bool = False, send_image: bool = False,
        keep_open: bool = True) -> bool:
    history: list[str] = []
    clicked: dict[int, int] = {}
    guard_used = False
    texts = quoted_texts(instruction)
    t_run = time.perf_counter()
    cls = _KeepOpenAgent if keep_open and not headless else BrowserAgent
    with cls(headless=headless) as agent:
        print(agent.goto(url))
        page, low_conf = "", 0
        data = load_data()
        planned_url, queue = None, []
        if data:
            print(f"[plan] {len(data)} donnée(s) saisissable(s) dans le .env : " + ", ".join(
                d["label"] + (f" ({d['scope']})" if d["scope"] else "") for d in data))
        for step in range(1, max_steps + 1):
            t_step = time.perf_counter()
            if queue:        # étapes planifiées pour cette page : un tour chacune, sans observer ni appeler Jev
                st = queue.pop(0)
                try:
                    with timed(f"[{step}] saisie planifiée {st['data']['label']}"):
                        msg = run_plan_step(agent, st)
                except (ValueError, KeyError) as e:
                    msg, queue = f"échec saisie {st['data']['label']} : {e}", []
                print(f"[{step}/{max_steps}] plan :", msg)
                history.append(msg)
                if not queue:
                    agent.invalidate()
                continue
            # page inchangée : on garde la description (et les [id]) sans refaire l'OCR
            with timed(f"[{step}] unchanged()"):
                same = bool(page) and agent.unchanged()
            if not same:
                with timed(f"[{step}] observe() complet"):
                    page = agent.observe(max_elements=MAX_TARGETS + 5, max_chars=MAX_STATE_CHARS)
            listed = agent.listed_elements()
            interactive = [e for e in listed if e.interactive or action_text(e, instruction)][:MAX_TARGETS]
            targets = describe_targets(listed, interactive, clicked)
            cur_url = agent.page.url
            if data and cur_url != planned_url:      # nouvelle page : on demande d'abord quelles données y saisir
                planned_url = cur_url
                clicked.clear()
                usable = data_for_url(data, cur_url)
                if usable:
                    with timed(f"[{step}] planification de la page"):
                        queue = plan_page(instruction, page, targets, usable, step)
                    if queue:
                        history.append(f"plan pour {cur_url[:60]} : saisir "
                                       + ", ".join(st["data"]["label"] for st in queue))
                        continue
            state = {"goal": instruction, "step": step, "history": history[-8:], "page": page}
            with timed(f"[{step}] construction des questions"):
                questions = build_questions(targets, texts)
            cfg = config()
            print(f"[{step}/{max_steps}] appel {cfg['fmt']} {cfg['model']} @ {cfg['url']} "
                  f"({len(targets)} cibles, page {len(page)} car., {len(history)} historique)")
            t0 = time.time()
            try:
                img = image_data_url(agent.last_annotated) if send_image and agent.last_annotated else None
                ans = decide(state, questions, image=img)
            except JevError as e:
                log_round(step, state, questions, error=str(e), dt=time.time() - t0)
                raise
            dt = time.time() - t0
            log_round(step, state, questions, answers=ans, dt=dt)

            act, conf = ans["action"]["choice"], ans["action"]["confidence"]
            print(f"[{step}/{max_steps}] Jev -> {act} (conf {conf:.2f}, {dt:.1f}s) "
                  + " ".join(f"{k}={_brief(v)}" for k, v in ans.items() if k != "action"))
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
                eid_last = pending_last_step(instruction, listed, targets, clicked)
                if eid_last is not None and not guard_used:     # une seule fois : pas de boucle
                    guard_used = True
                    print(f"[garde] DONE refusé : la dernière étape est encore un élément cliquable [{eid_last}]")
                    ans["action"] = {"choice": "CLICK", "confidence": 1.0}
                    ans["click_target"] = {"choice": str(eid_last), "confidence": 1.0}
                    act = "CLICK"
            if act == "DONE":
                print("Objectif atteint.\n" + page)
                return True
            if act == "BLOCKED":
                print("Jev est bloqué.\n" + page)
                return False
            try:
                with timed(f"[{step}] action {act}"):
                    msg = act_on(agent, act, ans, instruction, page, history)
            except (ValueError, KeyError) as e:
                msg = f"échec {act} : {e}"
            print("   ", msg)
            history.append(msg)
            if act == "CLICK" and "click_target" in ans:
                eid_c = int(ans["click_target"]["choice"])
                clicked[eid_c] = clicked.get(eid_c, 0) + 1
            if act in ("CLICK", "TYPE", "PRESS_ENTER", "BACK"):
                agent.invalidate()
            print(f"[timing] [{step}] tour complet : {time.perf_counter() - t_step:.2f}s "
                  f"(total {time.perf_counter() - t_run:.1f}s)")
    print("Nombre maximal d'étapes atteint.")
    return False


# Verbes d'action : un texte court qui commence par l'un d'eux est un bouton/lien probable (bannière image, etc.)
_ACTION_RE = re.compile(
    r"^(accéder|acceder|se connecter|connexion|login|log in|sign in|s'identifier|continuer|valider|"
    r"suivant|commencer|démarrer|rechercher|télécharger|envoyer|ouvrir|voir|découvrir|s'inscrire|"
    r"access|continue|submit|start|download|open)\b", re.I)


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"\w{4,}", s.lower())}


def action_text(e, instruction: str) -> bool:
    """Texte non interactif qu'on autorise à cliquer : court et (formulé comme une action, ou fortement
    présent dans l'instruction : texte entre guillemets, ou la majorité de ses mots)."""
    if e.interactive or not e.content:
        return False
    t = " ".join(e.content.split())
    if not (3 <= len(t) <= 40):
        return False
    if _ACTION_RE.match(t):
        return True
    tl = t.lower()
    if any(q.lower() == tl or (len(q) > 3 and q.lower() in tl) for q in quoted_texts(instruction)):
        return True
    w = _words(t)
    return len(w) >= 2 and len(w & _words(instruction)) / len(w) >= 0.75


def _plain(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def pending_last_step(instruction: str, listed, targets: dict, clicked: dict) -> int | None:
    """Dernière étape de l'instruction (après le dernier « => ») : si un élément cliquable de la page porte ce
    libellé et n'a pas encore été cliqué, Jev ne peut pas conclure DONE (un simple texte/ancre du même nom
    ne compte pas : il faut cliquer le vrai bouton)."""
    last = _plain(instruction.split("=>")[-1] or "")
    if not last or "=>" not in instruction:
        return None
    for e in listed:
        if e.interactive and str(e.id) in targets and not clicked.get(e.id) and last in (_plain(e.content or "") or ""):
            return e.id
    return None


_JUNK = re.compile(r"^[MmLlHhVvCcSsQqTtAaZz0-9 ,.\-]+$")     # chemin SVG / texte sans mot


def describe_targets(all_els, interactive, clicked: dict) -> dict[str, str]:
    """Libellés vus par Jev : texte propre + texte voisin pour les icônes (flèche -> « RECHERCHER UNE FORMATION »)."""
    texts = [t for t in all_els if not t.interactive and t.content and len(t.content.strip()) > 2]
    out = {}
    for e in interactive:
        label = " ".join((e.content or "").split())
        if not label or _JUNK.match(label) or len(label) < 3:
            label = "icône sans texte"
        if e.type == "icon" and (label == "icône sans texte" or len(label.split()) <= 4):
            cy, ex = (e.bbox[1] + e.bbox[3]) / 2, e.bbox[0]
            near = [t for t in texts
                    if abs((t.bbox[1] + t.bbox[3]) / 2 - cy) < 45 and abs(t.bbox[2] - ex) < 140 and t.bbox[0] < e.bbox[2]]
            near.sort(key=lambda t: t.bbox[0])
            if near:
                label += " (à côté de : " + " ".join(t.content for t in near)[:50] + ")"
        n = clicked.get(e.id, 0)
        if n >= 2:
            label += f" [déjà cliqué {n} fois sans effet]"
        out[str(e.id)] = label[:100]
    return out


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
    p.add_argument("--send-image", action="store_true",
                   help="joint la capture annotée de la page à chaque décision (modèle vision requis)")
    p.add_argument("--close", action="store_true", help="ferme le navigateur dès la fin (sinon il reste ouvert)")
    a = p.parse_args()
    cost_begin()
    try:
        ok = run(a.instruction, a.url, a.max_steps, a.headless, a.send_image, keep_open=not a.close)
    except JevError as e:
        if (c := cost_report()):
            print(c)
        sys.exit(f"Erreur : {e}")
    if (c := cost_report()):
        print(c)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
