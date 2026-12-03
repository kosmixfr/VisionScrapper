"""Modèle décisionnel interchangeable pour jev_agent.py (aucune dépendance navigateur).

Une seule fonction, `decide(state, questions)`, qui renvoie des réponses au format Jev :
    {"action": {"type": "choice", "choice": "CLICK", "confidence": 0.93}, "submit": {"type": "noul", "noul": 0.8}, ...}

Deux protocoles, choisis par DECISION_API_FORMAT dans le .env :
  systemone  API TypeSafe System One (Jev) : POST {"model", "state", "questions"} -> {"answers"}
  openai     API compatible OpenAI /chat/completions (LLM, Ollama, vLLM, OpenRouter...) : le modèle
             reçoit les questions dans un prompt et répond en JSON ; confiance fixée à 1.0.

Variables (.env) :
  DECISION_API_URL     endpoint complet (ex. https://api.typesafe.ai/v1/systemone
                       ou http://localhost:11434/v1/chat/completions)
  DECISION_MODEL_NAME  nom du modèle (ex. jev-latest, gpt-4o-mini, qwen2.5:7b)
  DECISION_API_KEY     clé (TYPESAFE_API_KEY est lue en repli) ; vide accepté pour un serveur local
  DECISION_API_FORMAT  systemone (défaut) | openai
  DECISION_IMAGE_FIELD champ JSON de l'image pour systemone avec --send-image (défaut : image)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://api.typesafe.ai/v1/systemone"


def _load_dotenv(path: Path = Path(__file__).resolve().parent / ".env"):
    """Charge CLE=valeur du .env sans écraser les variables déjà définies dans le shell."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

ACTIONS = {
    "CLICK": "Cliquer sur un élément de la page (bouton, lien, icône ou simple texte)",
    "TYPE": "Saisir du texte dans un champ de la page",
    "PRESS_ENTER": "Appuyer sur Entrée (valider un champ déjà rempli)",
    "SCROLL_DOWN": "Faire défiler vers le bas pour voir la suite de la page",
    "SCROLL_UP": "Faire défiler vers le haut",
    "BACK": "Revenir à la page précédente",
    "WAIT": "Attendre : la page charge ou n'est pas encore prête",
    "DONE": "L'objectif de l'instruction est atteint, l'information demandée est visible",
    "BLOCKED": "Impossible de continuer (connexion, captcha, erreur, aucune piste)",
}


class JevError(RuntimeError):
    pass


def config(url: str | None = None, model: str | None = None, key: str | None = None,
           fmt: str | None = None) -> dict:
    """Réglage courant : arguments > variables DECISION_* > anciennes variables (JEV_MODEL, TYPESAFE_API_KEY)."""
    env = os.environ.get
    url = url or env("DECISION_API_URL") or DEFAULT_URL
    # /decisions (OpenRouter /api/alpha/decisions) parle le même protocole que System One
    fmt = (fmt or env("DECISION_API_FORMAT") or ("openai" if "chat/completions" in url else "systemone")).lower()
    if fmt not in ("systemone", "openai"):
        raise JevError(f"DECISION_API_FORMAT invalide : {fmt!r} (systemone | openai)")
    return {"url": url, "fmt": fmt,
            "model": model or env("DECISION_MODEL_NAME") or env("JEV_MODEL") or "jev-latest",
            "key": (key if key is not None else env("DECISION_API_KEY") or env("TYPESAFE_API_KEY") or "").strip()}


# --------------------------------------------------------------------------- coût (OpenRouter)
_cost = {"usd": 0.0, "calls": 0, "seen": 0, "start": None}


def _is_openrouter() -> bool:
    return "openrouter.ai" in config()["url"]


def _key_usage() -> float | None:
    """Consommation cumulée de la clé (USD) selon OpenRouter, ou None."""
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                     headers={"Authorization": f"Bearer {config()['key']}"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return float(json.load(r)["data"]["usage"])
    except Exception:
        return None


def cost_begin() -> None:
    """À appeler avant la première décision (mémorise la conso de la clé en repli)."""
    if _is_openrouter():
        _cost["start"] = _key_usage()


def _track(data: dict) -> None:
    _cost["calls"] += 1
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict) and usage.get("cost") is not None:
        try:
            _cost["usd"] += float(usage["cost"])
            _cost["seen"] += 1
        except (TypeError, ValueError):
            pass


def cost_report() -> str | None:
    """Ligne de coût total en € (None si le provider n'est pas OpenRouter ou aucun appel)."""
    if not _is_openrouter() or not _cost["calls"]:
        return None
    usd, how = _cost["usd"], "somme des réponses"
    if _cost["seen"] < _cost["calls"]:      # coût absent de certaines réponses : on retombe sur la clé
        end = _key_usage()
        if end is not None and _cost["start"] is not None:
            usd, how = max(end - _cost["start"], usd), "conso de la clé (peut avoir quelques secondes de retard)"
    return f"[coût] {_cost['calls']} appel(s) OpenRouter : {usd:.4f} $ ({how})"


def _post(url: str, key: str, payload: dict, retries: int = 4, timeout: int = 60) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST", headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
                _track(data)
                return data
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code in (429, 529) and attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise JevError(f"HTTP {e.code} sur {url} : {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise JevError(f"{url} injoignable : {e}") from None
    raise JevError("trop de tentatives")


def image_data_url(img, max_side: int = 1280, quality: int = 80) -> str:
    """PIL.Image -> data URL JPEG (réduite à `max_side` px) pour l'envoyer au modèle."""
    import base64
    import io
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _openai_answers(cfg: dict, state, questions: dict, image: str | None = None) -> dict:
    """Pose les mêmes questions à un LLM de chat ; reconstruit des réponses au format Jev."""
    spec = {name: ({"type": "noul", "instructions": q.get("instructions"),
                    "reponse": "nombre entre 0 et 1 (probabilité que ce soit vrai)"}
                   if q["type"] == "noul" else
                   {"type": "choice", "instructions": q.get("instructions"),
                    "reponse": "exactement l'une de ces clés", "options": q["criteria"]})
            for name, q in questions.items()}
    prompt = ("Tu es un modèle de décision. À partir de `state`, réponds à chaque question de `questions`.\n"
              "Réponds UNIQUEMENT par un objet JSON {nom_de_question: réponse}, sans texte autour.\n\n"
              + json.dumps({"state": state, "questions": spec}, ensure_ascii=False))
    content = prompt if not image else [{"type": "text", "text": prompt + "\n\nL'image jointe est la capture "
                                         "annotée de la page : les numéros correspondent aux ids de `state.page`."},
                                         {"type": "image_url", "image_url": {"url": image}}]
    data = _post(cfg["url"], cfg["key"], {"model": cfg["model"], "temperature": 0,
                                          "messages": [{"role": "user", "content": content}]})
    try:
        text = data["choices"][0]["message"]["content"]
        raw = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except (KeyError, IndexError, AttributeError, ValueError) as e:
        raise JevError(f"réponse du modèle illisible : {e}") from None
    answers = {}
    for name, q in questions.items():
        val = raw.get(name)
        if q["type"] == "noul":
            try:
                answers[name] = {"type": "noul", "noul": min(max(float(val), 0.0), 1.0)}
            except (TypeError, ValueError):
                answers[name] = {"type": "noul", "noul": 0.0}
        else:
            ok = str(val) in q["criteria"]
            answers[name] = {"type": "choice", "choice": str(val) if ok else next(iter(q["criteria"])),
                             "confidence": 1.0 if ok else 0.0}
    return answers


def decide(state, questions: dict, image: str | None = None, **overrides) -> dict:
    """Renvoie les réponses (format Jev) du modèle configuré (voir `config`)."""
    cfg = config(**overrides)
    if cfg["fmt"] == "systemone":
        if not cfg["key"]:
            raise JevError("clé API manquante (DECISION_API_KEY ou TYPESAFE_API_KEY)")
        payload = {"model": cfg["model"], "state": state, "questions": questions}
        if image:   # nom du champ configurable : DECISION_IMAGE_FIELD (défaut « image »)
            payload[os.environ.get("DECISION_IMAGE_FIELD", "image")] = image
        data = _post(cfg["url"], cfg["key"], payload)
        if "answers" not in data:
            raise JevError(f"réponse sans 'answers' : {json.dumps(data)[:500]}")
        return data["answers"]
    return _openai_answers(cfg, state, questions, image)


def build_questions(targets: dict[str, str], texts: list[str]) -> dict:
    """Questions posées à chaque tour : action, cibles de clic/saisie, texte, validation."""
    q = {"action": {
        "type": "choice",
        "instructions": ("Tu pilotes un navigateur pour accomplir l'objectif (state.goal). "
                         "Choisis la prochaine action en regardant state.page (éléments numérotés) "
                         "et state.history. Ne répète pas une action qui n'a rien changé."),
        "criteria": ACTIONS}}
    if targets:
        q["click_target"] = {"type": "choice",
                             "instructions": "Si l'action est CLICK : quel élément cliquer pour avancer vers l'objectif "
                                         "(bouton, lien, icône, mais aussi un simple texte visible : un texte est cliquable)",
                             "criteria": targets}
        q["type_target"] = {"type": "choice",
                            "instructions": "Si l'action est TYPE : dans quel champ de saisie écrire",
                            "criteria": targets}
    if texts:
        q["text"] = {"type": "choice",
                     "instructions": "Si l'action est TYPE : lequel de ces textes saisir maintenant",
                     "criteria": {t: None for t in texts}}
    q["submit"] = {"type": "noul",
                   "instructions": "Si l'action est TYPE : faut-il appuyer sur Entrée juste après la saisie "
                                   "(champ de recherche, formulaire à valider)"}
    return q
