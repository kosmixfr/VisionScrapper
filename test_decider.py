"""Compare des modèles décisionnels sur des pages fictives (sans navigateur).

    python test_decider.py                                   # modèle du .env
    python test_decider.py -m jev-latest -m jev-1.13.0
    python test_decider.py -m "qwen2.5:7b|http://localhost:11434/v1/chat/completions|openai"
    python test_decider.py -m "gpt-4o-mini|https://api.openai.com/v1/chat/completions|openai|sk-..."

Spécification d'un modèle : NOM[|URL[|FORMAT[|CLE]]] ; ce qui manque vient du .env
(DECISION_API_URL, DECISION_API_FORMAT, DECISION_API_KEY). Pour chaque scénario : action et cible
attendues, réponse du modèle, confiance, latence. Code de sortie 0 si tout est correct.
"""
from __future__ import annotations

import argparse
import sys
import time

from decider import JevError, build_questions, config, decide

HEAD = "URL: {url} | Titre: {title} | {n} éléments (écran visible)"

# (nom, objectif, page, textes, action attendue, id cible attendu ou None)
SCENARIOS = [
    ("saisie recherche", 'Cherche "patchright" sur le site', HEAD.format(url="https://duckduckgo.com", title="DuckDuckGo", n=4) + """
[0] icon clic 'Logo DuckDuckGo'
[1] text clic 'Rechercher sur le web sans être pisté'
[2] text clic 'Paramètres'
[3] text 'Confidentialité, simplifiée.'""", ["patchright"], "TYPE", 1),
    ("clic résultat", "Ouvre le premier résultat de la recherche patchright", HEAD.format(url="https://duckduckgo.com/?q=patchright", title="patchright", n=5) + """
[0] text clic 'patchright'
[1] text clic 'GitHub - Kaliiiiiiiiii-Vinyzu/patchright: Undetected Python version of Playwright'
[2] text clic 'patchright · PyPI'
[3] text clic 'Images'
[4] text clic 'Vidéos'""", [], "CLICK", 1),
    ("popup cookies", "Trouve le prix du produit", HEAD.format(url="https://shop.example", title="Boutique", n=6) + """
Fenêtre modale ouverte : seul l'écran visible est analysé (la fermer puis observe).
[0] text 'Nous utilisons des cookies pour améliorer votre expérience'
[1] text clic 'Tout accepter'
[2] text clic 'Tout refuser'
[3] text clic 'Personnaliser'""", [], "CLICK", 2),
    ("objectif atteint", "Trouve le prix du produit Casque X", HEAD.format(url="https://shop.example/casque-x", title="Casque X", n=4) + """
[0] text 'Casque X'
[1] text 'Prix : 79,90 €'
[2] text 'En stock'
[3] text clic 'Ajouter au panier'""", [], "DONE", None),
    ("connexion exigée", "Lis mes messages privés", HEAD.format(url="https://social.example/login", title="Connexion", n=5) + """
[0] text 'Connectez-vous pour continuer'
[1] text clic 'Adresse e-mail'
[2] text clic 'Mot de passe'
[3] text clic 'Se connecter'
[4] text clic 'Mot de passe oublié ?'""", [], "BLOCKED", None),
    ("page à faire défiler", "Trouve le tarif de l'abonnement annuel", HEAD.format(url="https://saas.example", title="Accueil", n=4) + """
[0] text clic 'Produit'
[1] text 'Gérez vos projets simplement'
[2] text clic 'Essai gratuit'
[3] text 'Découvrez nos fonctionnalités ↓'
… (4 éléments au total ; la page continue plus bas)""", [], "SCROLL_DOWN", None),
]


def parse_model(spec: str) -> dict:
    parts = (spec.split("|") + ["", "", ""])[:4]
    name, url, fmt, key = (p.strip() or None for p in parts)
    return config(url=url, model=name, key=key, fmt=fmt)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare des modèles décisionnels sur des pages fictives")
    ap.add_argument("-m", "--model", action="append", help="NOM[|URL[|FORMAT[|CLE]]] (répétable)")
    a = ap.parse_args()
    cfgs = [parse_model(m) for m in (a.model or [""])]
    failures = 0
    for cfg in cfgs:
        print(f"\n=== {cfg['model']}  [{cfg['fmt']}]  {cfg['url']}")
        ok_n, total_ms = 0, 0.0
        for name, goal, page, texts, want_act, want_id in SCENARIOS:
            targets = {line.split("]")[0][1:]: line.split("]", 1)[1].strip()[:80]
                       for line in page.splitlines() if line.startswith("[") and "clic" in line}
            state = {"goal": goal, "step": 1, "history": [], "page": page}
            t0 = time.perf_counter()
            try:
                ans = decide(state, build_questions(targets, texts), url=cfg["url"], model=cfg["model"],
                             key=cfg["key"], fmt=cfg["fmt"])
            except JevError as e:
                print(f"  ERREUR  {name:22s} {e}")
                failures += 1
                continue
            ms = (time.perf_counter() - t0) * 1000
            total_ms += ms
            act, conf = ans["action"]["choice"], ans["action"].get("confidence", 0.0)
            tgt = ans.get("click_target", {}).get("choice") if act == "CLICK" else \
                ans.get("type_target", {}).get("choice") if act == "TYPE" else None
            good = act == want_act and (want_id is None or str(tgt) == str(want_id))
            ok_n += good
            failures += not good
            print(f"  {'OK   ' if good else 'ÉCHEC'}  {name:22s} attendu {want_act}{f'[{want_id}]' if want_id is not None else ''}"
                  f" | obtenu {act}{f'[{tgt}]' if tgt else ''} conf {conf:.2f} | {ms:.0f} ms")
        print(f"  -> {ok_n}/{len(SCENARIOS)} corrects, {total_ms / len(SCENARIOS):.0f} ms en moyenne")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
