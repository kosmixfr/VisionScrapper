"""Démo de BrowserAgent sans LLM : navigateur Chromium (ou Camoufox) + OmniParser.

Ouvre Wikipédia, observe la page, tape « Firefox » dans le champ de recherche,
puis fait défiler la page. Les étapes sont enregistrées dans out/agent/.

Usage :
    python demo_browser_agent.py              # avec fenêtre
    python demo_browser_agent.py --headless   # sans fenêtre
"""
import sys
import time
import os

from browser_agent import BrowserAgent

headless = "--headless" in sys.argv

# Pas de ScreenParser ici : BrowserAgent charge OmniParser en arrière-plan pendant le lancement
# du navigateur, et l'attend seulement à la première observation.
t0 = time.perf_counter()


def stop(data : str):
    print(data)
    time.sleep(3600)

with BrowserAgent(headless=headless) as agent:
    print(f"Navigateur prêt en {time.perf_counter() - t0:.1f}s")
    agent.goto('https://accounts.google.com/')
    agent.observe()
    create_account_button = agent.find("Créer un compte")
    if not create_account_button:
        stop("Impossible de trouver le bouton Créer un compte. Vérifiez la page et les sélecteurs.")
    print(agent.click(create_account_button))
    agent.observe()
    personal_account_button = agent.find("Pour mon usage personnel")
    if not personal_account_button:
        stop("Impossible de trouver le bouton Pour mon usage personnel. Vérifiez la page et les sélecteurs.")
    print(agent.click(personal_account_button))
    time.sleep(3)
    agent.observe()
    agent.page.keyboard.type("John", delay=100)
    agent.page.keyboard.press("Tab")
    agent.page.keyboard.type("Doe", delay=100)
    agent.page.keyboard.press("Enter")
    time.sleep(4)
    agent.observe()
    jourInput, moisInput, anneeInput,Genre,Suivant = agent.find("Jour"), agent.find("Mois"), agent.find("An"), agent.find("Genre"), agent.find("Suivant")
    if not jourInput or not moisInput or not anneeInput or not Genre or not Suivant:
        stop("Impossible de trouver les champs Jour, Mois, An, Genre ou Suivant. Vérifiez la page et les sélecteurs.")
    agent.fill(jourInput, "25")
    agent.press("Tab")
    agent.page.keyboard.type("s")
    agent.press("Tab")
    agent.fill(anneeInput, "2000")
    agent.press("Tab")
    agent.page.keyboard.type("h")
    agent.press("Enter")
    agent.page.keyboard.press("Tab")
    agent.page.keyboard.press("Tab")
    agent.click(Suivant)
    agent.observe()
    time.sleep(2)
    agent.page.keyboard.type("vonife2682@dcodesign.com", delay=100)
    agent.page.keyboard.press("Enter")
    agent.observe()
    
    time.sleep(1*3600)
    
    print("\nDémo terminée. Captures dans out/agent/")



def login_instagram_without2fa(agent : BrowserAgent):
    agent.page.goto("https://www.instagram.com/", wait_until="networkidle");
    agent.observe()
    
    if agent.find("Autoriser tous les cookies"):
        print(agent.click(agent.find("Autoriser tous les cookies")))
        time.sleep(2)
    
    agent.observe()
    login = agent.find("nom de profil")
    password = agent.find("mot de passe")
    if not login or not password:
        stop("Impossible de trouver les champs nom de profil ou mot de passe. Vérifiez la page et les sélecteurs.")
    print(agent.type_text(os.environ.get("INSTA_EMAIL"), login))
    print(agent.type_text(os.environ.get("INSTA_PASSWORD"), password))
    print(agent.page.keyboard.press("Enter"))

def create_instagram_account(agent : BrowserAgent):
    # 1. Ouvrir la page et l'analyser avec OmniParser
    print(agent.goto("https://www.instagram.com/accounts/emailsignup/"))
    agent.observe()
    autoriser_les_cookies = agent.find("Autoriser tous les cookies")
    if autoriser_les_cookies:
        print(agent.click(autoriser_les_cookies))
        time.sleep(2)
    agent.observe()
    autoriser_les_cookies = agent.find("Autoriser tous les cookies")
    if autoriser_les_cookies:
        print(agent.click(autoriser_les_cookies))
        time.sleep(2)
    
    agent.observe()
    emailInput = agent.find("mobile ou adresse e-mail")
    passwordInput = agent.find("mot de passe")
    
    if not emailInput or not passwordInput:
        stop("Impossible de trouver les champs email et mot de passe. Vérifiez la page et les sélecteurs.")
    
    print(agent.type_text(os.environ.get("INSTA_EMAIL"), emailInput))
    print(agent.type_text(os.environ.get("INSTA_PASSWORD"), passwordInput))
    
    
    dayInput,mountInput,yearInput = agent.find("jour"),agent.find("mois"),agent.find("année")
    if not dayInput or not mountInput or not yearInput:
        stop("Impossible de trouver les champs date de naissance. Vérifiez la page et les sélecteurs.")
    print(agent.type_text("25", dayInput))
    print(agent.page.keyboard.press("Enter"))
    print(agent.type_text("septembre", mountInput))
    print(agent.page.keyboard.press("Enter"))
    print(agent.type_text("2000", yearInput))
    print(agent.page.keyboard.press("Enter"))
    
    
    send = agent.find("Envoyer")
    if not send:
        stop("Impossible de trouver le bouton Envoyer. Vérifiez la page et les sélecteurs.")

    agent.click(send)
    
    
def wait_until_text_visible(agent : BrowserAgent, text : str, timeout : float = 10.0):
    """Attend jusqu'à ce que le texte soit visible sur la page."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        agent.observe()
        if agent.find(text):
            return True
        time.sleep(0.5)
    return False