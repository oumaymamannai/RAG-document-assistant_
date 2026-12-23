import json
import re
from difflib import SequenceMatcher
import ollama

from jour9 import charger_index
from jour10 import rechercher

MODELE = "llama3.1:8b"
K = 6
SEUIL = 0.43
SEUIL_PREUVE = 0.60   # sous ce score, la preuve doit être retrouvée dans les extraits
VERIFIER_PREUVE = False     # False : on garde la réponse même si la preuve n'est pas retrouvée
REFUS = "Je ne trouve pas la réponse dans les documents."

SYSTEME = """Tu es un assistant de recherche documentaire.
Règles :
- Réponds en français, en 4 phrases maximum.
- Les extraits peuvent être en anglais : reformule leur contenu en français dans le champ "reponse".
- Utilise UNIQUEMENT les extraits fournis, jamais tes connaissances générales.
- Réponds à la question exacte en privilégiant les extraits les mieux classés.
- Ne confonds pas un algorithme avec une amélioration de cet algorithme :
  un extrait qui décrit une optimisation ne suffit pas à expliquer l'algorithme de base.
- Si les extraits ne contiennent pas la réponse, mets "trouve" à false et
  "reponse" à "Je ne trouve pas la réponse dans les documents."
- Si la question demande une information précise (un chiffre, un prix, une procédure)
  que les extraits ne donnent pas, mets aussi "trouve" à false.
- Dans "sources", indique les numéros des extraits que tu as réellement utilisés.
- Dans "preuve", recopie MOT POUR MOT, sans la traduire, la phrase de l'extrait qui justifie ta réponse.
Réponds uniquement avec un JSON de la forme :
{"reponse": "...", "preuve": "...", "sources": [1, 2], "trouve": true}"""

def normaliser(texte):
    return re.sub(r"\W+", " ", texte.lower()).strip()
def compacter(t):
    return re.sub(r"\W+", "", t.lower())


def preuve_valide(preuve, extraits, numeros, min_car=40):
    p = compacter(str(preuve))
    if len(p) < min_car:
        return False
    for n in numeros:
        if isinstance(n, int) and n in extraits:
            e = compacter(extraits[n]["texte"])
            m = SequenceMatcher(None, p, e, autojunk=False).find_longest_match(0, len(p), 0, len(e))
            if m.size >= min_car:
                return True
    return False


def repondre(question, index):
    resultats = rechercher(question, index, k=K)
    meilleur = max(s for s, _ in resultats)

    # 1. Garde-fou : si même le meilleur passage est trop éloigné, pas d'appel au LLM
    if meilleur < SEUIL:
        return {"reponse": REFUS, "trouve": False, "sources": [], "meilleur": meilleur,
                "tokens": 0, "raison": "score sous le seuil", "preuve": None, "verifie": False}

    # 2. Contexte numéroté : le LLM ne voit que [1], [2]..., jamais le document ni la page
    extraits = {}
    blocs = []
    for numero, (score, morceau) in enumerate(resultats, start=1):
        extraits[numero] = morceau
        blocs.append(f"[{numero}] {morceau['texte']}")
    contexte = "\n\n".join(blocs)

    reponse = ollama.chat(
        model=MODELE,
        messages=[
            {"role": "system", "content": SYSTEME},
            {"role": "user", "content": f"Extraits :\n{contexte}\n\nQuestion : {question}"},
        ],
        format="json",
        options={"temperature": 0, "num_ctx": 8192},
    )
    tokens = reponse["prompt_eval_count"]

    # 3. Le modèle propose, ton code vérifie
    try:
        data = json.loads(reponse["message"]["content"])
    except json.JSONDecodeError:
        return {"reponse": "Réponse illisible du modèle.", "trouve": False, "sources": [],
                "meilleur": meilleur, "tokens": tokens, "raison": "JSON illisible",
                "preuve": None, "verifie": False}

    trouve = bool(data.get("trouve"))
    numeros = data.get("sources", [])
    if not isinstance(numeros, list):
        numeros = []
    preuve = data.get("preuve", "")

    # Extraits cités qui contiennent réellement la preuve
    valides = [n for n in numeros if preuve_valide(preuve, extraits, [n])]

    raison = "ok"
    if not trouve:
        raison = "le modèle dit ne pas trouver la réponse"
    elif not valides and meilleur < SEUIL_PREUVE:
        raison = "preuve non retrouvée et score faible"
        trouve = False

    if VERIFIER_PREUVE:
        retenues = valides
    else:
        retenues = [n for n in numeros if isinstance(n, int) and n in extraits]

    sources = []
    if trouve:
        for n in retenues:
            ref = f"{extraits[n]['document']}, p. {extraits[n]['page']}"
            if ref not in sources:
                sources.append(ref)

    return {"reponse": data.get("reponse", "") if trouve else REFUS,
            "trouve": trouve, "sources": sources, "meilleur": meilleur,
            "tokens": tokens, "raison": raison, "preuve": preuve,
            "verifie": bool(valides)}


DEBUG = True

if __name__ == "__main__":
    index = charger_index()
    print(len(index), "morceaux chargés\n")
    while True:
        question = input("Question (quit pour sortir) : ")
        if question.strip().lower() == "quit":
            break
        if not question.strip():
            continue
        r = repondre(question, index)
        print("\nRéponse :", r["reponse"])
        for ref in r["sources"]:
            print("  Source :", ref)
        if r["trouve"] and not r["verifie"]:
            print("  Attention : preuve non retrouvée dans les extraits, vérifie la source.")
        print(f"(meilleur score : {r['meilleur']:.3f} | tokens envoyés : {r['tokens']})")
        if DEBUG:
            print("  [debug] raison :", r["raison"])
            print("  [debug] preuve proposée :", r["preuve"])
        print()