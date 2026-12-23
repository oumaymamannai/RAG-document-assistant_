"""Jour 12 : questions de suivi ("Et le faible ?") grâce à la reformulation.

Usage :
    python jour12.py          # discussion dans le terminal (« nouveau » = repartir de zéro)
    python jour12.py test     # scénarios de test (reformulation + réponse finale)
"""
import re
import sys
import unicodedata

import ollama

sys.stdout.reconfigure(encoding="utf-8")

from jour9 import charger_index
from jour11 import repondre, MODELE, REFUS

NB_ECHANGES = 3      # échanges récents donnés au modèle de reformulation
MAX_REPONSE = 300    # on ne garde que le début de chaque réponse
NUM_CTX = 8192       # IDENTIQUE à jour11 : évite un rechargement du modèle par Ollama

# mots qui signalent une question de suivi vague
SUIVIS_VAGUES = ("detail", "exemple", "autre", "precision")
# "plus de détails", "à ce sujet"... : on rattache à la question précédente sans le modèle
DETAILS = re.compile(r"\b(plus de details?|details?|precisions?|a ce sujet)\b")
# question qui commence comme une suite : "et fort ?", "donc ?", "mais ..."
SUIVI_DEBUT = re.compile(r"^\s*(et|donc|alors|mais)\b")
# références impossibles à deviner : on demande une précision
AMBIGUS = ("autre", "exemple")

SYSTEME_REFORMULATION = """Tu reformules des questions pour un moteur de recherche documentaire.
On te donne le début d'une conversation puis une NOUVELLE question.
Règles :
- Réécris la nouvelle question pour qu'elle soit compréhensible SEULE, sans la conversation :
  remplace les pronoms et sous-entendus ("il", "son", "et le faible ?")
  par les termes précis de la conversation.
- N'ajoute AUCUN terme qui n'apparaît pas dans la conversation.
- Si la nouvelle question est déjà compréhensible seule, ou si elle parle d'un AUTRE sujet
  que la conversation, recopie-la telle quelle, sans rien ajouter.
- Ne réponds JAMAIS à la question.
- Réponds uniquement avec la question, sur une seule ligne, en français."""


def _sans_accents(t):
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


def _est_vague(question):
    """Question de suivi vague : 4 mots ou moins, ou mots comme 'détails', 'exemple'."""
    q = _sans_accents(question)
    return any(m in q for m in SUIVIS_VAGUES) or len(q.split()) <= 4


def _resume(historique):
    lignes = []
    for h in historique[-NB_ECHANGES:]:
        lignes.append(f"Question : {h['question']}")
        lignes.append(f"Réponse : {h['reponse'][:MAX_REPONSE]}")
    return "\n".join(lignes)


def reformuler(question, historique):
    """Renvoie une question autonome (ou la question d'origine en cas de doute)."""
    if not historique:                      # 1re question : rien à reformuler
        return question

    # "plus de détails à ce sujet" : on rattache à la question précédente, sans le modèle
    if DETAILS.search(_sans_accents(question)):
        return f"{historique[-1]['question']} ({question})"

    try:
        rep = ollama.chat(
            model=MODELE,
            messages=[
                {"role": "system", "content": SYSTEME_REFORMULATION},
                {"role": "user", "content": f"Conversation :\n{_resume(historique)}\n\n"
                                            f"Nouvelle question : {question}\n\nQuestion autonome :"},
            ],
            options={"temperature": 0, "num_ctx": NUM_CTX},
        )
    except Exception:
        return question                     # Ollama en panne : on continue sans reformuler

    lignes = rep["message"]["content"].strip().splitlines()
    texte = lignes[0] if lignes else ""
    texte = re.sub(r"^question( autonome)?\s*:\s*", "", texte, flags=re.I).strip(' "«»')

    # Garde-fou 1 : vide ou trop long = le modèle a répondu au lieu de reformuler
    if not texte or len(texte) > 3 * len(question) + 100:
        return question

    # Garde-fou 2 : une question NON vague doit garder un de ses mots importants,
    # sinon le modèle a changé de sujet
    if not _est_vague(question):
        mots_q = {m for m in re.findall(r"\w+", _sans_accents(question)) if len(m) > 4}
        mots_t = set(re.findall(r"\w+", _sans_accents(texte)))
        if mots_q and not (mots_q & mots_t):
            return question

    # Garde-fou 3 : pas de mots importants inventés (absents de la conversation et de la question)
    contexte = _sans_accents(_resume(historique) + " " + question)
    nouveaux = [m for m in re.findall(r"\w+", _sans_accents(texte))
                if len(m) > 5 and m not in contexte]
    if len(nouveaux) > 1:
        return question

    return texte


def preuve_pertinente(question, preuve):
    """La preuve doit contenir au moins un mot important de la question."""
    mots_q = {m for m in re.findall(r"\w+", _sans_accents(question)) if len(m) > 4}
    p = _sans_accents(str(preuve))
    return not mots_q or any(m in p for m in mots_q)


def _docs(sources):
    return {s.rsplit(", p. ", 1)[0] for s in sources}


def _demande_precision(question, message):
    """Réponse sans recherche : le bot demande de préciser au lieu de deviner."""
    return {"reponse": message, "trouve": False, "sources": [], "meilleur": 0.0, "tokens": 0,
            "raison": "demande de précision", "preuve": None, "verifie": False,
            "question_autonome": question, "demande": True}


def repondre_avec_historique(question, index, historique):
    """Comme repondre(), mais comprend les questions de suivi. Met l'historique à jour."""
    q = _sans_accents(question)

    # Cas 1 : "et fort ?" alors qu'on n'a aucun contexte (la question précédente a été refusée)
    if not historique and SUIVI_DEBUT.match(q):
        return _demande_precision(question,
            "Je n'ai pas de contexte pour comprendre ta question (la précédente n'a pas reçu "
            "de réponse). Écris-la en entier, avec le sujet : par exemple « Qu'est-ce que … ? »")

    # Cas 2 : "un exemple ?", "et l'autre ?" : référence impossible à deviner
    if historique and len(q.split()) <= 5 and any(m in q for m in AMBIGUS):
        return _demande_precision(question,
            f"Ta question est trop vague. Tu parles de « {historique[-1]['question']} » ? "
            "Reformule-la en nommant le sujet.")

    autonome = reformuler(question, historique)
    r = repondre(autonome, index)
    r["question_autonome"] = autonome

    # Un suivi reformulé est fragile : on contrôle plus strictement
    if autonome != question and r["trouve"]:
        mauvaise_preuve = not r["verifie"] or not preuve_pertinente(autonome, r["preuve"])
        # un suivi court doit rester dans le même cours que l'échange précédent
        change_de_cours = (historique and _est_vague(question)
                           and not (_docs(r["sources"]) & historique[-1]["docs"]))
        if mauvaise_preuve or change_de_cours:
            r["trouve"] = False
            r["reponse"] = REFUS
            r["sources"] = []
            r["raison"] = "suivi : preuve non pertinente ou cours différent"

    # On ne mémorise que les échanges réussis
    if r["trouve"]:
        historique.append({"question": autonome, "reponse": r["reponse"],
                           "docs": _docs(r["sources"])})
        del historique[:-NB_ECHANGES * 2]
    return r


# ---------------------------------------------------------------- tests

# (conversation, mots requis (au moins un), mots interdits, document attendu ; None = refus attendu)
SCENARIOS = [
    # le cours ne détaille pas la sécurité de l'ESB : un refus est attendu
    (["Qu'est-ce que l'ESB ?", "Et sa sécurité ?"],
     ["esb"], [], None),
    (["À quoi sert l'ESB (Enterprise Service Bus) ?", "Donne-moi plus de détails à ce sujet."],
     ["esb", "enterprise"], [], "SOA.pdf"),
    (["Quel est le rôle de la souche client ?", "Et la souche serveur ?"],
     ["serveur"], [], "Chap 3 RPC.pdf"),
    (["Qu'est-ce qu'un système centralisé ?", "Et un système réparti ?"],
     ["reparti"], [], "Chap 1 IntroGLSI.pdf"),
    (["Qu'est-ce qu'une socket ?", "C'est quoi un système expert ?"],
     ["expert"], ["socket"], "Introduction aux systèmes experts.pdf"),
    (["Qu'est-ce qu'une socket ?", "Quelle est la capitale de l'Australie ?"],
     ["australie"], ["socket"], None),
    # suites sans contexte ou ambiguës : le bot doit demander une précision (donc pas de réponse)
    (["Quelle est la capitale de l'Australie ?", "Et fort ?"],
     ["fort"], [], None),
    (["Qu'est-ce que l'ESB ?", "Un exemple ?"],
     ["exemple"], [], None),
]


def lancer_tests(index):
    bons = 0
    for conversation, requis, interdits, doc in SCENARIOS:
        historique = []
        for q in conversation:
            r = repondre_avec_historique(q, index, historique)
        texte = _sans_accents(r["question_autonome"])
        reformulation_ok = any(m in texte for m in requis) and not any(m in texte for m in interdits)
        if doc is None:
            reponse_ok = not r["trouve"]
        else:
            reponse_ok = r["trouve"] and any(s.startswith(doc + ", p.") for s in r["sources"])
        bon = reformulation_ok and reponse_ok
        bons += bon
        print(("OK  " if bon else "KO  ") + " -> ".join(conversation))
        print(f"    reformulée : {r['question_autonome']}  [{'ok' if reformulation_ok else 'KO'}]")
        print(f"    réponse    : {r['reponse'][:150]} | {r['sources']}  [{'ok' if reponse_ok else 'KO'}]")
        print(f"    raison     : {r['raison']} | vérifiée : {r['verifie']} | preuve : {str(r['preuve'])[:120]}")
    print(f"\nScénarios corrects : {bons}/{len(SCENARIOS)}")


if __name__ == "__main__":
    index = charger_index()
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        lancer_tests(index)
        raise SystemExit
    historique = []
    print(len(index), "morceaux chargés. « nouveau » = nouvelle conversation, « quit » = sortir.\n")
    while True:
        question = input("Vous : ").strip()
        if question.lower() == "quit":
            break
        if question.lower() == "nouveau":
            historique = []
            print("(nouvelle conversation)\n")
            continue
        if not question:
            continue
        r = repondre_avec_historique(question, index, historique)
        if r.get("demande"):                       # demande de précision : pas de recherche, pas de score
            print("Bot :", r["reponse"], "\n")
            continue
        if r["question_autonome"] != question:
            print(f"  [recherche faite avec : {r['question_autonome']}]")
        print("Bot :", r["reponse"])
        for ref in r["sources"]:
            print("  Source :", ref)
        if r["trouve"] and not r["verifie"]:
            print("  Attention : preuve non retrouvée dans les extraits, vérifie la source.")
        print(f"  (meilleur score : {r['meilleur']:.3f})\n")