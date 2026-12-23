
import math
import re
import unicodedata
from collections import Counter

import ollama

from jour9 import charger_index

MODELE_EMBEDDING = "bge-m3"
K = 6    # nombre de morceaux retenus
RRF = 60 # constante classique de la fusion par rangs (Reciprocal Rank Fusion)

# (question, document attendu, page attendue) : complète avec tes propres questions
TESTS = [
    ("Quelles sont les trois étapes du RAG naïf ?", "survey_rag_en.pdf", 3),
    ("Quelle est la différence entre RAG-Sequence et RAG-Token ?", "lewis_2020_rag.pdf", 3),
]

# Mots trop courants pour aider la recherche par mots-clés
MOTS_VIDES = set("""le la les de du des un une d l a au aux et en est sont que qui quel quelle
quelles quels dans pour par sur ce cette ces il elle on ne pas se sa son ses ou comment
pourquoi quoi""".split())


def cosinus(a, b):
    produit = sum(x * y for x, y in zip(a, b))
    norme_a = math.sqrt(sum(x * x for x in a))
    norme_b = math.sqrt(sum(y * y for y in b))
    return produit / (norme_a * norme_b)


def mots(texte):
    """Texte -> liste de mots simplifiés : minuscules, sans accents, sans mots vides, pluriel retiré."""
    texte = "".join(c for c in unicodedata.normalize("NFD", texte.lower())
                    if unicodedata.category(c) != "Mn")
    resultat = []
    for m in re.findall(r"\w+", texte):
        if m in MOTS_VIDES:
            continue
        if len(m) > 3 and m.endswith("s"):
            m = m[:-1]                      # service / services
        resultat.append(m)
    return resultat


_cache = {}


def _preparer(index):
    """Calcule une seule fois les statistiques de mots de tous les morceaux."""
    cle = id(index)
    if cle not in _cache:
        docs = [mots(c["texte"]) for c in index]
        _cache[cle] = {
            "tf": [Counter(d) for d in docs],
            "longueur": [len(d) for d in docs],
            "df": Counter(m for d in docs for m in set(d)),
            "moyenne": sum(len(d) for d in docs) / len(docs),
        }
    return _cache[cle]


def scores_motscles(question, index, k1=1.5, b=0.75):
    """Score BM25 de chaque morceau : plus il partage de mots RARES avec la question, plus il est haut."""
    p = _preparer(index)
    n = len(index)
    scores = []
    for tf, longueur in zip(p["tf"], p["longueur"]):
        s = 0.0
        for m in set(mots(question)):
            f = tf.get(m, 0)
            if f:
                idf = math.log(1 + (n - p["df"][m] + 0.5) / (p["df"][m] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * longueur / p["moyenne"]))
        scores.append(s)
    return scores


def _rangs(scores):
    ordre = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    rangs = [0] * len(scores)
    for rang, i in enumerate(ordre, start=1):
        rangs[i] = rang
    return rangs


def rechercher(question, index, k=K):
    """Renvoie les k meilleurs morceaux : [(score_cosinus, morceau), ...].

    L'ORDRE vient de la fusion de deux classements : par sens (embeddings) et par
    mots-clés (BM25). Le SCORE renvoyé reste le cosinus, donc SEUIL et SEUIL_PREUVE
    gardent leur signification.
    """
    reponse = ollama.embed(model=MODELE_EMBEDDING, input=[question])
    vecteur = reponse["embeddings"][0]
    cos = [cosinus(vecteur, c["vecteur"]) for c in index]
    bm = scores_motscles(question, index)

    rang_cos, rang_bm = _rangs(cos), _rangs(bm)
    fusion = [1 / (RRF + rang_cos[i]) + (1 / (RRF + rang_bm[i]) if bm[i] > 0 else 0)
              for i in range(len(index))]
    ordre = sorted(range(len(index)), key=lambda i: fusion[i], reverse=True)
    retenus = ordre[:k]
    meilleur_sens = rang_cos.index(1)       # le morceau n°1 selon le sens (embeddings)
    if meilleur_sens not in retenus:
        retenus[-1] = meilleur_sens         # on ne le perd jamais : SEUIL reste fiable
    return [(cos[i], index[i]) for i in retenus]


def afficher(resultats):
    for rang, (score, c) in enumerate(resultats, start=1):
        print(f"{rang}. {score:.3f}  {c['document']}, p. {c['page']}")
        print("    ", c["texte"][:200], "...")


def lancer_tests(index):
    trouves = 0
    for question, doc, page in TESTS:
        resultats = rechercher(question, index)
        rang = next((i for i, (s, c) in enumerate(resultats, start=1)
                     if c["document"] == doc and c["page"] == page), None)
        if rang:
            trouves += 1
        etat = f"trouvé au rang {rang}" if rang else f"NON trouvé dans le top {K}"
        print(f"- {question}\n    attendu : {doc}, p. {page} -> {etat}")
    print(f"\nRésultat : {trouves}/{len(TESTS)} questions de test réussies\n")


if __name__ == "__main__":
    index = charger_index()
    print(len(index), "morceaux chargés\n")
    lancer_tests(index)

    while True:
        question = input("Question (quit pour sortir) : ")
        if question.strip().lower() == "quit":
            break
        if question.strip():
            afficher(rechercher(question, index))
            print()