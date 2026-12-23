import sys
sys.stdout.reconfigure(encoding="utf-8")

import unicodedata
from jour9 import charger_index
from jour10 import rechercher
from jour11 import repondre, K, VERIFIER_PREUVE


def sans_accents(t):
    return "".join(c for c in unicodedata.normalize("NFD", t.lower())
                   if unicodedata.category(c) != "Mn")


# (question, document, pages acceptées, groupes de mots-clés requis, mots interdits)
# Un groupe = au moins un de ses mots doit apparaître. document None = refus attendu.
TESTS = [
    ("Qu'est-ce que la transparence de localisation dans un RPC ?", "Chap 3 RPC.pdf", {4}, [["identique", "meme"]], []),
    ("Quel est le rôle de la souche client (client stub) ?", "Chap 3 RPC.pdf", {10, 11, 13}, [["intercept"], ["distant"]], []),
    ("Quel est le principal inconvénient du LRPC (appel léger) ?", "Chap 3 RPC.pdf", {8}, [["meme machine", "meme ordinateur"]], []),
    ("Comment fonctionne l'algorithme Minimax ?", "Les algorithmes de jeux.pdf", {10, 11, 12}, [["min"], ["max"]], []),
    ("À quoi sert l'élagage alpha-bêta ?", "Les algorithmes de jeux.pdf", {13, 14, 15, 16, 17}, [["elag", "inutile", "branche"]], []),
    ("Pourquoi est-il impossible de générer tout l'espace d'états aux échecs ?", "Les algorithmes de jeux.pdf", {7, 8, 9}, [["combinatoire", "vaste", "nombre"]], []),
    ("Quelles sont les 4 propriétés d'un service SOA à retenir ?", "SOA.pdf", {4}, [["autonome"], ["contrat"]], []),
    ("Quelle différence entre couplage fort et couplage faible dans l'exemple de gestion de prêts ?", "SOA.pdf", {5}, [["fort"], ["faible"]], []),
    ("À quoi sert l'ESB (Enterprise Service Bus) ?", "SOA.pdf", {11}, [["rout", "transform", "echange", "communiq"]], []),
    ("Quelle est la différence entre SOA et services web ?", "SOA.pdf", {10}, [["concept"], ["technologie"]], []),
    # hors sujet total
    ("Quelle est la capitale de l'Australie ?", None, set(), [], []),
    ("Quel est le prix d'un abonnement ChatGPT ?", None, set(), [], []),
    # pièges proches du cours
    ("Comment installer Apache Tuscany ?", None, set(), [], []),
    ("Quel est le prix de WebSphere ESB ?", None, set(), [], []),
    ("Quel est le gain de performance chiffré du LRPC par rapport au RPC ?", None, set(), [], []),
    ("Qu'est-ce qu'un type simple en XML Schema ?", "IntroductionXML.pdf", {35, 36}, [["element"], ["attribut"]], []),
("Quels caractères sont interdits dans le contenu d'un élément XML ?", "IntroductionXML.pdf", {12}, [["<"], ["&"]], []),
("Qu'est-ce qu'une socket ?", "Chap 2 SocketGLSI.pdf", {5}, [["interface", "bidirectionnel"], ["processus"]], []),
("Qu'est-ce qu'un système réparti ?", "Chap 1 IntroGLSI.pdf", {6}, [["ordinateur", "machine"], ["reseau"]], []),
("Qu'est-ce qu'un système centralisé ?", "Chap 1 IntroGLSI.pdf", {5}, [["site unique", "meme machine", "une seule machine"]], []),
("Quelle différence entre un système réparti et un système centralisé ?", "Chap 1 IntroGLSI.pdf", {5, 6}, [["centralise"], ["reparti"]], []),
]


def verifier(r, doc, pages, requis, interdits):
    if doc is None:
        if r["trouve"]:
            return False, "INVENTION : a répondu alors que la réponse n'est pas dans les PDF"
        return True, "refus correct"
    if not r["trouve"]:
        return False, "REFUS À TORT : " + r["raison"]
    texte = sans_accents(r["reponse"])
    manquants = [g for g in requis if not any(sans_accents(m) in texte for m in g)]
    if manquants:
        return False, f"MOTS-CLÉS ABSENTS : {manquants}"
    presents = [m for m in interdits if sans_accents(m) in texte]
    if presents:
        return False, f"MOTS INTERDITS : {presents}"
    for ref in r["sources"]:
        nom, page = ref.rsplit(", p. ", 1)
        if nom == doc and int(page.strip()) in pages:
            return True, "ok"
    return False, "MAUVAISE SOURCE : " + str(r["sources"])


if __name__ == "__main__":
    index = charger_index()
    print(f"K = {K} | vérification de la preuve : {VERIFIER_PREUVE}\n")
    ok = recup = repondables = 0
    causes = []

    for question, doc, pages, requis, interdits in TESTS:
        recup_txt = "sans objet"
        if doc is not None:
            repondables += 1
            resultats = rechercher(question, index, k=K)
            rang = next((i for i, (s, c) in enumerate(resultats, start=1)
                         if c["document"] == doc and c["page"] in pages), None)
            recup += rang is not None
            recup_txt = f"OK (rang {rang}/{K})" if rang else "KO (page attendue absente)"

        r = repondre(question, index)
        bon, cause = verifier(r, doc, pages, requis, interdits)
        ok += bon
        if not bon:
            causes.append((question, cause))

        print(("OK  " if bon else "KO  ") + question)
        print("    récupération :", recup_txt, f"| meilleur score : {r['meilleur']:.3f}")
        print("    réponse :", r["reponse"][:200])
        print("    sources :", r["sources"], "| raison :", r["raison"], "| vérifiée :", r.get("verifie"))
        if not bon:
            print("    >>> cause :", cause)

    print(f"\nPages attendues retrouvées par la recherche : {recup}/{repondables}")
    print(f"Réponses correctes : {ok}/{len(TESTS)}")
    for q, c in causes:
        print(f" - {q}\n     {c}")