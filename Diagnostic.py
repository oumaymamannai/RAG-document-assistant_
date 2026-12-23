"""Usage : python diagnostic.py "question" [mot_attendu]

Montre les K morceaux envoyés au modèle et, si on donne un mot_attendu
(un mot qui doit figurer dans LE bon morceau), à quel rang ce morceau arrive
dans le classement complet. Ne modifie aucun de tes fichiers.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from jour9 import charger_index
from jour10 import rechercher
from jour11 import repondre, K

question = sys.argv[1]
mot = sys.argv[2].lower() if len(sys.argv) > 2 else None

index = charger_index()
classement = rechercher(question, index, k=len(index))   # classement complet

print(f"=== Les {K} morceaux vus par le modèle ===")
for rang, (score, c) in enumerate(classement[:K], start=1):
    marque = f"   <== contient « {mot} »" if mot and mot in c["texte"].lower() else ""
    print(f"[{rang}] {score:.3f}  {c['document']}, p. {c['page']}{marque}")
    print("     ", c["texte"][:300], "\n")

if mot:
    rangs = [r for r, (s, c) in enumerate(classement, start=1) if mot in c["texte"].lower()]
    print(f"Morceaux contenant « {mot} » : rangs {rangs[:10]} sur {len(classement)}")
    print("=> " + ("dans le top K : le problème vient du LLM / du prompt"
                   if rangs and rangs[0] <= K
                   else "HORS du top K : le problème vient de la récupération / du découpage"))

r = repondre(question, index)
print("\n=== Réponse du bot ===")
print("réponse :", r["reponse"])
print("preuve  :", r["preuve"])
print("sources :", r["sources"], "| vérifiée :", r["verifie"], "| raison :", r["raison"])