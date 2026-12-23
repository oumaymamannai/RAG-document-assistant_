import sys
sys.stdout.reconfigure(encoding="utf-8")
import json
from jour9 import charger_index

with open("index.json", encoding="utf-8") as f:
    ancien = json.load(f)
nouveau = charger_index()

print("morceaux :", len(ancien), "(json) /", len(nouveau), "(chroma)")
assert len(ancien) == len(nouveau), "nombre de morceaux différent"

ecart = 0.0
for a, n in zip(ancien, nouveau):
    assert (a["document"], a["page"], a["texte"]) == (n["document"], n["page"], n["texte"]), \
        f"différence sur {n['id']}"
    ecart = max(ecart, max(abs(x - y) for x, y in zip(a["vecteur"], n["vecteur"])))
print("textes identiques, écart max sur les vecteurs :", ecart)