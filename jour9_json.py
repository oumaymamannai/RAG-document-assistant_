import json
import time
from pathlib import Path

import ollama

from jour8 import charger_chunks

MODELE_EMBEDDING = "bge-m3"
FICHIER_INDEX = Path(__file__).parent / "index.json"
TAILLE_LOT = 16     # nombre de morceaux envoyés à Ollama à chaque appel


def construire_index():
    chunks, stats = charger_chunks()
    for nom, s in stats.items():
        nb = sum(1 for c in chunks if c["document"] == nom)
        print(f"{nom} : {s['pages']} pages, {s['vides']} vides, {nb} morceaux")
        if nb == 0:
            raise SystemExit(f"{nom} n'a produit aucun morceau : indexation annulée.")
    print(f"{len(chunks)} morceaux à vectoriser")
    debut = time.time()

    for i in range(0, len(chunks), TAILLE_LOT):
        lot = chunks[i:i + TAILLE_LOT]
        reponse = ollama.embed(model=MODELE_EMBEDDING, input=[c["texte"] for c in lot])
        for chunk, vecteur in zip(lot, reponse["embeddings"]):
            chunk["vecteur"] = vecteur
        fait = min(i + TAILLE_LOT, len(chunks))
        print(f"  {fait}/{len(chunks)}  ({time.time() - debut:.0f} s)")

    with open(FICHIER_INDEX, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print("Index sauvegardé :", FICHIER_INDEX)
    return chunks


def charger_index():
    with open(FICHIER_INDEX, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    construire_index()