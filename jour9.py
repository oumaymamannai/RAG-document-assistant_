"""Jour 9 (version Chroma) : l'index vit dans une base vectorielle au lieu de index.json.

Usage :
    python jour9.py migrer      # copie index.json -> Chroma, SANS recalculer les embeddings (rapide)
    python jour9.py construire  # relit les PDF, recalcule les embeddings, remplit Chroma (lent)

charger_index() garde le même format qu'avant (liste de dict avec "vecteur"),
donc jour10.py, jour11.py, evaluer.py et Diagnostic.py continuent de marcher
sans aucune modification. Le jour 2, on remplacera la boucle de cosinus de
rechercher() par une vraie requête Chroma.
"""
import json
import sys
import time
from pathlib import Path

import chromadb
import ollama

from jour8 import charger_chunks

MODELE_EMBEDDING = "bge-m3"
DOSSIER_CHROMA = Path(__file__).parent / "chroma_db"
FICHIER_JSON = Path(__file__).parent / "index.json"   # ancien index, gardé pour la migration
NOM_COLLECTION = "cours"
TAILLE_LOT = 16     # morceaux envoyés à Ollama (ou à Chroma) à chaque appel


def _client():
    return chromadb.PersistentClient(path=str(DOSSIER_CHROMA))


def _collection_neuve(client):
    """Supprime la collection si elle existe, puis la recrée en distance COSINUS.

    Par défaut Chroma utilise la distance L2 : sans cette option, les scores ne
    seraient plus comparables à ton SEUIL (0.43) ni à SEUIL_PREUVE (0.60).
    """
    try:
        client.delete_collection(NOM_COLLECTION)
    except Exception:
        pass    # elle n'existait pas encore
    return client.create_collection(NOM_COLLECTION, metadata={"hnsw:space": "cosine"})


def _ajouter(collection, chunks):
    """Ajoute des morceaux (avec leur "vecteur" déjà calculé) dans la collection."""
    for i in range(0, len(chunks), TAILLE_LOT):
        lot = chunks[i:i + TAILLE_LOT]
        collection.add(
            ids=[f"chunk_{j:05d}" for j in range(i, i + len(lot))],   # ordre stable
            embeddings=[c["vecteur"] for c in lot],
            documents=[c["texte"] for c in lot],
            metadatas=[{"document": c["document"], "page": c["page"]} for c in lot],
        )


def construire_index():
    """PDF -> morceaux -> embeddings (Ollama) -> Chroma."""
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

    collection = _collection_neuve(_client())
    _ajouter(collection, chunks)
    print(f"Chroma : {collection.count()} morceaux dans « {NOM_COLLECTION} » ({DOSSIER_CHROMA})")
    return chunks


def migrer_depuis_json():
    """Copie l'ancien index.json dans Chroma sans refaire les embeddings."""
    with open(FICHIER_JSON, encoding="utf-8") as f:
        chunks = json.load(f)
    collection = _collection_neuve(_client())
    _ajouter(collection, chunks)
    print(f"Migration : {collection.count()} morceaux copiés (index.json en avait {len(chunks)})")


def charger_index():
    """Relit toute la collection au format d'avant : [{document, page, texte, vecteur}, ...]."""
    collection = _client().get_collection(NOM_COLLECTION)
    res = collection.get(include=["documents", "metadatas", "embeddings"])
    chunks = []
    for id_, texte, meta, vecteur in zip(res["ids"], res["documents"],
                                         res["metadatas"], res["embeddings"]):
        chunks.append({
            "id": id_,
            "document": meta["document"],
            "page": meta["page"],
            "texte": texte,
            "vecteur": vecteur.tolist() if hasattr(vecteur, "tolist") else list(vecteur),
        })
    chunks.sort(key=lambda c: c["id"])   # même ordre qu'à l'indexation (départage les égalités BM25)
    return chunks


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "construire"
    if action == "migrer":
        migrer_depuis_json()
    elif action == "construire":
        construire_index()
    else:
        raise SystemExit("Usage : python jour9.py [migrer|construire]")
    