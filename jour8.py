from pathlib import Path
from pypdf import PdfReader
import pymupdf
import re
import unicodedata

DOSSIER = Path(__file__).parent / "pdfs"
TAILLE = 700          # caractères par morceau
CHEVAUCHEMENT = 100    # caractères communs entre deux morceaux voisins
MIN_FIN = 350          # un dernier morceau plus court que ça est absorbé par le précédent
QUATRE_PAR_PAGE = {"SOA.pdf"}   # PDF imprimés à 4 diapos par page (2 x 2) : une diapo = une zone
MIN_DIAPO = 40         # une diapo qui a moins de caractères (titre seul, schéma) est ignorée


def nettoyer(texte):
    """Normalise le texte extrait d'un PDF."""
    texte = unicodedata.normalize("NFKC", texte)       # ﬁ -> fi, ﬂ -> fl
    texte = " ".join(texte.split())                    # un seul espace partout
    texte = re.sub(r"(\w)- (?=[a-zà-ÿ])", r"\1", texte)  # "knowl- edge" -> "knowledge"
    texte = re.sub(r"[\uf000-\uf8ff]", " ", texte)
    return texte


def decouper(texte, taille=TAILLE, chevauchement=CHEVAUCHEMENT, min_fin=MIN_FIN):
    """Découpe un texte en morceaux qui se chevauchent, sans couper les mots."""
    morceaux = []
    debut = 0
    while debut < len(texte):
        fin = debut + taille
        if len(texte) - fin < min_fin:             # le reste serait trop court :
            fin = len(texte)                       # on l'absorbe dans ce morceau
        else:
            espace = texte.rfind(" ", debut, fin)
            if espace > debut + chevauchement:
                fin = espace
        morceaux.append(texte[debut:fin].strip())
        if fin >= len(texte):
            break
        debut = fin - chevauchement
        suivant = texte.find(" ", debut, fin)      # avance jusqu'au prochain espace
        if suivant != -1:
            debut = suivant + 1
    return morceaux


def diapos(page):
    """Page à 4 diapos (2 x 2) -> 4 textes, un par diapo.

    On lit chaque zone séparément : le texte d'une diapo reste groupé, avec son
    titre en premier, au lieu d'être mélangé avec les diapos voisines.
    """
    w, h = page.rect.width, page.rect.height
    zones = [pymupdf.Rect(0, 0, w / 2, h / 2), pymupdf.Rect(w / 2, 0, w, h / 2),
             pymupdf.Rect(0, h / 2, w / 2, h), pymupdf.Rect(w / 2, h / 2, w, h)]
    return [page.get_text("text", clip=z, sort=True) for z in zones]


def charger_chunks():
    """Lit tous les PDF et renvoie les morceaux avec leur document et leur page."""
    chunks = []
    stats = {}
    for chemin in sorted(DOSSIER.glob("*.pdf")):
        lecteur = PdfReader(chemin)
        quatre = chemin.name in QUATRE_PAR_PAGE
        doc_mu = pymupdf.open(chemin) if quatre else None
        stats[chemin.name] = {"pages": len(lecteur.pages), "vides": 0}
        for numero, page in enumerate(lecteur.pages, start=1):
            if quatre:
                textes = diapos(doc_mu[numero - 1])
            else:
                textes = [page.extract_text() or ""]
            textes = [nettoyer(t) for t in textes]
            textes = [t for t in textes if len(t) >= (MIN_DIAPO if quatre else 1)]
            if not textes:
                stats[chemin.name]["vides"] += 1
                continue
            for texte in textes:
                for morceau in decouper(texte):
                    # "page" reste le numéro de page du PDF : evaluer.py n'a pas besoin de changer
                    chunks.append({"document": chemin.name, "page": numero, "texte": morceau})
    return chunks, stats

if __name__ == "__main__":
    chunks, stats = charger_chunks()

    for nom, s in stats.items():
        nb = sum(1 for c in chunks if c["document"] == nom)
        print(f"{nom} : {s['pages']} pages, {s['vides']} sans texte, {nb} morceaux")
    print("\nTotal :", len(chunks), "morceaux")

    for nom in stats:
        exemple = next((c for c in chunks if c["document"] == nom and c["page"] >= 3), None)
        if exemple:
            print(f"\n--- {exemple['document']}, p. {exemple['page']} ---")
            print(exemple["texte"])