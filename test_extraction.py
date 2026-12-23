import re, pymupdf
from pypdf import PdfReader

def collés(t):
    return re.findall(r"[A-Za-zÀ-ÿ]{15,}", t)

for nom in ["survey_rag_en.pdf", "lewis_2020_rag.pdf"]:
    chemin = f"pdfs/{nom}"
    lecteur = PdfReader(chemin)
    doc = pymupdf.open(chemin)
    tot_a = tot_b = 0
    for i in range(len(doc)):
        tot_a += len(collés(lecteur.pages[i].extract_text() or ""))
        tot_b += len(collés(doc[i].get_text(sort=True)))
    print(f"{nom} : pypdf = {tot_a} mots suspects | pymupdf = {tot_b}")