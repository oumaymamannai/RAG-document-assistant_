import re, pymupdf
from pypdf import PdfReader

def suspects(t):
    return sorted(set(re.findall(r"[A-Za-zÀ-ÿ]{15,}", t)))

chemin = "pdfs/survey_rag_en.pdf"
lecteur = PdfReader(chemin)
doc = pymupdf.open(chemin)

a, b = set(), set()
for i in range(len(doc)):
    a |= set(suspects(lecteur.pages[i].extract_text() or ""))
    b |= set(suspects(doc[i].get_text(sort=True)))

print("pypdf seulement   :", sorted(a - b)[:25])
print("pymupdf seulement :", sorted(b - a)[:25])
print("les deux          :", sorted(a & b)[:25])