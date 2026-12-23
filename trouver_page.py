import sys, pymupdf, re
nom, phrase = sys.argv[1], sys.argv[2].lower()
doc = pymupdf.open(f"pdfs/{nom}")
for i, p in enumerate(doc, start=1):
    if phrase in re.sub(r"\s+", " ", p.get_text()).lower():
        print("page", i)