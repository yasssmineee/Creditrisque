import os
import pdfplumber
import camelot
from doctr.io import DocumentFile
from typing import List, Dict
from .text_cleaning import clean_text
from .ocr_loader import get_ocr_model
from PIL import Image

def extract_tables(path: str) -> List[List[List[str]]]:
    """Essaye d'extraire les tableaux avec Camelot ou pdfplumber"""
    tables_data = []
    try:
        camelot_tables = camelot.read_pdf(path, pages='all', flavor='lattice')
        if camelot_tables.n > 0:
            for table in camelot_tables:
                tables_data.append(table.data)
    except Exception as e:
        print(f"Camelot a échoué : {e}")

    if not tables_data:
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    for table in page.extract_tables():
                        tables_data.append(table)
        except Exception as e:
            print(f"pdfplumber a échoué pour les tables : {e}")

    return tables_data


def ocr_with_doctr(file_path: str) -> List[Dict]:
    """OCR Doctr pour PDF ou images"""
    print(f"OCR Doctr lancé pour {os.path.basename(file_path)} ...")
    model = get_ocr_model()
    
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".png", ".jpg", ".jpeg"]:
        doc = DocumentFile.from_images([file_path])
    else:
        doc = DocumentFile.from_pdf(file_path)

    result = model(doc)

    pages_data = []
    for i, page in enumerate(result.pages):
        text = " ".join([w.value for block in page.blocks for line in block.lines for w in line.words])
        pages_data.append({
            "content": clean_text(text),
            "source": os.path.basename(file_path),
            "page": i + 1
        })
    return pages_data


def load_pdfs(pdf_dir: str) -> List[Dict]:
    """Charge PDF et images, extrait texte, tableaux et OCR si nécessaire"""
    docs = []
    files = sorted([f for f in os.listdir(pdf_dir) if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg"))])

    for file in files:
        path = os.path.join(pdf_dir, file)
        print(f"\nLecture du fichier : {file}")

        ext = os.path.splitext(file)[1].lower()

        if ext == ".pdf":
            try:
                # Extraction texte avec pdfplumber
                with pdfplumber.open(path) as pdf:
                    total_text = ""
                    for i, page in enumerate(pdf.pages):
                        text = clean_text(page.extract_text() or "")
                        total_text += text
                        docs.append({
                            "content": text,
                            "source": file,
                            "page": i + 1
                        })

                # Extraction des tableaux
                tables = extract_tables(path)
                if tables:
                    print(f"Tables détectées dans {file} : {len(tables)}")
                    for t_idx, table in enumerate(tables):
                        docs.append({
                            "content": " ".join([" ".join(row) for row in table]),
                            "source": file,
                            "page": f"table_{t_idx+1}"
                        })

                # Si peu de texte → OCR
                if len(total_text.strip()) < 50:
                    print(f"Peu de texte détecté — OCR Doctr utilisé pour {file}")
                    docs.extend(ocr_with_doctr(path))

            except Exception as e:
                print(f"Erreur lecture PDF {file}: {e}")
                print("Tentative OCR Doctr...")
                docs.extend(ocr_with_doctr(path))

        else:
            # Pour images → OCR direct
            docs.extend(ocr_with_doctr(path))

    print(f"\n{len(docs)} pages extraites depuis {len(files)} fichiers.")
    return docs