import re
from typing import List, Dict

# Caractères financiers / mathématiques à conserver absolument
SAFE_CHARS = r"\$\%\€\+\-\=\/\\\:\;\(\)\[\]"

def clean_text(text: str) -> str:
    """
    Version SAFE : ne modifie pas :
        - les espaces
        - les tabulations
        - les retours ligne
        - les tableaux
        - les caractères financiers/mathématiques

    Seule action :
        - supprimer "Page X"
        - nettoyer les \r
        - retirer lignes totalement vides
    """
    if not text:
        return ""

    # Supprimer "Page 12" (ne touche pas aux tableaux)
    text = re.sub(r'\bPage\s*\d+\b', '', text, flags=re.IGNORECASE)

    # Supprimer les retours chariot
    text = text.replace("\r", "")

    # Supprimer les lignes vides (sans toucher aux espaces internes)
    cleaned_lines = []
    for line in text.split("\n"):
        # strip uniquement pour détecter vide
        if line.strip() != "":
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def remove_repeated_lines(docs: List[Dict], repetition_threshold: int = 20) -> List[Dict]:
    """
    SAFE VERSION :
        - ne touche PAS aux espaces
        - ne touche PAS aux symboles
        - ne touche PAS aux tableaux
        - supprime uniquement les lignes entières répétées (footer/header)
    """

    from collections import Counter

    # Récupération des lignes
    lines = []
    for doc in docs:
        for line in doc["content"].split("\n"):
            if line.strip():
                lines.append(line)

    # Compter répétitions
    counts = Counter(lines)

    # Sélectionner uniquement les lignes textuelles longues 
    repeated = {
        line for line, c in counts.items()
        if c > repetition_threshold and len(line.strip()) > 25
    }

    # Supprimer les lignes répétées proprement sans casser la structure
    for doc in docs:
        new_lines = []
        for line in doc["content"].split("\n"):
            if line not in repeated:
                new_lines.append(line)
        doc["content"] = "\n".join(new_lines).strip()

    return docs