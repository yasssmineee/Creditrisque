"""
Ingestion et nettoyage — Data Layer
=====================================

Point d'entrée unique pour le fichier source réel Base_depot.xlsx.
Aucun autre module n'est autorisé à lire ce fichier directement.

Opérations effectuées :
1. Lecture de la feuille Sheet2
2. Renommage des colonnes (suppression du tab dans CODECLIENT)
3. Sélection des colonnes utiles (suppression des colonnes parasites vides)
4. Suppression des lignes fantômes (en-têtes dupliqués internes)
5. Flagging des ENCOURS négatifs (conservation sans modification)
6. Validation de la devise (XOF uniquement)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


USEFUL_COLUMNS = ["CODECLIENT", "NUMEROCOMPTE", "DEVISE", "AGENCE", "TYPE_DE_DEPOT", "ENCOURS"]
VALID_DEVISE = "XOF"
VALID_DEPOT_TYPES = {"CSE", "PER", "PEP", "PEL", "DAT"}
SOURCE_SHEET = "Sheet2"


class DataIngestionError(Exception):
    pass


def ingest_and_clean(source_path: Path) -> pd.DataFrame:
    """Lit Base_depot.xlsx, nettoie et retourne un DataFrame propre.

    Retourne un DataFrame avec les colonnes :
    CODECLIENT, NUMEROCOMPTE, DEVISE, AGENCE, TYPE_DE_DEPOT,
    ENCOURS, flag_encours_negatif

    Les ENCOURS négatifs sont conservés avec flag_encours_negatif=True.
    Aucune imputation n'est effectuée — toute valeur modifiée doit être
    justifiable et traçable dans un cadre réglementaire.
    """
    if not Path(source_path).exists():
        raise DataIngestionError(f"Fichier source introuvable : {source_path}")

    raw = pd.read_excel(source_path, sheet_name=SOURCE_SHEET)
    n_raw = len(raw)

    # Renommage : CODECLIENT a un caractère tab résiduel dans le nom de colonne
    raw = raw.rename(columns={"CODECLIENT\t": "CODECLIENT"})

    # Sélection des colonnes utiles — les colonnes parasites (Column1, _1..._6,
    # DEPOTS, TAUX_COMISSIONS) sont à 0% ou quasi-0% de remplissage réel
    missing_cols = [c for c in USEFUL_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise DataIngestionError(
            f"Colonnes attendues absentes du fichier source : {missing_cols}. "
            f"Colonnes disponibles : {raw.columns.tolist()}"
        )
    df = raw[USEFUL_COLUMNS].copy()

    # Suppression des lignes fantômes : lignes où DEVISE != 'XOF' sont des
    # en-têtes dupliqués internes ou des artefacts de formatage Excel
    n_before = len(df)
    df = df[df["DEVISE"] == VALID_DEVISE].copy()
    n_ghost = n_before - len(df)

    # Suppression des lignes avec TYPE_DE_DEPOT invalide
    df = df[df["TYPE_DE_DEPOT"].isin(VALID_DEPOT_TYPES)].copy()

    # Suppression des lignes avec ENCOURS manquant
    df = df[df["ENCOURS"].notna()].copy()

    # Flag des ENCOURS négatifs : signal comportemental réel (découvert),
    # conservé sans modification — ne pas mettre à zéro ni exclure
    df["flag_encours_negatif"] = df["ENCOURS"] < 0

    df = df.reset_index(drop=True)

    return df, {
        "n_raw": n_raw,
        "n_clean": len(df),
        "n_ghost_rows": n_ghost,
        "n_encours_negatifs": int(df["flag_encours_negatif"].sum()),
        "n_encours_nuls": int((df["ENCOURS"] == 0).sum()),
        "n_clients_uniques": df["CODECLIENT"].nunique(),
        "n_comptes_uniques": df["NUMEROCOMPTE"].nunique(),
        "n_agences_uniques": df["AGENCE"].nunique(),
        "encours_total_xof": float(df["ENCOURS"].sum()),
    }
