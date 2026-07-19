"""
Segmentation Retail / Corporate — Data Layer
==============================================

Segmente les clients en deux populations selon leur encours agrégé total.
La segmentation est effectuée au niveau client (CODECLIENT), pas au niveau
compte (NUMEROCOMPTE) — un même client peut détenir plusieurs comptes.

Règle de segmentation :
  CORPORATE : encours_total_xof >= SEUIL_CORPORATE
  RETAIL     : encours_total_xof <  SEUIL_CORPORATE

Le seuil de 50 000 000 XOF correspond au ~99,7ème percentile de la
distribution d'encours agrégé par client, produisant une segmentation
cohérente avec l'intuition métier (concentration de l'encours sur un
faible nombre de clients Corporate).

Aucune variable socio-démographique explicite n'est disponible dans le
fichier source pour discriminer les clients. L'encours est le seul
signal discriminant disponible.
"""

from __future__ import annotations

import pandas as pd


SEUIL_CORPORATE_XOF = 50_000_000  # 50 millions XOF


def segment_clients(depot_clean: pd.DataFrame) -> pd.DataFrame:
    """Agrège les comptes par client et assigne le segment RETAIL/CORPORATE.

    Input  : DataFrame nettoyé de ingest_and_clean()
    Output : DataFrame client avec colonnes :
             CODECLIENT, AGENCE, encours_total_xof, nb_comptes,
             has_dat_institutionnel, segment
    """
    agg = depot_clean.groupby("CODECLIENT").agg(
        AGENCE=("AGENCE", "first"),
        encours_total_xof=("ENCOURS", "sum"),
        nb_comptes=("NUMEROCOMPTE", "count"),
        has_dat_institutionnel=("TYPE_DE_DEPOT", lambda x: (x == "DAT").any()),
    ).reset_index()

    agg["segment"] = agg["encours_total_xof"].apply(
        lambda e: "CORPORATE" if e >= SEUIL_CORPORATE_XOF else "RETAIL"
    )

    return agg
