"""
run_phase2b.py — Bootstrap ponctuel du schéma PostgreSQL
============================================================

PostgreSQL est désormais la source officielle du pipeline (staging/
features/risk/governance/reporting) — le chargement des données ne se fait
plus ici. Ce script ne fait que (re)créer le schéma ; il n'est plus une
étape de la séquence normale des phases (les Phases 1 et 2a écrivent
directement dans PostgreSQL dès leur exécution, voir run_phase1.py /
run_phase2a.py).

À exécuter une fois (ou après une modification du schéma) :
    python run_phase2b.py
    python run_phase2b.py --drop     # reset complet (⚠️ efface toutes les données)
"""

from __future__ import annotations
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

from data_engineering import test_connection, create_schema, get_table_counts


def main():
    print("=" * 70)
    print("Bootstrap du schéma PostgreSQL (staging/features/risk/governance/reporting)")
    print("=" * 70)

    drop_existing = "--drop" in sys.argv
    if drop_existing:
        print("\n⚠️  --drop : les schémas existants seront effacés (CASCADE).")

    print("\n[1/2] Test de connexion PostgreSQL ...")
    if not test_connection():
        raise RuntimeError("Connexion échouée — vérifier .env")

    print("\n[2/2] Création du schéma ...")
    result = create_schema(drop_existing=drop_existing)
    print(f"  Tables : {len(result['tables'])}  |  Index : {len(result['indexes'])}")
    for t in result["tables"]:
        print(f"    - {t}")

    print("\nComptages actuels :")
    for table, count in get_table_counts().items():
        print(f"  {table:<40} {count:>10,}")

    print("\n" + "=" * 70)
    print("SCHÉMA PRÊT")
    print("=" * 70)


if __name__ == "__main__":
    main()
