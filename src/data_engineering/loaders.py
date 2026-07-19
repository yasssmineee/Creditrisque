"""
Loaders — Chargement DataFrames en mémoire → PostgreSQL (schéma staging)
==========================================================================

Charge les DataFrames produits par les Phases 1 et 2a directement dans le
schéma `staging` — plus de relecture de parquet intermédiaire, les
DataFrames sont passés en mémoire par le script appelant juste après leur
génération. Utilise psycopg2 `execute_values` pour les insertions batch.

Chaque loader (sauf dim_time/dim_product, statiques) prend un `run_id`
(créé par `runs.start_run()`) et l'écrit dans chaque ligne — jamais de
TRUNCATE, chaque run est conservé.

Ordre de chargement respectant les contraintes de clés étrangères :
  1. dim_time       (référencée par dim_macro, fact_monthly_dpd_panel)
  2. dim_macro      (référence dim_time)
  3. dim_client     (référencée par fact_credit_accounts)
  4. dim_product    (référencée par fact_credit_accounts)
  5. fact_credit_accounts  (référence dim_client, dim_product)
  6. fact_monthly_dpd_panel
  7. fact_quarterly_rating_panel
  8. fact_defaults_recovery
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import psycopg2.extras


BATCH_SIZE = 5_000


def _clean(val):
    """Convertit NaN/NaT/numpy types en types Python natifs pour PostgreSQL."""
    if val is None:
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    if hasattr(val, 'item'):   # numpy scalar → Python natif
        val = val.item()
    if isinstance(val, float) and np.isnan(val):
        return None
    return val


def _rows(df: pd.DataFrame, cols: list[str]) -> list[tuple]:
    return [
        tuple(_clean(row[c]) for c in cols)
        for _, row in df[cols].iterrows()
    ]


def load_stg_client_segments(conn, run_id: int, segments: pd.DataFrame) -> int:
    """Charge staging.stg_client_segments depuis le DataFrame produit par segment_clients()."""
    rows = [
        (
            run_id, str(r["CODECLIENT"]), str(r["segment"]),
            str(r["AGENCE"]) if pd.notna(r.get("AGENCE")) else None,
            float(r["encours_total_xof"]) if pd.notna(r["encours_total_xof"]) else None,
            int(r["nb_comptes"]) if pd.notna(r.get("nb_comptes")) else None,
            bool(r["has_dat_institutionnel"]) if pd.notna(r.get("has_dat_institutionnel")) else None,
        )
        for _, r in segments.iterrows()
    ]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO staging.stg_client_segments
               (run_id, CODECLIENT, segment, agence, encours_total_xof,
                nb_comptes, has_dat_institutionnel)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_dim_time(conn) -> int:
    """Charge dim_time (60 mois × attributs dérivés) — statique, idempotent, sans run_id."""
    rows = []
    for month in range(1, 61):
        quarter     = (month - 1) // 3 + 1
        year_sim    = (month - 1) // 12 + 1
        period_label = f"M{month:02d}"
        is_end_of_q = (month % 3 == 0)
        rows.append((month, quarter, year_sim, period_label, is_end_of_q))
    cols = "(month, quarter, year_sim, period_label, is_end_of_quarter)"
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            f"INSERT INTO staging.dim_time {cols} VALUES %s ON CONFLICT DO NOTHING",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_dim_macro(conn, run_id: int, macro_df: pd.DataFrame) -> int:
    """Charge dim_macro depuis le DataFrame macro_baseline en mémoire."""
    df = macro_df.copy()
    df["quarter"] = (df["month"] - 1) // 3 + 1
    cols = ["month", "quarter", "taux_directeur_bceao", "croissance_pib_annualisee",
            "inflation_yoy", "taux_chomage", "dev_taux", "dev_croissance",
            "dev_inflation", "dev_chomage"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO staging.dim_macro
                (run_id, month, quarter, taux_directeur_bceao, croissance_pib_annualisee,
                 inflation_yoy, taux_chomage, dev_taux, dev_croissance,
                 dev_inflation, dev_chomage)
                VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_dim_client(conn, run_id: int, segments: pd.DataFrame, corp_accounts: pd.DataFrame) -> int:
    """Charge dim_client depuis client_segments + les clients Corporate synthétiques (CORP_XXXXX)."""
    synth_codes = corp_accounts[~corp_accounts["is_real_client"]]["CODECLIENT"].unique()

    real_rows = []
    for _, row in segments.iterrows():
        real_rows.append((
            run_id,
            str(row["CODECLIENT"]),
            str(row["segment"]),
            str(row["AGENCE"]) if pd.notna(row.get("AGENCE")) else None,
            float(row["encours_total_xof"]) if pd.notna(row["encours_total_xof"]) else None,
            int(row["nb_comptes"]) if pd.notna(row.get("nb_comptes")) else None,
            bool(row["has_dat_institutionnel"]) if pd.notna(row.get("has_dat_institutionnel")) else None,
            True,
        ))
    synth_client_rows = [
        (run_id, str(code), "CORPORATE", None, None, None, None, False)
        for code in synth_codes
    ]
    all_rows = real_rows + synth_client_rows

    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO staging.dim_client
               (run_id, CODECLIENT, segment, agence, encours_depot_xof,
                nb_comptes_depot, has_dat_institutionnel, is_real_client)
               VALUES %s ON CONFLICT DO NOTHING""",
            all_rows, page_size=BATCH_SIZE
        )
    return len(all_rows)


def load_dim_product(conn) -> int:
    """Charge dim_product avec les types de crédit Retail et Corporate — statique, sans run_id."""
    products = [
        ("CONSO",          "RETAIL",     "Crédit consommation",       12, 48),
        ("EQUIPEMENT",     "RETAIL",     "Crédit équipement",          24, 72),
        ("IMMOBILIER",     "RETAIL",     "Crédit immobilier",          60, 180),
        ("BFR",            "CORPORATE",  "Besoin en fonds de roulement", 6, 24),
        ("INVESTISSEMENT", "CORPORATE",  "Crédit d'investissement",    12, 84),
    ]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO staging.dim_product
               (loan_type, segment, product_label,
                typical_duration_min, typical_duration_max)
               VALUES %s ON CONFLICT DO NOTHING""",
            products, page_size=BATCH_SIZE
        )
    return len(products)


def _get_client_fk_map(conn, run_id: int) -> dict:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT CODECLIENT, client_id FROM staging.dim_client WHERE run_id = %s",
            (run_id,),
        )
        return {r[0]: r[1] for r in cur.fetchall()}


def _get_product_fk_map(conn) -> dict:
    with conn.cursor() as cur:
        cur.execute("SELECT loan_type || '|' || segment, product_id FROM staging.dim_product")
        return {r[0]: r[1] for r in cur.fetchall()}


def load_fact_credit_accounts(conn, run_id: int, retail: pd.DataFrame, corp: pd.DataFrame) -> int:
    """Charge fact_credit_accounts (Retail + Corporate)."""
    client_map  = _get_client_fk_map(conn, run_id)
    product_map = _get_product_fk_map(conn)

    rows = []

    for _, r in retail.iterrows():
        rows.append((
            run_id,
            str(r["account_id"]), str(r["CODECLIENT"]), "RETAIL", str(r["loan_type"]),
            int(r["origination_month"]), None,
            float(r["credit_amount_xof"]), int(r["duration_months"]), float(r["annual_rate"]),
            float(r["monthly_payment_xof"]), str(r["type_garantie"]),
            _clean(float(r["ratio_couverture"])),
            str(r["profession"]), str(r["stabilite_profil"]),
            float(r["revenu_mensuel_xof"]), float(r["dti"]),
            int(r["n_restructurations"]), int(r["max_dpd_previous"]),
            None, None, None, None, None, None, None, None, None, True,
            client_map.get(str(r["CODECLIENT"])),
            product_map.get(f"{r['loan_type']}|RETAIL"),
        ))

    for _, r in corp.iterrows():
        rows.append((
            run_id,
            str(r["account_id"]), str(r["CODECLIENT"]), "CORPORATE", str(r["loan_type"]),
            None, int(r["origination_quarter"]),
            float(r["credit_amount_xof"]), int(r["duration_months"]), float(r["annual_rate"]),
            None, str(r["type_garantie"]), _clean(float(r["ratio_couverture"])),
            None, None, None, None, None, None,
            str(r["secteur"]), str(r["taille"]), str(r["rating_initial"]),
            float(r["z_score_initial"]),
            float(r["WC_TA_initial"]), float(r["RE_TA_initial"]),
            float(r["EBIT_TA_initial"]), float(r["BVE_TL_initial"]), float(r["S_TA_initial"]),
            bool(r["is_real_client"]),
            client_map.get(str(r["CODECLIENT"])),
            product_map.get(f"{r['loan_type']}|CORPORATE"),
        ))

    cols = """(run_id, account_id, CODECLIENT, segment, loan_type,
              origination_month, origination_quarter,
              credit_amount_xof, duration_months, annual_rate,
              monthly_payment_xof, type_garantie, ratio_couverture,
              profession, stabilite_profil, revenu_mensuel_xof, dti,
              n_restructurations, max_dpd_previous,
              secteur, taille, rating_initial, z_score_initial,
              wc_ta_initial, re_ta_initial, ebit_ta_initial, bve_tl_initial, s_ta_initial,
              is_real_client, client_fk, product_fk)"""

    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            f"INSERT INTO staging.fact_credit_accounts {cols} VALUES %s ON CONFLICT DO NOTHING",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_monthly_dpd_panel(conn, run_id: int, panel: pd.DataFrame) -> int:
    """Charge fact_monthly_dpd_panel depuis le panel mensuel Retail en mémoire."""
    rows = [
        (run_id, str(r["account_id"]), int(r["month"]), int(r["dpd_state"]),
         bool(r["is_default"]), int(r["consecutive_90plus"]))
        for _, r in panel.iterrows()
    ]
    with conn.cursor() as cur:
        for i in range(0, len(rows), BATCH_SIZE):
            psycopg2.extras.execute_values(
                cur,
                """INSERT INTO staging.fact_monthly_dpd_panel
                   (run_id, account_id, month, dpd_state, is_default, consecutive_90plus)
                   VALUES %s ON CONFLICT DO NOTHING""",
                rows[i:i+BATCH_SIZE], page_size=BATCH_SIZE
            )
    return len(rows)


def load_fact_quarterly_rating_panel(conn, run_id: int, panel: pd.DataFrame) -> int:
    """Charge fact_quarterly_rating_panel depuis le panel trimestriel Corporate en mémoire."""
    rows = [
        (run_id, str(r["account_id"]), int(r["quarter"]), str(r["rating"]),
         bool(r["is_default"]), int(r["consecutive_ccc_d"]),
         float(r["utilisation_taux"]) if pd.notna(r["utilisation_taux"]) else None)
        for _, r in panel.iterrows()
    ]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO staging.fact_quarterly_rating_panel
               (run_id, account_id, quarter, rating, is_default, consecutive_ccc_d, utilisation_taux)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_shap_global(conn, run_id: int, df: pd.DataFrame) -> int:
    """Charge risk.fact_shap_global — une ligne par (segment, algo, feature)."""
    cols = ["segment", "algo", "role", "feature", "shap_mean_abs", "shap_std", "rank"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_shap_global
               (run_id, segment, algo, role, feature, shap_mean_abs, shap_std, rank)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_shap_decisions(conn, run_id: int, df: pd.DataFrame) -> int:
    """Charge risk.fact_shap_decisions (format long, une ligne par feature/décision)."""
    cols = ["decision_id", "account_id", "segment", "algo", "model_name",
            "feature_name", "shap_value", "feature_value", "prediction", "rank", "timestamp"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_shap_decisions
               (run_id, decision_id, account_id, segment, algo, model_name,
                feature_name, shap_value, feature_value, prediction, rank, "timestamp")
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_ifrs9_ecl(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["account_id", "segment", "stage", "pd_12m", "pd_lifetime",
            "pd_used", "pd_type", "lgd", "ead_xof", "ecl_xof"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_ifrs9_ecl
               (run_id, account_id, segment, stage, pd_12m, pd_lifetime,
                pd_used, pd_type, lgd, ead_xof, ecl_xof)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_ifrs9_km_curves(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["segment", "time", "survival_proba", "default_proba"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_ifrs9_km_curves
               (run_id, segment, "time", survival_proba, default_proba)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_stress_scenarios(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["scenario", "ecl_total_mxof", "coverage_ratio_pct", "el_mxof",
            "var_95_mxof", "cvar_95_mxof", "ul_mxof", "pd_mult_retail", "pd_mult_corporate"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_stress_scenarios
               (run_id, scenario, ecl_total_mxof, coverage_ratio_pct, el_mxof,
                var_95_mxof, cvar_95_mxof, ul_mxof, pd_mult_retail, pd_mult_corporate)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_stress_ecl(conn, run_id: int, scenario: str, df: pd.DataFrame) -> int:
    cols = ["account_id", "segment", "stage", "pd_used", "pd_type", "lgd", "ead_xof", "ecl_xof"]
    rows = [(run_id, scenario, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_stress_ecl
               (run_id, scenario, account_id, segment, stage, pd_used, pd_type, lgd, ead_xof, ecl_xof)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_mc_loss_percentiles(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["percentile", "loss_mxof"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_mc_loss_percentiles (run_id, percentile, loss_mxof)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_portfolio(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["pct_refused", "n_refused", "n_residual", "ecl_mxof", "ead_mxof",
            "coverage_pct", "raroc", "raroc_pct", "delta_raroc_pp",
            "profit_net_mxof", "pd_moy_pond_pct", "above_hurdle"]
    rows = [(run_id, *r) for r in _rows(df, cols)]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO risk.fact_portfolio
               (run_id, pct_refused, n_refused, n_residual, ecl_mxof, ead_mxof,
                coverage_pct, raroc, raroc_pct, delta_raroc_pp,
                profit_net_mxof, pd_moy_pond_pct, above_hurdle)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_profitability(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["account_id", "segment", "stage", "pd_used", "lgd", "ead_xof",
            "annual_rate", "taux_suggere", "revenu_net_xof", "el_xof", "opex_xof",
            "capital_eco_xof", "raroc", "hurdle_rate", "eva_xof",
            "above_hurdle", "taux_sous_prix", "marge_nette_pct"]
    available = [c for c in cols if c in df.columns]
    rows = [(run_id, *r) for r in _rows(df, available)]
    placeholders = ", ".join(available)
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            f"""INSERT INTO risk.fact_profitability (run_id, {placeholders})
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_decisions(conn, run_id: int, df: pd.DataFrame) -> int:
    cols = ["decision_id", "account_id", "segment", "pd_used", "lgd", "ead_xof",
            "ecl_xof", "raroc", "stage", "taux_suggere", "annual_rate",
            "decision", "decision_label", "rule_triggered", "above_hurdle",
            "conditions", "confidence", "top_risk_factors"]
    import json as _json
    rows = []
    for _, r in df.iterrows():
        row = [run_id]
        for c in cols:
            v = r.get(c)
            if c in ("conditions", "top_risk_factors"):
                v = _json.dumps(list(v) if isinstance(v, (list, tuple)) else (v or []), default=str)
            row.append(_clean(v))
        rows.append(tuple(row))
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            f"""INSERT INTO risk.fact_decisions (run_id, {", ".join(cols)})
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_dq_check_results(conn, run_id: int, phase: str, report) -> int:
    """Persiste un DQReport (src/governance/dq_checks.py) dans
    governance.dq_check_results — appelé pour chaque table passée au DQ Gate,
    que le résultat soit pass/warn/fail."""
    import json as _json
    rows = [
        (
            run_id, phase, report.table_name, r.check_name, r.status, r.severity,
            _json.dumps(r.details, default=str),
        )
        for r in report.results
    ]
    if not rows:
        return 0
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO governance.dq_check_results
               (run_id, phase, table_name, check_name, status, severity, details)
               VALUES %s""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_model_training_runs(conn, run_id: int, records: list[dict]) -> int:
    """Charge governance.model_training_runs — traçabilité des modèles entraînés
    en Phase 3 (les binaires restent .joblib + MLflow, jamais en base).

    Chaque `record` : model_name, segment, algorithm, role,
    hyperparameters (dict), metrics (dict), artifact_path.
    """
    import json as _json
    rows = [
        (
            run_id, r["model_name"], r["segment"], r.get("algorithm"), r.get("role"),
            _json.dumps(r.get("hyperparameters") or {}),
            _json.dumps(r.get("metrics") or {}, default=float),
            str(r.get("artifact_path", "")),
        )
        for r in records
    ]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO governance.model_training_runs
               (run_id, model_name, segment, algorithm, role,
                hyperparameters, metrics, artifact_path)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)


def load_fact_defaults_recovery(conn, run_id: int, recovery: pd.DataFrame) -> int:
    """Charge fact_defaults_recovery depuis le DataFrame de recouvrement en mémoire."""
    rows = [
        (run_id, str(r["account_id"]), str(r["segment"]), int(r["default_period"]),
         float(r["exposure_at_default_xof"]), str(r["type_garantie"]),
         float(r["ratio_couverture"]), float(r["recovery_rate"]),
         int(r["recovery_months"]), float(r["workout_cost_rate"]),
         float(r["taux_directeur_au_defaut"]), float(r["recovery_net"]),
         float(r["lgd_observed"]))
        for _, r in recovery.iterrows()
    ]
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """INSERT INTO staging.fact_defaults_recovery
               (run_id, account_id, segment, default_period, exposure_at_default_xof,
                type_garantie, ratio_couverture, recovery_rate, recovery_months,
                workout_cost_rate, taux_directeur_au_defaut, recovery_net, lgd_observed)
               VALUES %s ON CONFLICT DO NOTHING""",
            rows, page_size=BATCH_SIZE
        )
    return len(rows)
