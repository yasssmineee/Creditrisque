"""
Schema Loader — Data Warehouse PostgreSQL (staging / features / risk / governance / reporting)
=================================================================================================

Définit et crée les 5 schémas PostgreSQL qui font de la base la source
officielle du pipeline (voir docs de migration) :

  staging     : données entrantes (segmentation Phase 1, génération
                synthétique Phase 2a — schéma en étoile dim_*/fact_*)
  features    : Feature Store global (Phase 2c, extensible Phase 9)
  risk        : sorties des risk engines (Phases 4-8)
  governance  : traçabilité pipeline (pipeline_runs, model_training_runs,
                dq_check_results)
  reporting   : vues matérialisées (Phase 9/10)

Toutes les tables de fait/feature portent un `run_id` (FK vers
governance.pipeline_runs) et sont versionnées par run — jamais de TRUNCATE,
chaque exécution est conservée. Les tables de référence statiques
(dim_time, dim_product) n'ont pas de run_id : elles ne sont pas régénérées
à chaque run.
"""

from __future__ import annotations
from data_engineering.db_connector import managed_connection

SCHEMAS = ["staging", "features", "risk", "governance", "reporting"]

DDL_STATEMENTS = [
    *[f"CREATE SCHEMA IF NOT EXISTS {s}" for s in SCHEMAS],

    # ── governance.pipeline_runs (créée en premier : référencée par tout le reste) ──
    """CREATE TABLE IF NOT EXISTS governance.pipeline_runs (
        run_id           BIGSERIAL   PRIMARY KEY,
        phase             VARCHAR(10) NOT NULL,
        status            VARCHAR(10) NOT NULL DEFAULT 'running'
            CHECK (status IN ('running','success','failed')),
        started_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        completed_at      TIMESTAMPTZ,
        row_count         INTEGER,
        notes             JSONB
    )""",
    "CREATE INDEX IF NOT EXISTS idx_pipeline_runs_phase_status ON governance.pipeline_runs (phase, status, completed_at DESC)",

    # ── governance.model_training_runs ──
    """CREATE TABLE IF NOT EXISTS governance.model_training_runs (
        model_training_run_id BIGSERIAL   PRIMARY KEY,
        run_id                 BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        model_name              VARCHAR(50) NOT NULL,
        segment                 VARCHAR(10) NOT NULL,
        algorithm                VARCHAR(30),
        role                     VARCHAR(20),
        hyperparameters          JSONB,
        metrics                  JSONB,
        artifact_path            VARCHAR(255),
        trained_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_model_training_run UNIQUE (run_id, model_name, segment)
    )""",

    # ── governance.dq_check_results ──
    """CREATE TABLE IF NOT EXISTS governance.dq_check_results (
        dq_check_id  BIGSERIAL   PRIMARY KEY,
        run_id        BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        phase          VARCHAR(10) NOT NULL,
        table_name     VARCHAR(60) NOT NULL,
        check_name     VARCHAR(40) NOT NULL,
        status          VARCHAR(10) NOT NULL CHECK (status IN ('pass','warn','fail')),
        severity        VARCHAR(10) NOT NULL CHECK (severity IN ('critical','warning','info')),
        details         JSONB,
        checked_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_dq_check_run ON governance.dq_check_results (run_id, table_name)",

    # ── staging.dim_time (statique, pas de run_id) ──
    """CREATE TABLE IF NOT EXISTS staging.dim_time (
        time_id           SERIAL      PRIMARY KEY,
        month             INTEGER     NOT NULL,
        quarter           INTEGER     NOT NULL,
        year_sim          INTEGER     NOT NULL,
        period_label      VARCHAR(10) NOT NULL,
        is_end_of_quarter BOOLEAN     NOT NULL DEFAULT FALSE,
        audit_created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_dim_time_month UNIQUE (month)
    )""",

    # ── staging.dim_product (statique, pas de run_id) ──
    """CREATE TABLE IF NOT EXISTS staging.dim_product (
        product_id           SERIAL      PRIMARY KEY,
        loan_type            VARCHAR(20) NOT NULL,
        segment               VARCHAR(10) NOT NULL,
        product_label          VARCHAR(50),
        typical_duration_min    INTEGER,
        typical_duration_max    INTEGER,
        audit_created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_dim_product UNIQUE (loan_type, segment)
    )""",

    # ── staging.stg_client_segments (Phase 1) ──
    """CREATE TABLE IF NOT EXISTS staging.stg_client_segments (
        stg_client_segment_id BIGSERIAL   PRIMARY KEY,
        run_id                  BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        CODECLIENT               VARCHAR(20) NOT NULL,
        segment                   VARCHAR(10) NOT NULL CHECK (segment IN ('RETAIL','CORPORATE')),
        agence                     VARCHAR(20),
        encours_total_xof           NUMERIC(20,2),
        nb_comptes                   INTEGER,
        has_dat_institutionnel        BOOLEAN,
        audit_created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_stg_client_segments UNIQUE (run_id, CODECLIENT)
    )""",

    # ── staging.dim_macro (Phase 2a) ──
    """CREATE TABLE IF NOT EXISTS staging.dim_macro (
        macro_id                    SERIAL  PRIMARY KEY,
        run_id                       BIGINT  NOT NULL REFERENCES governance.pipeline_runs (run_id),
        month                        INTEGER NOT NULL,
        quarter                      INTEGER NOT NULL,
        taux_directeur_bceao         NUMERIC(8,6) NOT NULL,
        croissance_pib_annualisee    NUMERIC(8,6) NOT NULL,
        inflation_yoy                NUMERIC(8,6) NOT NULL,
        taux_chomage                 NUMERIC(8,6) NOT NULL,
        dev_taux                     NUMERIC(8,6) NOT NULL,
        dev_croissance                NUMERIC(8,6) NOT NULL,
        dev_inflation                 NUMERIC(8,6) NOT NULL,
        dev_chomage                   NUMERIC(8,6) NOT NULL,
        audit_created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_dim_macro_run_month UNIQUE (run_id, month),
        CONSTRAINT fk_macro_time FOREIGN KEY (month)
            REFERENCES staging.dim_time (month)
    )""",

    # ── staging.dim_client (Phase 2a) ──
    """CREATE TABLE IF NOT EXISTS staging.dim_client (
        client_id              SERIAL      PRIMARY KEY,
        run_id                   BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        CODECLIENT               VARCHAR(20) NOT NULL,
        segment                   VARCHAR(10) NOT NULL CHECK (segment IN ('RETAIL','CORPORATE')),
        agence                     VARCHAR(20),
        encours_depot_xof            NUMERIC(20,2),
        nb_comptes_depot              INTEGER,
        has_dat_institutionnel          BOOLEAN,
        is_real_client                   BOOLEAN     NOT NULL DEFAULT TRUE,
        audit_created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_dim_client_run_code UNIQUE (run_id, CODECLIENT)
    )""",

    # ── staging.fact_credit_accounts (Phase 2a) ──
    """CREATE TABLE IF NOT EXISTS staging.fact_credit_accounts (
        account_pk          SERIAL       PRIMARY KEY,
        run_id                BIGINT       NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id            VARCHAR(12)  NOT NULL,
        CODECLIENT             VARCHAR(20)  NOT NULL,
        segment                 VARCHAR(10)  NOT NULL CHECK (segment IN ('RETAIL','CORPORATE')),
        loan_type                VARCHAR(20)  NOT NULL,
        origination_month         INTEGER,
        origination_quarter        INTEGER,
        credit_amount_xof            NUMERIC(20,2) NOT NULL,
        duration_months                INTEGER       NOT NULL,
        annual_rate                      NUMERIC(8,6)  NOT NULL,
        monthly_payment_xof                NUMERIC(15,2),
        type_garantie                        VARCHAR(20)   NOT NULL,
        ratio_couverture                       NUMERIC(8,4),
        profession                               VARCHAR(30),
        stabilite_profil                           VARCHAR(15),
        revenu_mensuel_xof                           NUMERIC(15,2),
        dti                                            NUMERIC(8,4),
        n_restructurations                              INTEGER,
        max_dpd_previous                                  INTEGER,
        secteur                                             VARCHAR(20),
        taille                                                VARCHAR(10),
        rating_initial                                          VARCHAR(5),
        z_score_initial                                           NUMERIC(8,4),
        wc_ta_initial                                               NUMERIC(8,4),
        re_ta_initial                                                 NUMERIC(8,4),
        ebit_ta_initial                                                 NUMERIC(8,4),
        bve_tl_initial                                                    NUMERIC(8,4),
        s_ta_initial                                                        NUMERIC(8,4),
        is_real_client                                                        BOOLEAN,
        client_fk                                                               INTEGER REFERENCES staging.dim_client (client_id),
        product_fk                                                                INTEGER REFERENCES staging.dim_product (product_id),
        audit_created_at                                                          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_fact_account_run UNIQUE (run_id, account_id)
    )""",

    # ── staging.fact_monthly_dpd_panel (Phase 2a) ──
    """CREATE TABLE IF NOT EXISTS staging.fact_monthly_dpd_panel (
        dpd_pk             BIGSERIAL   PRIMARY KEY,
        run_id               BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id             VARCHAR(12) NOT NULL,
        month                     INTEGER     NOT NULL,
        dpd_state                  INTEGER     NOT NULL,
        is_default                   BOOLEAN     NOT NULL DEFAULT FALSE,
        consecutive_90plus             INTEGER     NOT NULL DEFAULT 0,
        audit_created_at                 TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT fk_dpd_account FOREIGN KEY (run_id, account_id)
            REFERENCES staging.fact_credit_accounts (run_id, account_id),
        CONSTRAINT fk_dpd_time FOREIGN KEY (month)
            REFERENCES staging.dim_time (month),
        CONSTRAINT uq_dpd_run_account_month UNIQUE (run_id, account_id, month)
    )""",

    # ── staging.fact_quarterly_rating_panel (Phase 2a) ──
    """CREATE TABLE IF NOT EXISTS staging.fact_quarterly_rating_panel (
        rating_pk         BIGSERIAL   PRIMARY KEY,
        run_id               BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id             VARCHAR(12) NOT NULL,
        quarter                   INTEGER     NOT NULL,
        rating                      VARCHAR(6)  NOT NULL,
        is_default                    BOOLEAN     NOT NULL DEFAULT FALSE,
        consecutive_ccc_d               INTEGER     NOT NULL DEFAULT 0,
        utilisation_taux                  NUMERIC(6,4),
        audit_created_at                    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT fk_rating_account FOREIGN KEY (run_id, account_id)
            REFERENCES staging.fact_credit_accounts (run_id, account_id),
        CONSTRAINT uq_rating_run_account_quarter UNIQUE (run_id, account_id, quarter)
    )""",

    # ── staging.fact_defaults_recovery (Phase 2a) ──
    """CREATE TABLE IF NOT EXISTS staging.fact_defaults_recovery (
        recovery_pk              SERIAL      PRIMARY KEY,
        run_id                     BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id                   VARCHAR(12) NOT NULL,
        segment                        VARCHAR(10) NOT NULL,
        default_period                   INTEGER     NOT NULL,
        exposure_at_default_xof            NUMERIC(20,2),
        type_garantie                        VARCHAR(20),
        ratio_couverture                       NUMERIC(8,4),
        recovery_rate                            NUMERIC(8,4),
        recovery_months                            INTEGER,
        workout_cost_rate                            NUMERIC(8,4),
        taux_directeur_au_defaut                       NUMERIC(8,6),
        recovery_net                                     NUMERIC(8,4),
        lgd_observed                                       NUMERIC(8,4) CHECK (lgd_observed >= 0 AND lgd_observed <= 1),
        audit_created_at                                     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT fk_recovery_account FOREIGN KEY (run_id, account_id)
            REFERENCES staging.fact_credit_accounts (run_id, account_id),
        CONSTRAINT uq_recovery_run_account UNIQUE (run_id, account_id)
    )""",

    "CREATE INDEX IF NOT EXISTS idx_dpd_run        ON staging.fact_monthly_dpd_panel (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_dpd_account     ON staging.fact_monthly_dpd_panel (account_id)",
    "CREATE INDEX IF NOT EXISTS idx_dpd_month       ON staging.fact_monthly_dpd_panel (month)",
    "CREATE INDEX IF NOT EXISTS idx_dpd_default     ON staging.fact_monthly_dpd_panel (is_default) WHERE is_default = TRUE",
    "CREATE INDEX IF NOT EXISTS idx_rating_run      ON staging.fact_quarterly_rating_panel (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_rating_account  ON staging.fact_quarterly_rating_panel (account_id)",
    "CREATE INDEX IF NOT EXISTS idx_rating_quarter  ON staging.fact_quarterly_rating_panel (quarter)",
    "CREATE INDEX IF NOT EXISTS idx_acct_run        ON staging.fact_credit_accounts (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_acct_segment    ON staging.fact_credit_accounts (segment)",
    "CREATE INDEX IF NOT EXISTS idx_acct_client     ON staging.fact_credit_accounts (CODECLIENT)",
    "CREATE INDEX IF NOT EXISTS idx_recovery_run    ON staging.fact_defaults_recovery (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_recovery_seg    ON staging.fact_defaults_recovery (segment)",

    # ── features.feature_retail_snapshots (Phase 2c) ──
    """CREATE TABLE IF NOT EXISTS features.feature_retail_snapshots (
        feature_retail_id     BIGSERIAL   PRIMARY KEY,
        run_id                 BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id              VARCHAR(12) NOT NULL,
        snapshot_month            INTEGER     NOT NULL,
        snapshot_age               INTEGER     NOT NULL,
        credit_amount_xof            NUMERIC(20,2),
        duration_months                INTEGER,
        annual_rate                      NUMERIC(8,6),
        monthly_payment_xof                NUMERIC(15,2),
        dti                                  NUMERIC(8,4),
        n_restructurations                     INTEGER,
        max_dpd_previous                         INTEGER,
        ratio_couverture                           NUMERIC(8,4),
        prof_fonctionnaire                           SMALLINT,
        prof_medecin                                   SMALLINT,
        prof_commercant                                  SMALLINT,
        prof_autres                                        SMALLINT,
        stabilite_score                                      SMALLINT,
        garantie_score                                         SMALLINT,
        loan_conso                                               SMALLINT,
        loan_equipement                                            SMALLINT,
        loan_immobilier                                              SMALLINT,
        dpd_worst_state                                                INTEGER,
        n_months_late                                                    INTEGER,
        pct_months_late                                                    NUMERIC(6,4),
        n_dpd30_events                                                       INTEGER,
        n_dpd60_events                                                         INTEGER,
        n_dpd90_events                                                           INTEGER,
        max_consecutive_90                                                         INTEGER,
        dpd_trend                                                                    NUMERIC(10,6),
        is_currently_default                                                           SMALLINT,
        macro_taux_directeur                                                             NUMERIC(8,6),
        macro_croissance                                                                   NUMERIC(8,6),
        macro_chomage                                                                        NUMERIC(8,6),
        macro_inflation                                                                        NUMERIC(8,6),
        macro_dev_chomage                                                                        NUMERIC(8,6),
        macro_dev_croissance                                                                       NUMERIC(8,6),
        label_default_12m                                                                           SMALLINT NOT NULL,
        audit_created_at                                                                              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_feature_retail UNIQUE (run_id, account_id, snapshot_age)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_feat_retail_run     ON features.feature_retail_snapshots (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_feat_retail_account ON features.feature_retail_snapshots (account_id)",

    # ── features.feature_corporate_snapshots (Phase 2c) ──
    """CREATE TABLE IF NOT EXISTS features.feature_corporate_snapshots (
        feature_corp_id       BIGSERIAL   PRIMARY KEY,
        run_id                 BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id              VARCHAR(12) NOT NULL,
        snapshot_quarter          INTEGER     NOT NULL,
        snapshot_age               INTEGER     NOT NULL,
        credit_amount_xof            NUMERIC(20,2),
        duration_months                INTEGER,
        annual_rate                      NUMERIC(8,6),
        ratio_couverture                   NUMERIC(8,4),
        wc_ta                                NUMERIC(8,4),
        re_ta                                  NUMERIC(8,4),
        ebit_ta                                  NUMERIC(8,4),
        bve_tl                                     NUMERIC(8,4),
        s_ta                                         NUMERIC(8,4),
        z_score                                        NUMERIC(8,4),
        rating_initial_score                             SMALLINT,
        sect_agriculture                                   SMALLINT,
        sect_btp                                             SMALLINT,
        sect_telecom                                           SMALLINT,
        sect_commerce                                            SMALLINT,
        sect_industrie                                             SMALLINT,
        sect_services                                                SMALLINT,
        taille_score                                                   SMALLINT,
        is_bfr                                                           SMALLINT,
        garantie_score                                                     SMALLINT,
        rating_current_score                                                 SMALLINT,
        rating_current                                                         VARCHAR(6),
        n_degradations                                                           INTEGER,
        n_upgrades                                                                 INTEGER,
        rating_trend                                                                 NUMERIC(10,6),
        n_quarters_ccc_d                                                               INTEGER,
        util_mean                                                                        NUMERIC(6,4),
        util_last                                                                          NUMERIC(6,4),
        is_currently_default                                                                 SMALLINT,
        macro_taux_directeur                                                                   NUMERIC(8,6),
        macro_croissance                                                                         NUMERIC(8,6),
        macro_chomage                                                                              NUMERIC(8,6),
        macro_inflation                                                                              NUMERIC(8,6),
        macro_dev_chomage                                                                              NUMERIC(8,6),
        macro_dev_croissance                                                                             NUMERIC(8,6),
        label_default_4q                                                                                  SMALLINT NOT NULL,
        audit_created_at                                                                                    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_feature_corp UNIQUE (run_id, account_id, snapshot_age)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_feat_corp_run     ON features.feature_corporate_snapshots (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_feat_corp_account ON features.feature_corporate_snapshots (account_id)",

    # ── risk.fact_shap_global (Phase 4) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_shap_global (
        shap_global_id BIGSERIAL   PRIMARY KEY,
        run_id           BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        segment           VARCHAR(10) NOT NULL,
        algo               VARCHAR(20) NOT NULL,
        role                 VARCHAR(20) NOT NULL,
        feature               VARCHAR(60) NOT NULL,
        shap_mean_abs           NUMERIC(14,8),
        shap_std                  NUMERIC(14,8),
        rank                        INTEGER,
        audit_created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_shap_global UNIQUE (run_id, segment, algo, feature)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_shap_global_run ON risk.fact_shap_global (run_id)",

    # ── risk.fact_shap_decisions (Phase 4, format long) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_shap_decisions (
        shap_decision_pk BIGSERIAL   PRIMARY KEY,
        run_id             BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        decision_id          VARCHAR(36) NOT NULL,
        account_id             VARCHAR(20) NOT NULL,
        segment                  VARCHAR(10) NOT NULL,
        algo                       VARCHAR(20) NOT NULL,
        model_name                  VARCHAR(30),
        feature_name                  VARCHAR(60) NOT NULL,
        shap_value                      NUMERIC(14,8),
        feature_value                     NUMERIC(20,6),
        prediction                         NUMERIC(10,8),
        rank                                  INTEGER,
        "timestamp"                             TIMESTAMPTZ,
        audit_created_at                          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_shap_decision UNIQUE (run_id, decision_id, feature_name)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_shap_decision_run     ON risk.fact_shap_decisions (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_shap_decision_account ON risk.fact_shap_decisions (account_id)",

    # ── risk.fact_ifrs9_ecl (Phase 5) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_ifrs9_ecl (
        ifrs9_ecl_id BIGSERIAL   PRIMARY KEY,
        run_id         BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id       VARCHAR(20) NOT NULL,
        segment            VARCHAR(10) NOT NULL,
        stage                SMALLINT    NOT NULL CHECK (stage IN (1,2,3)),
        pd_12m                 NUMERIC(10,8),
        pd_lifetime               NUMERIC(10,8),
        pd_used                     NUMERIC(10,8) NOT NULL CHECK (pd_used >= 0 AND pd_used <= 1),
        pd_type                       VARCHAR(20),
        lgd                             NUMERIC(8,6) CHECK (lgd >= 0 AND lgd <= 1),
        ead_xof                          NUMERIC(20,2),
        ecl_xof                            NUMERIC(20,2) CHECK (ecl_xof >= 0),
        audit_created_at                     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_ifrs9_ecl UNIQUE (run_id, account_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_ifrs9_ecl_run     ON risk.fact_ifrs9_ecl (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_ifrs9_ecl_segment ON risk.fact_ifrs9_ecl (segment, stage)",

    # ── risk.fact_ifrs9_km_curves (Phase 5) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_ifrs9_km_curves (
        km_curve_id     BIGSERIAL   PRIMARY KEY,
        run_id            BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        segment             VARCHAR(10) NOT NULL,
        "time"                NUMERIC(10,2) NOT NULL,
        survival_proba          NUMERIC(10,8),
        default_proba              NUMERIC(10,8),
        audit_created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_km_curve UNIQUE (run_id, segment, "time")
    )""",

    # ── risk.fact_stress_scenarios (Phase 6) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_stress_scenarios (
        stress_scenario_id BIGSERIAL   PRIMARY KEY,
        run_id                BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        scenario                VARCHAR(20) NOT NULL,
        ecl_total_mxof            NUMERIC(16,4),
        coverage_ratio_pct          NUMERIC(8,4),
        el_mxof                       NUMERIC(16,4),
        var_95_mxof                     NUMERIC(16,4),
        cvar_95_mxof                      NUMERIC(16,4),
        ul_mxof                             NUMERIC(16,4),
        pd_mult_retail                        NUMERIC(8,4),
        pd_mult_corporate                       NUMERIC(8,4),
        audit_created_at                          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_stress_scenario UNIQUE (run_id, scenario)
    )""",

    # ── risk.fact_stress_ecl (Phase 6 — même forme que fact_ifrs9_ecl + scenario) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_stress_ecl (
        stress_ecl_id BIGSERIAL   PRIMARY KEY,
        run_id          BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        scenario          VARCHAR(20) NOT NULL,
        account_id          VARCHAR(20) NOT NULL,
        segment               VARCHAR(10) NOT NULL,
        stage                   SMALLINT    NOT NULL CHECK (stage IN (1,2,3)),
        pd_used                   NUMERIC(10,8) NOT NULL CHECK (pd_used >= 0 AND pd_used <= 1),
        pd_type                     VARCHAR(20),
        lgd                           NUMERIC(8,6) CHECK (lgd >= 0 AND lgd <= 1),
        ead_xof                         NUMERIC(20,2),
        ecl_xof                           NUMERIC(20,2) CHECK (ecl_xof >= 0),
        audit_created_at                    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_stress_ecl UNIQUE (run_id, scenario, account_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_stress_ecl_run ON risk.fact_stress_ecl (run_id, scenario)",

    # ── risk.fact_mc_loss_percentiles (Phase 6) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_mc_loss_percentiles (
        mc_percentile_id BIGSERIAL   PRIMARY KEY,
        run_id             BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        percentile           NUMERIC(6,2) NOT NULL,
        loss_mxof              NUMERIC(16,4),
        audit_created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_mc_percentile UNIQUE (run_id, percentile)
    )""",

    # ── risk.fact_portfolio (Phase 6 — simulation de politique d'octroi) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_portfolio (
        portfolio_sim_id BIGSERIAL   PRIMARY KEY,
        run_id              BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        pct_refused           NUMERIC(6,2) NOT NULL,
        n_refused               INTEGER,
        n_residual                INTEGER,
        ecl_mxof                    NUMERIC(16,4),
        ead_mxof                      NUMERIC(16,4),
        coverage_pct                    NUMERIC(8,4),
        raroc                              NUMERIC(10,6),
        raroc_pct                            NUMERIC(8,4),
        delta_raroc_pp                         NUMERIC(8,4),
        profit_net_mxof                          NUMERIC(16,4),
        pd_moy_pond_pct                            NUMERIC(8,4),
        above_hurdle                                 BOOLEAN,
        audit_created_at                               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_portfolio_sim UNIQUE (run_id, pct_refused)
    )""",

    # ── risk.fact_profitability (Phase 7) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_profitability (
        profitability_id BIGSERIAL   PRIMARY KEY,
        run_id              BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id            VARCHAR(20) NOT NULL,
        segment                 VARCHAR(10) NOT NULL,
        stage                     SMALLINT,
        pd_used                     NUMERIC(10,8),
        lgd                           NUMERIC(8,6),
        ead_xof                         NUMERIC(20,2),
        annual_rate                       NUMERIC(8,6),
        taux_suggere                        NUMERIC(8,6),
        revenu_net_xof                        NUMERIC(20,2),
        el_xof                                  NUMERIC(20,2),
        opex_xof                                  NUMERIC(20,2),
        capital_eco_xof                             NUMERIC(20,2),
        raroc                                         NUMERIC(10,6),
        hurdle_rate                                     NUMERIC(8,6),
        eva_xof                                           NUMERIC(20,2),
        above_hurdle                                        BOOLEAN,
        taux_sous_prix                                        BOOLEAN,
        marge_nette_pct                                         NUMERIC(8,4),
        audit_created_at                                          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_profitability UNIQUE (run_id, account_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_profitability_run ON risk.fact_profitability (run_id)",

    # ── risk.fact_decisions (Phase 8 — Decision Engine) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_decisions (
        fact_decision_id BIGSERIAL   PRIMARY KEY,
        run_id              BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        decision_id           VARCHAR(36),
        account_id              VARCHAR(20) NOT NULL,
        segment                   VARCHAR(10) NOT NULL,
        pd_used                     NUMERIC(10,8),
        lgd                           NUMERIC(8,6),
        ead_xof                         NUMERIC(20,2),
        ecl_xof                           NUMERIC(20,2),
        raroc                               NUMERIC(10,6),
        stage                                 SMALLINT,
        taux_suggere                            NUMERIC(8,6),
        annual_rate                               NUMERIC(8,6),
        decision                                    VARCHAR(30) NOT NULL,
        decision_label                                VARCHAR(60),
        rule_triggered                                  VARCHAR(60),
        above_hurdle                                      BOOLEAN,
        conditions                                          JSONB,
        confidence                                            NUMERIC(6,4),
        top_risk_factors                                        JSONB,
        audit_created_at                                          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_decisions UNIQUE (run_id, account_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_decisions_run ON risk.fact_decisions (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_decisions_seg ON risk.fact_decisions (segment, decision)",

    # ══════════════════════════════════════════════════════════════════════
    # Phase 9 — Document AI / Verification / Feature Builder / HITL / Client
    # ══════════════════════════════════════════════════════════════════════

    # ── features.doc_extractions (DocumentAIEngine.process() output) ──
    """CREATE TABLE IF NOT EXISTS features.doc_extractions (
        doc_extraction_id      BIGSERIAL   PRIMARY KEY,
        run_id                   BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        client_id                 VARCHAR(30),
        document_path               VARCHAR(500) NOT NULL,
        document_type                 VARCHAR(30)  NOT NULL,
        ocr_confidence                  NUMERIC(6,4),
        classification_confidence         NUMERIC(6,4),
        fields                             JSONB,
        risk_features                        JSONB,
        validation_errors                      JSONB,
        validation_warnings                      JSONB,
        is_valid                                   BOOLEAN     NOT NULL,
        processing_ms                                NUMERIC(10,2),
        extracted_at                                   TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_doc_extractions_run    ON features.doc_extractions (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_doc_extractions_client ON features.doc_extractions (client_id)",

    # ── features.verification_reports (VerificationAgent.run() output) ──
    """CREATE TABLE IF NOT EXISTS features.verification_reports (
        verification_id      BIGSERIAL   PRIMARY KEY,
        run_id                 BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        client_id                VARCHAR(30) NOT NULL,
        routing                    VARCHAR(20) NOT NULL CHECK (routing IN ('AUTO','MANUAL_REVIEW','REJECT')),
        overall_confidence            NUMERIC(6,4),
        verified_features               JSONB,
        audit_only_features                JSONB,
        field_reliability                    JSONB,
        hitl_triggered                         BOOLEAN     NOT NULL DEFAULT FALSE,
        hitl_review_id                           VARCHAR(36),
        reported_at                                TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_verif_reports_run    ON features.verification_reports (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_verif_reports_client ON features.verification_reports (client_id)",

    # ── features.feature_document_snapshots (FeatureBuilder.build() output — même
    #    Feature Store que Phase 2c, table dédiée car la clé (par client réel,
    #    horodatée) diffère de la clé synthétique (run_id, account_id, snapshot_age)) ──
    """CREATE TABLE IF NOT EXISTS features.feature_document_snapshots (
        feature_doc_id      BIGSERIAL   PRIMARY KEY,
        run_id                 BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        client_id                VARCHAR(30) NOT NULL,
        segment                    VARCHAR(10) NOT NULL CHECK (segment IN ('RETAIL','CORPORATE')),
        snapshot_id                  VARCHAR(36),
        features                       JSONB       NOT NULL,
        provenance                       JSONB,
        overall_confidence                  NUMERIC(6,4),
        created_at                            TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_feat_doc_run    ON features.feature_document_snapshots (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_feat_doc_client ON features.feature_document_snapshots (client_id)",

    # ── features.client_profiles (ClientLifecycleManager — état courant, mutable) ──
    """CREATE TABLE IF NOT EXISTS features.client_profiles (
        client_id     VARCHAR(30) PRIMARY KEY,
        state           VARCHAR(30) NOT NULL,
        segment           VARCHAR(10) NOT NULL CHECK (segment IN ('RETAIL','CORPORATE')),
        created_at          TIMESTAMPTZ NOT NULL,
        updated_at            TIMESTAMPTZ NOT NULL,
        metadata                JSONB,
        base_features             JSONB,
        last_run_id                 BIGINT REFERENCES governance.pipeline_runs (run_id)
    )""",

    # ── features.client_profile_events (historique des transitions — append-only) ──
    """CREATE TABLE IF NOT EXISTS features.client_profile_events (
        event_id     BIGSERIAL   PRIMARY KEY,
        run_id         BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        client_id        VARCHAR(30) NOT NULL,
        old_state           VARCHAR(30),
        new_state             VARCHAR(30) NOT NULL,
        metadata                JSONB,
        occurred_at                TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_client_events_client ON features.client_profile_events (client_id, occurred_at)",

    # ── risk.fact_client_snapshots (SnapshotManager — événement de scoring complet) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_client_snapshots (
        client_snapshot_id BIGSERIAL   PRIMARY KEY,
        run_id                BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        snapshot_id             VARCHAR(36) NOT NULL,
        client_id                 VARCHAR(30) NOT NULL,
        segment                     VARCHAR(10) NOT NULL,
        feature_version               VARCHAR(30),
        model_version                   VARCHAR(30),
        features                          JSONB,
        scores                               JSONB,
        decision                              VARCHAR(30),
        source_documents                        JSONB,
        provenance                                JSONB,
        overall_confidence                          NUMERIC(6,4),
        created_at                                    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_client_snapshot UNIQUE (run_id, snapshot_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_client_snap_run    ON risk.fact_client_snapshots (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_client_snap_client ON risk.fact_client_snapshots (client_id)",

    # ── risk.fact_phase9_batch_scores (PipelineConnector.score_batch() output) ──
    """CREATE TABLE IF NOT EXISTS risk.fact_phase9_batch_scores (
        batch_score_id BIGSERIAL   PRIMARY KEY,
        run_id            BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        account_id          VARCHAR(20) NOT NULL,
        segment               VARCHAR(10) NOT NULL,
        pd_cal                  NUMERIC(10,8),
        lgd                       NUMERIC(8,6),
        ead_xof                     NUMERIC(20,2),
        ecl_xof                       NUMERIC(20,2),
        audit_created_at                TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        CONSTRAINT uq_phase9_batch UNIQUE (run_id, account_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_phase9_batch_run ON risk.fact_phase9_batch_scores (run_id)",

    # ── governance.hitl_tickets (HITLQueue — état courant, mutable ; le JSONL
    #    d'audit event-log (logs/hitl_queue.jsonl) reste la source d'historique
    #    fin-grain, conservé tel quel — cf. décision Phase 9) ──
    """CREATE TABLE IF NOT EXISTS governance.hitl_tickets (
        ticket_id           VARCHAR(36) PRIMARY KEY,
        run_id                BIGINT      NOT NULL REFERENCES governance.pipeline_runs (run_id),
        client_id               VARCHAR(30) NOT NULL,
        reason                     TEXT,
        confidence_before             NUMERIC(6,4),
        features_pending                JSONB,
        priority                          VARCHAR(10) DEFAULT 'NORMAL',
        status                              VARCHAR(15) NOT NULL DEFAULT 'PENDING'
            CHECK (status IN ('PENDING','APPROVED','REJECTED','CORRECTED')),
        created_at                            TIMESTAMPTZ NOT NULL,
        resolved_at                              TIMESTAMPTZ,
        reviewer                                   VARCHAR(60),
        corrections                                  JSONB,
        rejection_reason                               TEXT,
        source                                         VARCHAR(30) NOT NULL DEFAULT 'VERIFICATION_AGENT',
        signal_types                                   JSONB
    )""",
    # Migration additive pour les bases créées avant l'ajout de source/signal_types
    # (src/data_layer/hitl_queue.py) — sans effet si les colonnes existent déjà.
    "ALTER TABLE governance.hitl_tickets ADD COLUMN IF NOT EXISTS source VARCHAR(30) NOT NULL DEFAULT 'VERIFICATION_AGENT'",
    "ALTER TABLE governance.hitl_tickets ADD COLUMN IF NOT EXISTS signal_types JSONB",
    "CREATE INDEX IF NOT EXISTS idx_hitl_tickets_run    ON governance.hitl_tickets (run_id)",
    "CREATE INDEX IF NOT EXISTS idx_hitl_tickets_status ON governance.hitl_tickets (status)",
    "CREATE INDEX IF NOT EXISTS idx_hitl_tickets_client ON governance.hitl_tickets (client_id)",
    "CREATE INDEX IF NOT EXISTS idx_hitl_tickets_source  ON governance.hitl_tickets (source)",
]

# ── Vues matérialisées (Étape 9 — reporting) ──────────────────────────────
# Chaque vue s'épingle sur le dernier run réussi de la phase concernée via
# une sous-requête sur governance.pipeline_runs — le refresh (hors
# transaction métier, voir refresh_views()) fait avancer la fenêtre.
LATEST_RUN = lambda phase: (
    f"(SELECT run_id FROM governance.pipeline_runs "
    f"WHERE phase = '{phase}' AND status = 'success' "
    f"ORDER BY completed_at DESC LIMIT 1)"
)

VIEW_NAMES = [
    "mv_ifrs9_summary", "mv_portfolio_risk", "mv_profitability",
    "mv_decision_monitoring", "mv_executive_dashboard",
]

VIEW_STATEMENTS = [
    f"""CREATE MATERIALIZED VIEW IF NOT EXISTS reporting.mv_ifrs9_summary AS
        SELECT segment, stage,
               COUNT(*)                                    AS n_accounts,
               SUM(ecl_xof)                                AS ecl_total_xof,
               SUM(ead_xof)                                AS ead_total_xof,
               SUM(ecl_xof) / NULLIF(SUM(ead_xof), 0)       AS coverage_ratio,
               AVG(pd_used)                                AS pd_moyen
        FROM risk.fact_ifrs9_ecl
        WHERE run_id = {LATEST_RUN('phase5')}
        GROUP BY segment, stage
        WITH NO DATA""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_ifrs9_summary ON reporting.mv_ifrs9_summary (segment, stage)",

    f"""CREATE MATERIALIZED VIEW IF NOT EXISTS reporting.mv_portfolio_risk AS
        SELECT scenario, ecl_total_mxof, coverage_ratio_pct, el_mxof,
               var_95_mxof, cvar_95_mxof, ul_mxof, pd_mult_retail, pd_mult_corporate
        FROM risk.fact_stress_scenarios
        WHERE run_id = {LATEST_RUN('phase6')}
        WITH NO DATA""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_portfolio_risk ON reporting.mv_portfolio_risk (scenario)",

    f"""CREATE MATERIALIZED VIEW IF NOT EXISTS reporting.mv_profitability AS
        SELECT segment,
               COUNT(*)                                                    AS n_comptes,
               SUM(raroc * capital_eco_xof) / NULLIF(SUM(capital_eco_xof), 0) AS raroc_moyen,
               SUM(eva_xof)                                                AS eva_total_xof,
               AVG(CASE WHEN above_hurdle THEN 1.0 ELSE 0.0 END)           AS pct_above_hurdle,
               AVG(marge_nette_pct)                                       AS marge_nette_moyenne_pct
        FROM risk.fact_profitability
        WHERE run_id = {LATEST_RUN('phase7')}
        GROUP BY segment
        WITH NO DATA""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_profitability ON reporting.mv_profitability (segment)",

    f"""CREATE MATERIALIZED VIEW IF NOT EXISTS reporting.mv_decision_monitoring AS
        SELECT segment, decision,
               COUNT(*)      AS n_decisions,
               AVG(pd_used)  AS pd_moyen,
               AVG(raroc)    AS raroc_moyen
        FROM risk.fact_decisions
        WHERE run_id = {LATEST_RUN('phase8')}
        GROUP BY segment, decision
        WITH NO DATA""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_decision_monitoring ON reporting.mv_decision_monitoring (segment, decision)",

    f"""CREATE MATERIALIZED VIEW IF NOT EXISTS reporting.mv_executive_dashboard AS
        SELECT
            1 AS dashboard_id,
            (SELECT SUM(ecl_xof) FROM risk.fact_ifrs9_ecl WHERE run_id = {LATEST_RUN('phase5')}) AS ecl_total_xof,
            (SELECT SUM(ead_xof) FROM risk.fact_ifrs9_ecl WHERE run_id = {LATEST_RUN('phase5')}) AS ead_total_xof,
            (SELECT var_95_mxof FROM risk.fact_stress_scenarios
                WHERE scenario = 'Baseline' AND run_id = {LATEST_RUN('phase6')}) AS var_95_baseline_mxof,
            (SELECT cvar_95_mxof FROM risk.fact_stress_scenarios
                WHERE scenario = 'Baseline' AND run_id = {LATEST_RUN('phase6')}) AS cvar_95_baseline_mxof,
            (SELECT SUM(raroc * capital_eco_xof) / NULLIF(SUM(capital_eco_xof), 0)
                FROM risk.fact_profitability WHERE run_id = {LATEST_RUN('phase7')}) AS raroc_moyen,
            (SELECT AVG(CASE WHEN decision = 'APPROVE' THEN 1.0 ELSE 0.0 END)
                FROM risk.fact_decisions WHERE run_id = {LATEST_RUN('phase8')}) AS pct_approve
        WITH NO DATA""",
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_executive_dashboard ON reporting.mv_executive_dashboard (dashboard_id)",
]

DROP_STATEMENTS = [f"DROP SCHEMA IF EXISTS {s} CASCADE" for s in SCHEMAS]


def create_schema(drop_existing: bool = False) -> dict:
    with managed_connection() as conn:
        with conn.cursor() as cur:
            if drop_existing:
                for stmt in DROP_STATEMENTS:
                    cur.execute(stmt)
            for stmt in DDL_STATEMENTS:
                cur.execute(stmt.strip())
            for stmt in VIEW_STATEMENTS:
                cur.execute(stmt.strip())
        with conn.cursor() as cur:
            cur.execute("""
                SELECT table_schema || '.' || table_name FROM information_schema.tables
                WHERE table_schema = ANY(%s) AND table_type = 'BASE TABLE'
                ORDER BY 1
            """, (SCHEMAS,))
            tables = [r[0] for r in cur.fetchall()]
            cur.execute(
                "SELECT schemaname || '.' || indexname FROM pg_indexes "
                "WHERE schemaname = ANY(%s) ORDER BY 1",
                (SCHEMAS,)
            )
            indexes = [r[0] for r in cur.fetchall()]
    return {"tables": tables, "indexes": indexes}


def get_table_counts() -> dict:
    tables = [
        "staging.dim_time", "staging.dim_macro", "staging.dim_client", "staging.dim_product",
        "staging.stg_client_segments",
        "staging.fact_credit_accounts", "staging.fact_monthly_dpd_panel",
        "staging.fact_quarterly_rating_panel", "staging.fact_defaults_recovery",
        "features.feature_retail_snapshots", "features.feature_corporate_snapshots",
        "risk.fact_shap_global", "risk.fact_shap_decisions",
        "risk.fact_ifrs9_ecl", "risk.fact_ifrs9_km_curves",
        "risk.fact_stress_scenarios", "risk.fact_stress_ecl", "risk.fact_mc_loss_percentiles",
        "risk.fact_portfolio", "risk.fact_profitability", "risk.fact_decisions",
        "features.doc_extractions", "features.verification_reports",
        "features.feature_document_snapshots", "features.client_profiles",
        "features.client_profile_events",
        "risk.fact_client_snapshots", "risk.fact_phase9_batch_scores",
        "governance.hitl_tickets",
        "governance.pipeline_runs", "governance.model_training_runs", "governance.dq_check_results",
    ]
    counts = {}
    with managed_connection() as conn:
        with conn.cursor() as cur:
            for t in tables:
                try:
                    cur.execute(f"SELECT COUNT(*) FROM {t}")
                    counts[t] = cur.fetchone()[0]
                except Exception:
                    counts[t] = -1
    return counts


def refresh_views() -> dict:
    """Rafraîchit les vues matérialisées reporting.* — à appeler APRÈS le
    COMMIT de la transaction métier d'une phase, jamais dedans (un échec de
    refresh ne doit jamais faire échouer un calcul IFRS9/scoring). Chaque
    vue est rafraîchie indépendamment et best-effort ; CONCURRENTLY (pas de
    verrou lecteur) sauf lors du tout premier refresh d'une vue vide, où
    Postgres l'interdit — fallback automatique vers un refresh classique."""
    results = {}
    for view in VIEW_NAMES:
        try:
            with managed_connection() as conn:
                with conn.cursor() as cur:
                    try:
                        cur.execute(f"REFRESH MATERIALIZED VIEW CONCURRENTLY reporting.{view}")
                    except Exception:
                        conn.rollback()
                        cur.execute(f"REFRESH MATERIALIZED VIEW reporting.{view}")
            results[view] = "ok"
        except Exception as e:
            results[view] = f"failed: {e}"
    return results