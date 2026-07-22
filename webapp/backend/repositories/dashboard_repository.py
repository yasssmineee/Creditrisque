"""repositories/dashboard_repository.py — Dashboard depuis reporting.mv_*"""
from __future__ import annotations
from sqlalchemy import text
from sqlalchemy.orm import Session


class DashboardRepository:
    def __init__(self, db: Session):
        self.db = db

    def _query(self, sql: str, params: dict = {}) -> list[dict]:
        try:
            rows = self.db.execute(text(sql), params).fetchall()
            return [dict(r._mapping) for r in rows]
        except Exception as e:
            print(f"[Dashboard] SQL error : {e}")
            return []

    def _query_one(self, sql: str, params: dict = {}) -> dict:
        try:
            row = self.db.execute(text(sql), params).fetchone()
            return dict(row._mapping) if row else {}
        except Exception as e:
            print(f"[Dashboard] SQL error : {e}")
            return {}

    def get_executive_dashboard(self) -> dict:
        """
        Colonnes : dashboard_id, ecl_total_xof, ead_total_xof,
                   var_95_baseline_mxof, cvar_95_baseline_mxof,
                   raroc_moyen, pct_approve
        """
        return self._query_one(
            "SELECT * FROM reporting.mv_executive_dashboard LIMIT 1"
        )

    def get_portfolio_risk(self) -> dict:
        """
        Colonnes : scenario, ecl_total_mxof, coverage_ratio_pct, el_mxof,
                   var_95_mxof, cvar_95_mxof, ul_mxof,
                   pd_mult_retail, pd_mult_corporate
        """
        return self._query_one(
            "SELECT * FROM reporting.mv_portfolio_risk WHERE scenario = 'Baseline' LIMIT 1"
        )

    def get_ifrs9_summary(self) -> list[dict]:
        """
        Colonnes : segment, stage, n_accounts, ecl_total_xof,
                   ead_total_xof, coverage_ratio, pd_moyen
        """
        return self._query(
            "SELECT * FROM reporting.mv_ifrs9_summary ORDER BY stage, segment"
        )

    def get_profitability(self) -> list[dict]:
        """
        Colonnes : segment, n_comptes, raroc_moyen, eva_total_xof,
                   pct_above_hurdle, marge_nette_moyenne_pct
        """
        return self._query(
            "SELECT * FROM reporting.mv_profitability ORDER BY segment"
        )

    def get_decision_monitoring(self) -> list[dict]:
        """
        Colonnes : segment, decision, n_decisions, pd_moyen, raroc_moyen
        """
        return self._query(
            "SELECT * FROM reporting.mv_decision_monitoring ORDER BY n_decisions DESC"
        )

    def get_stress_scenarios(self) -> list[dict]:
        """
        Colonnes : scenario, ecl_total_mxof, coverage_ratio_pct, el_mxof,
                   var_95_mxof, cvar_95_mxof, ul_mxof,
                   pd_mult_retail, pd_mult_corporate
        """
        return self._query(
            "SELECT * FROM reporting.mv_portfolio_risk ORDER BY scenario"
        )

    def get_shap_global(self, segment: str = "RETAIL", top_n: int = 10) -> list[dict]:
        return self._query("""
            SELECT feature, shap_mean_abs, rank, algo, role
            FROM risk.fact_shap_global
            WHERE segment = :seg AND role = 'champion'
            ORDER BY rank
            LIMIT :n
        """, {"seg": segment, "n": top_n})

    def get_pipeline_status(self) -> list[dict]:
        return self._query("""
            SELECT DISTINCT ON (phase)
                   run_id, phase, status, started_at, completed_at, row_count
            FROM governance.pipeline_runs
            ORDER BY phase, run_id DESC
        """)