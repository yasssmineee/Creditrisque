"""repositories/client_repository.py — Clients + historique crédits"""
from __future__ import annotations
from typing import Optional
from sqlalchemy import text
from sqlalchemy.orm import Session

# Latest run_id par phase
def LR(phase: str) -> str:
    return f"""(
        SELECT run_id FROM governance.pipeline_runs
        WHERE phase='{phase}' AND status='success'
        ORDER BY completed_at DESC LIMIT 1
    )"""


class ClientRepository:
    def __init__(self, db: Session):
        self.db = db

    def _q(self, sql: str, params: dict = {}) -> list[dict]:
        try:
            rows = self.db.execute(text(sql), params).fetchall()
            return [dict(r._mapping) for r in rows]
        except Exception as e:
            print(f"[ClientRepo] SQL error : {e}")
            return []

    def _q1(self, sql: str, params: dict = {}) -> Optional[dict]:
        try:
            row = self.db.execute(text(sql), params).fetchone()
            return dict(row._mapping) if row else None
        except Exception as e:
            print(f"[ClientRepo] SQL error : {e}")
            return None

    def search(self, query: str, segment: str | None = None,
               limit: int = 50, offset: int = 0) -> list[dict]:
        """
        Source principale : fact_ifrs9_ecl (Phase 5) + fact_decisions (Phase 8)
        Ces tables contiennent tous les comptes scorés avec leurs résultats.
        On joint fact_credit_accounts pour les infos complémentaires.
        """
        filters = [f"fi.run_id = {LR('phase5')}"]
        params  = {"limit": limit, "offset": offset}

        if query:
            filters.append("""(
                fi.account_id ILIKE :q
                OR fa.profession ILIKE :q
            )""")
            params["q"] = f"%{query}%"
        if segment:
            filters.append("fi.segment = :seg")
            params["seg"] = segment

        where = " AND ".join(filters)
        return self._q(f"""
            SELECT
                fi.account_id,
                fi.segment,
                fa.profession,
                fa.type_garantie,
                fa.revenu_mensuel_xof,
                fa.credit_amount_xof,
                fa.annual_rate,
                fi.stage,
                fi.ecl_xof,
                fi.pd_used,
                fi.lgd,
                fi.ead_xof,
                fd.decision,
                fd.decision_label,
                fd.raroc
            FROM risk.fact_ifrs9_ecl fi
            LEFT JOIN staging.fact_credit_accounts fa
                ON fa.account_id = fi.account_id
                AND fa.run_id = {LR('phase2a')}
            LEFT JOIN risk.fact_decisions fd
                ON fd.account_id = fi.account_id
                AND fd.run_id = {LR('phase8')}
            WHERE {where}
            ORDER BY fi.account_id
            LIMIT :limit OFFSET :offset
        """, params)

    def get_by_id(self, account_id: str) -> Optional[dict]:
        return self._q1(f"""
            SELECT
                fi.account_id,
                fi.segment,
                fi.stage,
                fi.pd_used,
                fi.pd_12m,
                fi.pd_lifetime,
                fi.lgd,
                fi.ead_xof,
                fi.ecl_xof,
                fa.credit_amount_xof,
                fa.duration_months,
                fa.annual_rate,
                fa.type_garantie,
                fa.ratio_couverture,
                fa.profession,
                fa.revenu_mensuel_xof,
                fa.stabilite_profil,
                fa.dti,
                fa.n_restructurations,
                fa.max_dpd_previous,
                fa.loan_type,
                fd.decision,
                fd.decision_label,
                fd.raroc,
                fd.rule_triggered,
                fd.conditions,
                fd.above_hurdle,
                fd.taux_suggere,
                fp.eva_xof,
                fp.revenu_net_xof AS expected_revenue_xof,
                fp.capital_eco_xof,
                fp.marge_nette_pct,
                fp.taux_sous_prix
            FROM risk.fact_ifrs9_ecl fi
            LEFT JOIN staging.fact_credit_accounts fa
                ON fa.account_id = fi.account_id
                AND fa.run_id = {LR('phase2a')}
            LEFT JOIN risk.fact_decisions fd
                ON fd.account_id = fi.account_id
                AND fd.run_id = {LR('phase8')}
            LEFT JOIN risk.fact_profitability fp
                ON fp.account_id = fi.account_id
                AND fp.run_id = {LR('phase7')}
            WHERE fi.account_id = :aid
            AND fi.run_id = {LR('phase5')}
            LIMIT 1
        """, {"aid": account_id})

    def get_shap(self, account_id: str) -> list[dict]:
        """SHAP individuel si dispo, sinon SHAP global du segment."""
        individual = self._q(f"""
            SELECT feature_name, shap_value, feature_value, rank
            FROM risk.fact_shap_decisions
            WHERE account_id = :aid
            AND run_id = {LR('phase4')}
            ORDER BY ABS(shap_value) DESC
            LIMIT 10
        """, {"aid": account_id})

        if individual:
            return individual

        # Fallback SHAP global du segment
        row = self._q1(f"""
            SELECT segment FROM risk.fact_ifrs9_ecl
            WHERE account_id = :aid AND run_id = {LR('phase5')}
            LIMIT 1
        """, {"aid": account_id})

        if not row:
            return []

        return self._q(f"""
            SELECT
                feature       AS feature_name,
                shap_mean_abs AS shap_value,
                NULL::numeric AS feature_value,
                rank
            FROM risk.fact_shap_global
            WHERE segment = :seg AND role = 'champion'
            AND run_id = {LR('phase4')}
            ORDER BY rank
            LIMIT 10
        """, {"seg": row.get("segment", "RETAIL")})

    def get_dpd_history(self, account_id: str) -> list[dict]:
        return self._q(f"""
            SELECT month, dpd_state, is_default, consecutive_90plus
            FROM staging.fact_monthly_dpd_panel
            WHERE account_id = :aid
            AND run_id = {LR('phase2a')}
            ORDER BY month
        """, {"aid": account_id})

    def get_stress_impact(self, account_id: str) -> list[dict]:
        return self._q(f"""
            SELECT scenario, pd_used AS pd_stressed,
                   ecl_xof AS ecl_stressed_xof, stage
            FROM risk.fact_stress_ecl
            WHERE account_id = :aid
            AND run_id = {LR('phase6')}
            ORDER BY scenario
        """, {"aid": account_id})