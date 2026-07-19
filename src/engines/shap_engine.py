"""
shap_engine.py — SHAPEngine : Explainability Layer
====================================================

Calcule les valeurs SHAP (SHapley Additive exPlanations)
pour tous les modèles PD entraînés (champion + challengers).

Deux niveaux d'analyse :

  Global  : importance des features sur l'ensemble du portefeuille
            → SHAP mean absolute value par feature
            → utilisé pour : audit modèle, validation MRM,
              documentation réglementaire, Page 8 dashboard

  Individuel : explication par compte client
            → top N facteurs de risque + facteurs protecteurs
            → archivé par décision (audit trail réglementaire)
            → utilisé pour : justification refus/accord,
              Page 9 dashboard (waterfall SHAP)

Explainers utilisés :
  LR      → LinearExplainer (exact, rapide)
  XGBoost → TreeExplainer (exact pour les arbres)
  LightGBM → TreeExplainer (exact pour les arbres)

Note sur la calibration :
  SHAP est calculé sur les scores BRUTS des modèles,
  pas sur les probabilités calibrées. La calibration
  (Platt/Isotonic) est une transformation monotone —
  elle ne modifie pas le rang des features ni leur
  contribution relative. Les SHAP values restent donc
  interprétables et cohérentes avec les PD calibrées.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import shap
import warnings
warnings.filterwarnings("ignore")

from engines.base_engine import BaseEngine
from engines.pd_engine import PDEngine


class SHAPEngine(BaseEngine):
    """Engine SHAP — calcul global et individuel pour tous les modèles PD.

    Parameters
    ----------
    n_background : taille du jeu de background pour les explainers
                   (utilisé pour LinearExplainer et KernelExplainer)
    top_n        : nombre de features à retenir dans les explications
                   individuelles
    """

    def __init__(
        self,
        n_background: int = 100,
        top_n:        int = 10,
        version:      str = "1.0",
        role:         str = "production",
    ):
        super().__init__(segment="ALL", version=version, role=role)
        self.n_background = n_background
        self.top_n        = top_n

        # Attributs après fit()
        self.explainers_         = {}   # {segment_algo: explainer}
        self.shap_values_global_ = {}   # {segment_algo: DataFrame importance}
        self.feature_names_      = {}   # {segment_algo: list}

    # ── Création des explainers ────────────────────────────────

    def _make_explainer(
        self,
        algo:     str,
        model,
        scaler,
        X_background: pd.DataFrame,
    ):
        """Crée le bon explainer selon l'algorithme."""
        X_bg = X_background.fillna(0)
        X_bg_arr = scaler.transform(X_bg) if scaler is not None else X_bg.values

        if algo == "lr":
            # LinearExplainer : exact pour les modèles linéaires
            explainer = shap.LinearExplainer(
                model,
                X_bg_arr,
                feature_names=list(X_background.columns),
            )
        elif algo in ("xgb", "lgbm"):
            # TreeExplainer : exact pour les arbres de décision
            explainer = shap.TreeExplainer(
                model,
                feature_names=list(X_background.columns),
            )
        else:
            raise ValueError(f"Algo non supporté pour SHAP : {algo!r}")

        return explainer

    def _compute_shap_values(
        self,
        explainer,
        algo:   str,
        scaler,
        X:      pd.DataFrame,
    ) -> np.ndarray:
        """Calcule les SHAP values pour un jeu de données."""
        X_arr = scaler.transform(X.fillna(0)) if scaler is not None else X.fillna(0).values

        if algo == "lr":
            sv = explainer.shap_values(X_arr)
            # LinearExplainer retourne parfois une liste pour classification binaire
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
        else:
            sv = explainer.shap_values(X.fillna(0))
            # TreeExplainer XGBoost/LightGBM : peut retourner array 2D directement
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            # Si shape est (n, p, 2) → prendre classe positive
            if sv.ndim == 3:
                sv = sv[:, :, 1]

        return sv.astype(float)

    # ── Interface publique ─────────────────────────────────────

    def fit(
        self,
        pd_engine:    PDEngine,
        X_background: pd.DataFrame,
        X_explain:    pd.DataFrame | None = None,
        y_explain:    pd.Series | None = None,
    ) -> "SHAPEngine":
        """Entraîne les explainers et calcule les SHAP values globales.

        Parameters
        ----------
        pd_engine    : PDEngine (Retail ou Corporate) déjà entraîné
        X_background : données de background pour les explainers
                       (sous-échantillon représentatif du train)
        X_explain    : données sur lesquelles calculer les SHAP globaux
                       (si None → utilise X_background)
        y_explain    : labels correspondants (pour les métriques)
        """
        segment = pd_engine.segment

        if X_explain is None:
            X_explain = X_background

        # Sous-échantillon background (stabilité + vitesse)
        if len(X_background) > self.n_background:
            bg = X_background.sample(n=self.n_background, random_state=42)
        else:
            bg = X_background.copy()

        for algo in pd_engine.algos_:
            key = f"{segment}_{algo}"
            model  = pd_engine.models_[algo]
            scaler = pd_engine.scalers_.get(algo)
            feature_names = pd_engine.feature_names_in_

            print(f"  [SHAP] {segment} — {algo.upper()} ...")

            try:
                # 1. Créer l'explainer
                explainer = self._make_explainer(algo, model, scaler, bg)
                self.explainers_[key] = explainer
                self.feature_names_[key] = feature_names

                # 2. SHAP values sur X_explain (ou sous-échantillon)
                n_explain = min(len(X_explain), 500)
                X_sub = X_explain.sample(n=n_explain, random_state=42) \
                        if len(X_explain) > n_explain else X_explain.copy()

                sv = self._compute_shap_values(explainer, algo, scaler, X_sub)

                # 3. Importance globale = mean(|SHAP|)
                mean_abs = np.mean(np.abs(sv), axis=0)
                importance_df = pd.DataFrame({
                    "feature":           feature_names,
                    "shap_mean_abs":     mean_abs,
                    "shap_std":          np.std(np.abs(sv), axis=0),
                }).sort_values("shap_mean_abs", ascending=False).reset_index(drop=True)

                importance_df["rank"]    = range(1, len(importance_df) + 1)
                importance_df["segment"] = segment
                importance_df["algo"]    = algo
                importance_df["role"]    = (
                    "champion" if algo == pd_engine.champion_ else "challenger"
                )

                self.shap_values_global_[key] = importance_df
                print(f"    Top 5 : {importance_df['feature'].head(5).tolist()}")

            except Exception as e:
                print(f"    ⚠️ SHAP échoué pour {key} : {e}")

        self._mark_fitted({
            "segment":        segment,
            "n_models":       len(pd_engine.algos_),
            "n_background":   len(bg),
            "n_explain":      min(len(X_explain), 500),
        })
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Non applicable pour un engine d'explainability.
        Retourne None — la méthode abstraite est satisfaite."""
        return np.array([])

    # ── Explication individuelle ───────────────────────────────

    def explain_one(
        self,
        account_id:  str,
        X_one:       pd.DataFrame,
        pd_engine:   PDEngine,
        algo:        str | None = None,
    ) -> dict:
        """Génère une explication SHAP pour un compte client.

        Parameters
        ----------
        account_id : identifiant du compte (pour l'archivage)
        X_one      : DataFrame d'une seule ligne (features du compte)
        pd_engine  : PDEngine entraîné
        algo       : algorithme à utiliser (None = champion)

        Returns
        -------
        dict avec :
            account_id, pd_calibree, shap_baseline,
            top_risk_factors (↑ risque),
            top_protective_factors (↓ risque),
            all_shap_values,
            recommendation_text
        """
        self._check_fitted()
        segment = pd_engine.segment
        algo    = algo or pd_engine.champion_
        key     = f"{segment}_{algo}"

        if key not in self.explainers_:
            raise ValueError(f"Pas d'explainer disponible pour {key!r}")

        explainer     = self.explainers_[key]
        model         = pd_engine.models_[algo]
        scaler        = pd_engine.scalers_.get(algo)
        feature_names = self.feature_names_[key]

        # PD calibrée
        pd_cal = float(pd_engine.predict_proba(X_one, algo=algo)[0])

        # SHAP values individuelles
        sv = self._compute_shap_values(explainer, algo, scaler, X_one)
        sv_flat = sv.flatten()

        # Construire le tableau feature / valeur / SHAP
        feature_values = X_one.fillna(0).iloc[0]
        shap_df = pd.DataFrame({
            "feature":       feature_names,
            "feature_value": [float(feature_values.get(f, 0)) for f in feature_names],
            "shap_value":    sv_flat,
        }).sort_values("shap_value", ascending=False)

        # Top N facteurs de risque (SHAP positif → augmente le risque)
        risk_factors = (
            shap_df[shap_df["shap_value"] > 0]
            .head(self.top_n)
            .to_dict("records")
        )

        # Top N facteurs protecteurs (SHAP négatif → réduit le risque)
        protective_factors = (
            shap_df[shap_df["shap_value"] < 0]
            .tail(self.top_n)
            .sort_values("shap_value")
            .to_dict("records")
        )

        # Baseline (valeur attendue du modèle)
        baseline = float(explainer.expected_value) \
                   if hasattr(explainer, "expected_value") else 0.0

        # Texte de recommandation automatique
        top_risk_names = [f["feature"] for f in risk_factors[:3]]
        top_prot_names = [f["feature"] for f in protective_factors[:3]]

        recommendation_text = (
            f"PD estimée : {pd_cal:.1%}. "
            + (f"Principaux facteurs de risque : {', '.join(top_risk_names)}. " if top_risk_names else "")
            + (f"Facteurs atténuants : {', '.join(top_prot_names)}." if top_prot_names else "")
        )

        return {
            "account_id":            account_id,
            "segment":               segment,
            "algo":                  algo,
            "pd_calibree":           pd_cal,
            "shap_baseline":         baseline,
            "n_features":            len(feature_names),
            "top_risk_factors":      risk_factors,
            "top_protective_factors": protective_factors,
            "all_shap_values":       shap_df.to_dict("records"),
            "recommendation_text":   recommendation_text,
        }

    def explain_batch(
        self,
        X:         pd.DataFrame,
        pd_engine: PDEngine,
        account_ids: list[str] | None = None,
        algo:      str | None = None,
    ) -> pd.DataFrame:
        """Génère les SHAP values pour un batch de comptes.

        Returns
        -------
        DataFrame avec une ligne par compte et les top N
        features + leurs SHAP values.
        """
        self._check_fitted()
        segment = pd_engine.segment
        algo    = algo or pd_engine.champion_
        key     = f"{segment}_{algo}"

        if key not in self.explainers_:
            raise ValueError(f"Pas d'explainer disponible pour {key!r}")

        explainer     = self.explainers_[key]
        model         = pd_engine.models_[algo]
        scaler        = pd_engine.scalers_.get(algo)
        feature_names = self.feature_names_[key]

        if account_ids is None:
            account_ids = [f"ACC_{i:06d}" for i in range(len(X))]

        # SHAP values batch
        sv = self._compute_shap_values(explainer, algo, scaler, X)
        pd_vals = pd_engine.predict_proba(X, algo=algo)

        rows = []
        for i, acc_id in enumerate(account_ids):
            sv_i = sv[i]
            # Top feature par SHAP absolu
            top_idx = np.argsort(np.abs(sv_i))[::-1][:self.top_n]
            row = {
                "account_id":   acc_id,
                "segment":      segment,
                "algo":         algo,
                "pd_calibree":  float(pd_vals[i]),
            }
            for rank, idx in enumerate(top_idx, 1):
                row[f"feature_{rank}"]     = feature_names[idx]
                row[f"shap_{rank}"]        = float(sv_i[idx])
                row[f"feature_val_{rank}"] = float(X.fillna(0).iloc[i, idx])
            rows.append(row)

        return pd.DataFrame(rows)

    def get_global_importance(
        self,
        segment: str,
        algo:    str | None = None,
    ) -> pd.DataFrame:
        """Retourne le tableau d'importance globale pour un modèle."""
        self._check_fitted()
        keys = [k for k in self.shap_values_global_ if k.startswith(segment)]
        if not keys:
            raise ValueError(f"Pas de SHAP global disponible pour {segment!r}")

        if algo:
            key = f"{segment}_{algo}"
            return self.shap_values_global_.get(key, pd.DataFrame())

        # Retourner le champion par défaut
        champion_key = next(
            (k for k in keys
             if self.shap_values_global_[k].get("role", "").values[0] == "champion"
             if hasattr(self.shap_values_global_[k].get("role", ""), "values")
            ),
            keys[0]
        )
        return self.shap_values_global_.get(champion_key, self.shap_values_global_[keys[0]])

    def summary(self) -> dict:
        base = super().summary()
        base.update({
            "models_explained": list(self.explainers_.keys()),
            "n_background":     self.n_background,
            "top_n":            self.top_n,
        })
        return base


    # ── Gouvernance intégrée ──────────────────────────────────

    def log_governance(
        self,
        segment:     str,
        input_hash:  str = "",
        output_hash: str = "",
    ) -> None:
        """Connecte SHAPEngine à AuditTrail + DataLineage.

        AuditTrail  → EventType.SHAP_EXPLANATION
        DataLineage → Features → Model → SHAP
        """
        try:
            import sys
            from pathlib import Path
            ROOT = Path(__file__).resolve().parent.parent.parent
            sys.path.append(str(ROOT / "src"))
            from governance import AuditTrail, EventType, DataLineage

            logs = ROOT / "logs"
            audit   = AuditTrail(logs / "audit_trail.jsonl")
            lineage = DataLineage(logs / "data_lineage.jsonl")

            audit.log(
                "system:phase4",
                EventType.SHAP_EXPLANATION,
                "engines.shap_engine",
                {
                    "segment":          segment,
                    "models_explained": list(self.explainers_.keys()),
                    "n_background":     self.n_background,
                    "top_n":            self.top_n,
                },
            )

            lineage.register(
                dataset_name=f"shap_global_{segment.lower()}",
                dataset_version_hash=output_hash[:8] if output_hash else "phase4",
                source_type="derived",
                transformation=f"SHAP values — PDEngine {segment} — tous algorithmes",
                module="engines.shap_engine",
                parents=[
                    {"dataset_name": f"feature_{segment.lower()}_snapshots.parquet",
                     "hash": input_hash},
                    {"dataset_name": f"pd_engine_{segment.lower()}.joblib"},
                ],
                row_count=sum(len(df) for df in self.shap_values_global_.values()),
                column_count=0,
            )
            print(f"  [GOV] AuditTrail ✅  DataLineage ✅  (segment={segment})")

        except Exception as e:
            print(f"  [GOV] Gouvernance SHAP non disponible : {e}")

    def archive_decisions(
        self,
        shap_batch_df: pd.DataFrame,
        fallback_path: str | None = None,
    ) -> bool:
        """Archive les SHAP values par décision dans PostgreSQL.

        Schéma fact_shap_decisions (une ligne par feature par compte) :
            decision_id   : UUID unique par décision
            account_id    : identifiant du compte
            model_name    : ex "RETAIL_lr", "CORPORATE_lgbm"
            feature_name  : nom de la feature
            shap_value    : contribution SHAP de cette feature
            feature_value : valeur réelle de la feature
            prediction    : PD calibrée du compte
            timestamp     : horodatage ISO

        Fallback : si PostgreSQL indisponible → parquet au chemin
                   fallback_path.
        """
        import uuid
        from datetime import datetime

        rows = []
        for _, row in shap_batch_df.iterrows():
            decision_id = str(uuid.uuid4())
            ts = datetime.now().isoformat()
            n = 1
            while f"feature_{n}" in row.index:
                rows.append({
                    "decision_id":   decision_id,
                    "account_id":    row["account_id"],
                    "model_name":    f"{row['segment']}_{row['algo']}",
                    "feature_name":  row[f"feature_{n}"],
                    "shap_value":    float(row[f"shap_{n}"]),
                    "feature_value": float(row.get(f"feature_val_{n}", 0.0)),
                    "prediction":    float(row["pd_calibree"]),
                    "timestamp":     ts,
                })
                n += 1

        long_df = pd.DataFrame(rows)

        # Tentative PostgreSQL
        try:
            from sqlalchemy import create_engine, text
            from data_engineering.db_connector import get_connection_params
            p = get_connection_params()
            engine = create_engine(
                f"postgresql://{p['user']}:{p['password']}@{p['host']}:{p['port']}/{p['dbname']}"
            )
            create_sql = """
            CREATE TABLE IF NOT EXISTS credit_risk.fact_shap_decisions (
                decision_id   VARCHAR(36),
                account_id    VARCHAR(50),
                model_name    VARCHAR(100),
                feature_name  VARCHAR(100),
                shap_value    FLOAT,
                feature_value FLOAT,
                prediction    FLOAT,
                timestamp     VARCHAR(30)
            );"""
            with engine.connect() as conn:
                conn.execute(text(create_sql))
                conn.commit()
            long_df.to_sql(
                "fact_shap_decisions", engine,
                schema="credit_risk", if_exists="append",
                index=False, method="multi",
            )
            print(f"  ✅ PostgreSQL — {len(long_df)} lignes dans fact_shap_decisions")
            return True

        except Exception as e:
            if fallback_path:
                long_df.to_parquet(fallback_path, index=False)
                print(f"  ⚠️  PostgreSQL indisponible → fallback parquet ({len(long_df)} lignes)")
            else:
                print(f"  ⚠️  PostgreSQL indisponible : {e}")
            return False

