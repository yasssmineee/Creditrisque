"""
setup_knowledge_base.py — Création des fichiers .md de la Knowledge Base
=========================================================================

Ce script crée les documents qui ne peuvent pas être téléchargés :
  - glossaire_risque.md     : termes techniques du projet
  - internal/architecture_projet.md  : description des engines Phase 1-10
  - internal/data_dictionary.md      : description des tables PostgreSQL

Les PDFs officiels (IFRS 9, BCEAO) sont à télécharger séparément :
  IFRS 9  : https://www.ifrs.org/issued-standards/list-of-standards/ifrs-9-financial-instruments/
  BCEAO   : https://www.bceao.int/sites/default/files/2018-03/CIRCULAIRE...
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KNOW = ROOT / "data" / "knowledge"


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    print(f"  ✅ {path.relative_to(ROOT)}")


def create_glossaire():
    write(KNOW / "glossary" / "glossaire_risque.md", """\
# Glossaire Risque de Crédit — Contexte UEMOA

## A

**AUC (Area Under the Curve)**
Mesure de performance d'un modèle de classification.
AUC = 0.5 correspond à un modèle aléatoire. AUC = 1 correspond à un modèle parfait.
Dans ce projet : AUC Retail = 0.594, AUC Corporate = 0.851.

## B

**Bâle III**
Accord international sur les fonds propres des banques.
Adapté dans l'UEMOA par la BCEAO avec un ratio de solvabilité minimum de 8%
et un objectif de 10.5% incluant le coussin de conservation des fonds propres.

**BCEAO (Banque Centrale des États de l'Afrique de l'Ouest)**
Institut d'émission commun aux 8 États membres de l'UEMOA.
Émet le Franc CFA (XOF) et supervise les établissements de crédit via la Commission Bancaire.

## C

**Coverage Ratio (Taux de couverture)**
ECL total divisé par EAD total. Mesure le niveau de provisionnement du portefeuille.
Dans ce projet : Coverage = 2.61% (Baseline).

## D

**DPD (Days Past Due)**
Nombre de jours de retard de paiement. Indicateur clé du risque comportemental.
- DPD = 0 : paiement régulier
- DPD 1-30 : retard léger
- DPD 30-90 : retard modéré, signal SICR selon IFRS 9
- DPD supérieur à 90 : défaut présumé selon IFRS 9 paragraphe 5.5.9

**DTI (Debt-to-Income)**
Ratio mensualité divisé par revenu mensuel. Mesure la capacité de remboursement.
Seuil d'alerte : DTI supérieur à 40% pour le Retail, DTI supérieur à 70% pour le Corporate.

## E

**EAD (Exposure At Default)**
Montant de l'exposition estimé au moment du défaut.
Pour les prêts amortissables : encours résiduel estimé au moment du défaut.

**ECL (Expected Credit Loss)**
Perte de crédit attendue selon IFRS 9.
Formule : ECL = PD multiplié par LGD multiplié par EAD.
IFRS 9 exige la comptabilisation anticipée des ECL (modèle de pertes attendues).

**EVA (Economic Value Added)**
Valeur économique ajoutée = RAROC moins Coût du Capital.
EVA positif signifie création de valeur pour l'actionnaire.
Dans ce projet : EVA = -1604 M XOF (portefeuille sous-tarifé).

## F

**Feature Store**
Base de données centralisée des variables utilisées par les modèles de risque.
Dans ce projet : features.feature_retail_snapshots et features.feature_corporate_snapshots
dans PostgreSQL. Versionné par run_id.

## G

**Garantie (types)**
- Hypothèque : sûreté réelle immobilière. LGD moyen ~ 30%.
- Nantissement : sûreté réelle mobilière. LGD moyen ~ 43%.
- Caution : engagement d'un tiers. LGD moyen ~ 58%.
- Sans garantie : crédit non sécurisé. LGD = 100%.

## H

**HITL (Human-in-the-Loop)**
Intervention humaine dans le pipeline automatique.
Dans ce projet : déclenché si la confiance OCR est insuffisante ou si une anomalie
documentaire est détectée. Tracé dans governance.hitl_tickets.

**Hurdle Rate**
Taux de rendement minimum exigé par les actionnaires.
Dans ce projet : 13% pour le Retail, 15% pour le Corporate.

## I

**IFRS 9 (International Financial Reporting Standard 9)**
Norme comptable internationale sur les instruments financiers, en vigueur depuis 2018.
Remplace IAS 39. Introduit le modèle ECL pour la dépréciation des créances.
Applicable dans l'UEMOA depuis 2019 pour les établissements de crédit cotés.

## L

**LGD (Loss Given Default)**
Taux de perte en cas de défaut, après recouvrement des garanties.
LGD = 1 moins le Taux de recouvrement.
Modélisé par Beta Regression dans ce projet. Contraint entre 0 et 1.

**Lifetime ECL**
ECL calculé sur toute la durée de vie de l'instrument financier.
Applicable aux instruments en Stage 2 et Stage 3 selon IFRS 9.

## P

**PD (Probability of Default)**
Probabilité qu'un emprunteur fasse défaut dans les 12 prochains mois.
Modélisé par Logistic Regression (Retail, AUC=0.594) et XGBoost (Corporate, AUC=0.851).

**Pipeline Runs**
Table governance.pipeline_runs dans PostgreSQL.
Chaque exécution d'une phase crée un run_id unique. Principe : jamais de TRUNCATE,
toujours un nouveau run. Permet l'historique complet des calculs.

**PSI (Population Stability Index)**
Mesure la dérive de la distribution d'une variable entre deux périodes.
PSI inférieur à 0.1 : stable. PSI entre 0.1 et 0.25 : dérive modérée. PSI supérieur à 0.25 : dérive significative.
Utilisé dans le monitoring des modèles (Phase 11).

## R

**RAROC (Risk-Adjusted Return on Capital)**
Rendement ajusté du risque.
RAROC = (Revenus nets moins Coûts moins ECL) divisé par Capital économique.
Dans ce projet : RAROC global = -8.66% (portefeuille sous-tarifé côté Corporate).

**Ratio de Couverture**
Valeur des garanties divisée par Montant du crédit.
Plus ce ratio est élevé, meilleur est le LGD (recouvrement plus probable).

**run_id**
Identifiant unique de chaque exécution d'une phase du pipeline.
Toutes les tables de résultats sont versionnées par run_id.
Permet de répondre : "Quels étaient les résultats en janvier 2026 ?"

## S

**SHAP (SHapley Additive exPlanations)**
Méthode d'explicabilité ML basée sur la théorie des jeux de Shapley.
Décompose la contribution de chaque feature à la prédiction du modèle.
Valeur SHAP positive : la feature augmente la PD (plus risqué).
Valeur SHAP négative : la feature diminue la PD (moins risqué).
Top features Retail : dpd_worst_state, pct_months_late, monthly_payment_xof.

**SICR (Significant Increase in Credit Risk)**
Augmentation significative du risque de crédit depuis l'octroi de l'instrument.
Déclenche le passage en Stage 2 selon IFRS 9 paragraphe 5.5.3.
Critères : DPD supérieur à 30 jours, dégradation du rating, conditions macro défavorables.

**Stage (IFRS 9)**
Classification des instruments financiers selon leur niveau de risque :
- Stage 1 : pas de SICR, ECL sur 12 mois. Dans ce projet : 17.1% des comptes.
- Stage 2 : SICR présent, ECL Lifetime. Dans ce projet : 82.9% des comptes.
- Stage 3 : défaut avéré, ECL Lifetime + intérêts sur valeur nette. Dans ce projet : 0%.

**Stress Testing**
Simulation de l'impact de scénarios macro adverses sur le portefeuille.
Dans ce projet : 3 scénarios (Baseline, Adverse, Sévère).
Sévère : ECL multiplié par 3.08 par rapport au Baseline.

## U

**UEMOA (Union Économique et Monétaire Ouest-Africaine)**
Union regroupant 8 pays : Bénin, Burkina Faso, Côte d'Ivoire, Guinée-Bissau,
Mali, Niger, Sénégal, Togo. Monnaie commune : Franc CFA (XOF).

**UL (Unexpected Loss)**
Perte inattendue = différence entre VaR et Expected Loss.
Représente le capital économique nécessaire pour absorber les pertes extrêmes.

## V

**VaR (Value at Risk)**
Perte maximale avec un niveau de confiance donné.
Dans ce projet : VaR 95% = 4 579 M XOF (Baseline Monte Carlo 10 000 simulations).

## X

**XOF (Franc CFA)**
Monnaie de l'UEMOA. Taux fixe : 1 EUR = 655.957 XOF.
Toutes les valeurs monétaires du projet sont exprimées en XOF.

## Z

**Z-Score Altman**
Indicateur de solidité financière pour les entreprises Corporate.
Formule : Z = 1.2 fois WC/TA + 1.4 fois RE/TA + 3.3 fois EBIT/TA + 0.6 fois BVE/TL + S/TA.
Interprétation :
- Z supérieur à 2.99 : entreprise saine
- Z entre 1.81 et 2.99 : zone grise
- Z inférieur à 1.81 : détresse financière
Dans ce projet : Z-Score moyen Corporate décroissant du rating AAA vers CCC (validé Phase 2a).
""")


def create_architecture():
    write(KNOW / "internal" / "architecture_projet.md", """\
# Architecture du Projet — Credit Risk Digital Twin (UEMOA)

## Vue d'ensemble

Projet de modélisation du risque de crédit bancaire pour le contexte UEMOA/BCEAO.
Portefeuille mixte : Retail (60-70%) et Corporate (30-40%).
Données synthétiques calibrées sur un fichier réel (Base_depot.xlsx, 211 824 lignes).

## Stack Technique

- Python (moteur principal)
- PostgreSQL (Data Warehouse — source officielle entre phases)
- MLflow (tracking des expériences ML)
- FastAPI (API REST — Phase 11)
- FAISS + BM25 + sentence-transformers (RAG documentaire — Phase 10)
- Groq / Anthropic (LLM pour l'assistant)

## Schémas PostgreSQL

- staging : données brutes ingérées (stg_client_segments, dim_*, fact_* Phase 2a)
- features : Feature Store (feature_retail_snapshots, feature_corporate_snapshots, feature_document_snapshots)
- risk : résultats des engines (fact_ifrs9_ecl, fact_decisions, fact_profitability, fact_shap_global...)
- governance : traçabilité (pipeline_runs, model_training_runs, dq_check_results, hitl_tickets)
- reporting : vues matérialisées pour le Dashboard (mv_ifrs9_summary, mv_portfolio_risk...)

## Règle fondamentale

PostgreSQL = source officielle entre phases.
Parquets = archive locale / debug / tests uniquement.
Aucun fallback parquet silencieux — si PostgreSQL est indisponible, le pipeline échoue.

## Phase 1 — Data Profiling

Analyse du fichier réel Base_depot.xlsx.
211 824 lignes, 154 619 clients, 50 agences, encours total 284 Mds XOF.
Segmentation : 99.64% Retail, 0.36% Corporate (mais 40% de l'encours Corporate).
Sortie : staging.stg_client_segments dans PostgreSQL.

## Phase 2a — Génération Synthétique (Credit Risk Simulation Engine)

DAG causal à 8 niveaux : Macro → Profil → Capacité → PD latente → Markov → Défaut → LGD → EAD.
14 validations automatiques (monotonie DTI-PD, bornes LGD, états absorbants...).
26 961 comptes Retail, 1 500 comptes Corporate générés.
Taux de défaut : 5.44% Retail, 13.87% Corporate.

## Phase 2c — Feature Store

Snapshots multi-âges : 6, 12, 24 mois (Retail) et 2, 4, 6, 8 trimestres (Corporate).
72 934 snapshots Retail, 5 121 snapshots Corporate dans features.*.
31 features Retail, 39 features Corporate.

## Phase 3 — Modèles de Risque (PD/LGD/EAD)

PDEngine Retail : Logistic Regression (champion, AUC=0.594).
PDEngine Corporate : XGBoost (champion, AUC=0.851).
LGDEngine : Beta Regression (champion, BIC=-6210).
EADEngine : formule mécanique (encours résiduel).
5 modèles tracés dans governance.model_training_runs.

## Phase 4 — Explainability (SHAP)

SHAP global et individuel pour Retail et Corporate.
Top features Retail : dpd_worst_state, pct_months_late, monthly_payment_xof.
Top features Corporate : duration_months, rating_current_score, re_ta.
161 lignes dans risk.fact_shap_global, 800 lignes dans risk.fact_shap_decisions.

## Phase 5 — IFRS 9 Engine

Survival Analysis (Kaplan-Meier + Cox PH) pour les PD Lifetime.
SICR Engine : classification Stage 1/2/3 par règles IFRS 9.
ECL = PD × LGD × EAD.
Résultats : ECL total 2.32 Mds XOF, Coverage 2.61%.
Stage 1 : 17.1%, Stage 2 : 82.9%, Stage 3 : 0%.

## Phase 6 — Stress Testing et Portfolio Analytics

Monte Carlo : 10 000 simulations. VaR 95% = 4 579 M XOF, CVaR = 5 490 M XOF.
3 scénarios : Baseline (×1.00), Adverse (×1.86), Sévère (×3.08).
Portfolio optimization : taux de refus optimal 30% pour maximiser le RAROC.

## Phase 7 — Profitability Engine (RAROC/EVA)

RAROC global = -8.66%. EVA = -1 604 M XOF.
Retail : RAROC = 10.29% (sous hurdle 13%). Corporate : RAROC = -33.23% (sous hurdle 15%).
62.4% des comptes au-dessus du hurdle rate. 14.6% sous-tarifés.

## Phase 8 — Decision Engine

Seuil PD optimal Retail : 1.60%, Corporate : 0.10% (F-beta optimization).
Distribution des décisions : 68.9% APPROVE, 26.4% MANUAL_REVIEW, 4.5% CONDITIONS, 0.1% REJECT.
CreditPolicyEngine, CounterfactualExplainer, WhatIfAnalyzer, DecisionAuditLogger.

## Phase 9 — Client Intelligence & Data Integration Layer

DocumentAI : PaddleOCR + Classification + Extraction générique (Bulletin, Relevé, Bilan).
VerificationAgent : cycle agentique Observe→Raisonne→Décide→Agit.
HITLQueue + PipelineGateway : aucune donnée non validée n'atteint le Feature Builder.
AnomalyDetection : Business Rules + Isolation Forest + LOF (entraîné sur 20 000+ clients).
SnapshotManager : versionnement temporel, jamais d'écrasement.
20 851 comptes scorés en mode batch (risk.fact_phase9_batch_scores).

## Phase 10 — AI Risk Assistant

4 types de questions : REGULATORY (RAG), PORTFOLIO (SQL), CASE (dossier client), EXPLAIN (SHAP).
Router hybride : keywords rapides + similarité sémantique (all-MiniLM-L6-v2).
RAG Engine : agent itératif avec coverage score (adapté du projet RAG existant).
DataEngine : lit exclusivement PostgreSQL via latest_run_id().
CaseEngine : agrège risk.fact_decisions + fact_ifrs9_ecl + fact_shap_decisions + features.*.
LLM Provider abstraction : Groq (LLaMA 3.3 70B) / Anthropic (Claude) / Mock.
Mémoire conversationnelle : 5 derniers échanges, résolution des références pronominales.
Audit trail : chaque interaction enregistrée dans logs/assistant_audit.jsonl.
""")


def create_data_dictionary():
    write(KNOW / "internal" / "data_dictionary.md", """\
# Dictionnaire des Données — PostgreSQL Credit Risk UEMOA

## Schéma staging

### staging.stg_client_segments
Segmentation des clients depuis le fichier réel Base_depot.xlsx.
- run_id : identifiant du batch run (Phase 1)
- CODECLIENT : identifiant client unique
- segment : RETAIL ou CORPORATE
- encours_total_xof : encours total du client en XOF

### staging.dim_client
Profils clients synthétiques générés (Phase 2a).
- client_id : identifiant unique
- segment : RETAIL ou CORPORATE
- age, profession, secteur, localisation
- revenu_mensuel_xof, stabilite_profil

### staging.fact_credit_accounts
Comptes de crédit synthétiques.
- account_id : identifiant unique du compte
- client_id : référence client
- credit_amount_xof : montant du crédit
- duration_months : durée en mois
- annual_rate : taux annuel
- type_garantie : hypotheque, nantissement, caution, sans

### staging.fact_monthly_dpd_panel
Historique mensuel des retards de paiement (60 mois).
- account_id, month_index
- dpd_state : 0, 30, 60, 90 (jours de retard)
- is_default : indicateur de défaut

### staging.dim_macro
Trajectoire macro-économique UEMOA (60 mois).
- month_index
- taux_directeur, inflation, croissance_pib, taux_chomage

## Schéma features

### features.feature_retail_snapshots
Feature Store Retail (Phase 2c). Clé : (run_id, account_id, snapshot_age).
Colonnes principales :
- snapshot_age : âge du snapshot en mois (6, 12, 24)
- credit_amount_xof, duration_months, annual_rate, monthly_payment_xof
- dti : ratio dette/revenu
- revenu_mensuel_xof : revenu mensuel du client
- stabilite_profil : stabilité du profil (0=faible, 3=très stable)
- garantie_type_score : score du type de garantie (0-3)
- dpd_worst_state : pire état de retard observé
- pct_months_late : proportion de mois en retard
- n_dpd30_events, n_dpd60_events, n_dpd90_events : compteurs d'incidents
- max_consecutive_90 : mois consécutifs en retard grave
- dpd_trend : tendance des retards
- macro_inflation, macro_croissance, macro_taux_directeur : variables macro
- default_label : indicateur de défaut (cible ML)

### features.feature_corporate_snapshots
Feature Store Corporate (Phase 2c). Clé : (run_id, account_id, snapshot_age).
Colonnes spécifiques Corporate :
- z_score : Altman Z-Score
- wc_ta : Working Capital / Total Assets
- re_ta : Retained Earnings / Total Assets
- ebit_ta : EBIT / Total Assets
- s_ta : Sales / Total Assets
- bve_tl : Book Value Equity / Total Liabilities
- rating_current_score : score de rating actuel (1=AAA, 7=CCC/D)
- rating_trend : tendance du rating
- n_degradations : nombre de dégradations de rating

### features.feature_document_snapshots
Features extraites des documents clients (Phase 9).
- client_id, run_id, snapshot_date
- revenu_mensuel_xof, salaire_brut_xof (depuis bulletin de salaire)
- solde_bancaire_xof (depuis relevé bancaire)
- chiffre_affaires_xof, ebit_xof, total_actif_xof (depuis bilan Corporate)
- overall_confidence : confiance globale de l'extraction

## Schéma risk

### risk.fact_ifrs9_ecl
Résultats IFRS 9 (Phase 5). Clé : (run_id, account_id).
- stage : 1 (Sain), 2 (SICR), 3 (Défaut)
- pd_12m, pd_lifetime, pd_used : probabilités de défaut
- lgd : Loss Given Default
- ead_xof : Exposure At Default en XOF
- ecl_xof : Expected Credit Loss en XOF

### risk.fact_decisions
Décisions crédit (Phase 8). Clé : (run_id, account_id).
- decision : APPROVE, MANUAL_REVIEW, APPROVE_WITH_CONDITIONS, REJECT
- pd_used : PD utilisée pour la décision
- raroc : Risk-Adjusted Return on Capital
- ecl_xof : ECL calculé
- rule_triggered : règle ayant déclenché la décision
- conditions : conditions attachées à l'approbation

### risk.fact_profitability
Résultats de profitabilité (Phase 7). Clé : (run_id, account_id).
- raroc : RAROC par compte
- eva_xof : Economic Value Added en XOF
- expected_revenue_xof : revenu attendu
- expected_loss_xof : perte attendue
- capital_eco_xof : capital économique alloué

### risk.fact_shap_global
Importance globale des features SHAP (Phase 4).
- feature : nom de la variable
- shap_mean_abs : valeur SHAP absolue moyenne
- rank : rang d'importance
- segment : RETAIL ou CORPORATE
- algo : algorithme (lr, xgb, lgbm)
- role : champion ou challenger

### risk.fact_shap_decisions
SHAP par compte individuel (Phase 4). Format long.
- account_id, feature_name, shap_value, feature_value
- model_name : nom du modèle utilisé

## Schéma governance

### governance.pipeline_runs
Traçabilité de chaque exécution de phase.
- run_id : identifiant unique auto-incrémenté
- phase : phase1, phase2a, phase2c, phase3...phase9
- status : running, success, failed
- started_at, completed_at : timestamps
- row_count : nombre de lignes traitées

### governance.model_training_runs
Traçabilité des modèles ML entraînés (Phase 3).
- run_id : référence au pipeline_run correspondant
- model_name : PDEngine_RETAIL, LGDEngine...
- segment : RETAIL ou CORPORATE
- algo : lr, xgb, lgbm, beta
- role : champion ou challenger
- metrics : AUC, Brier, ECE (format JSON)
- artifact_path : chemin vers le fichier .joblib

### governance.dq_check_results
Résultats des contrôles qualité des données.
- run_id, phase, table_name
- check_name : missing_values, duplicate_key, row_count, label_check
- status : pass, warn, fail
- metric_value : valeur mesurée
- details : détails en JSON

### governance.hitl_tickets
File d'attente Human-in-the-Loop (Phase 9).
- ticket_id : UUID unique
- client_id : client concerné
- status : PENDING, APPROVED, REJECTED, CORRECTED
- reason : raison du déclenchement HITL
- confidence_before : confiance avant intervention humaine
- reviewer : analyste ayant résolu le ticket
- corrections : corrections apportées (JSON)

## Schéma reporting

### reporting.mv_ifrs9_summary
Vue matérialisée : résumé IFRS 9 par stage et segment.
Rafraîchie après chaque run Phase 8 réussi.
- stage, segment, n_comptes, ecl_total_xof, ead_total_xof, coverage_ratio

### reporting.mv_portfolio_risk
Vue matérialisée : métriques de risque du portefeuille.
- pd_moyen, lgd_moyen, ecl_total_xof, var_95_mxof, cvar_95_mxof

### reporting.mv_profitability
Vue matérialisée : métriques de profitabilité par segment.
- segment, raroc_moyen, eva_total_xof, pct_above_hurdle

### reporting.mv_decision_monitoring
Vue matérialisée : distribution des décisions crédit.
- decision, n_comptes, pct_total

### reporting.mv_executive_dashboard
Vue matérialisée consolidée pour le dashboard exécutif.
- Agrège toutes les métriques clés en une seule vue.
""")


def main():
    print("=" * 60)
    print("Setup Knowledge Base — Credit Risk UEMOA")
    print("=" * 60)
    print()
    print("Création des fichiers .md ...")
    print()

    create_glossaire()
    create_architecture()
    create_data_dictionary()

    print()
    print("=" * 60)
    print("Fichiers créés ✅")
    print("=" * 60)
    print()
    print("À télécharger manuellement et placer dans data/knowledge/ :")
    print()
    print("  IFRS 9 (PDF officiel) :")
    print("  https://www.ifrs.org/issued-standards/list-of-standards/ifrs-9-financial-instruments/")
    print()
    print("  BCEAO — Circulaire N°04-2017 (gestion des risques) :")
    print("  https://www.bceao.int/sites/default/files/2018-03/")
    print("  CIRCULAIRE%20N%C2%B004-2017-CB-C%20RELATIVE%20A%20LA%20GESTION")
    print("  %20DES%20RISQUES%20DANS%20LES%20ETABLISSEMENTS%20DE%20CREDIT")
    print("  %20ET%20COMPAGNIES%20FINANCIERES%20DE%20L'UMOA.pdf")
    print()
    print("  BCEAO — Guide du Banquier :")
    print("  https://www.bceao.int/sites/default/files/inline-files/Guide_du_Banquier_0.pdf")
    print()
    print("Structure finale attendue :")
    print("  data/knowledge/")
    print("    glossary/")
    print("    glossaire_risque.md              ✅ créé")
    print("    internal/")
    print("      architecture_projet.md         ✅ créé")
    print("      data_dictionary.md             ✅ créé")
    print("    IFRS9_official.pdf               ⬇️  à télécharger")
    print("    circulaire_04_2017_bceao.pdf     ⬇️  à télécharger")
    print("    guide_banquier_bceao.pdf         ⬇️  à télécharger")
    print()
    print("Ensuite lancer : python run_phase10.py")


if __name__ == "__main__":
    main()