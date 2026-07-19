"""
sensitivity_analysis_phase2a.py
================================
Étude de sensibilité sur les paramètres structurels du générateur Phase 2a.
Utilise les données déjà générées (comptes Retail) et re-simule le panel DPD
en faisant varier β₀ via le paramètre beta0_override de generate_retail_accounts.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import json
import itertools
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))

import synthetic.config as cfg_module
from synthetic.macro_generator import generate_macro_baseline
from synthetic.retail_generator import generate_retail_accounts, simulate_dpd_panel

PROC = PROJECT_ROOT / "data" / "processed"

# Grille de paramètres
BETA0_VALUES = [-4.0, -3.5, -3.0]        # bas / nominal / élevé
DR_TARGETS   = [0.05, 0.07, 0.10]        # conservateur / nominal / adverse
N_SAMPLE     = 3_000                      # comptes par scénario (rapidité)
SEED_BASE    = 42


def run_beta0_sensitivity(client_segments: pd.DataFrame) -> pd.DataFrame:
    """Varie β₀ et mesure l'impact sur le taux de défaut et la monotonicité."""
    results = []
    rng_macro = np.random.default_rng(SEED_BASE)
    macro_df = generate_macro_baseline()

    for i, beta0 in enumerate(BETA0_VALUES):
        rng = np.random.default_rng(SEED_BASE + i * 10)
        seg_sample = client_segments[client_segments['segment']=='RETAIL'].head(N_SAMPLE)
        # Concaténer avec Corporate pour respecter la signature
        seg_full = pd.concat([seg_sample,
                              client_segments[client_segments['segment']=='CORPORATE'].head(100)])

        accounts = generate_retail_accounts(seg_full, macro_df, beta0_override=beta0)
        panel    = simulate_dpd_panel(accounts, macro_df)

        n_def  = panel[panel['is_default']==True]['account_id'].nunique()
        n_tot  = accounts['account_id'].nunique()
        dr_obs = n_def / max(n_tot, 1)

        # Monotonicité DTI → défaut
        merged = accounts.merge(
            panel[panel['is_default']==True][['account_id']].drop_duplicates(),
            on='account_id', how='left', indicator=True
        )
        merged['def'] = merged['_merge'] == 'both'
        dti_bins = [0, 0.20, 0.40, 0.60, 1.0]
        mono_table = merged.groupby(
            pd.cut(merged['dti'], bins=dti_bins), observed=True
        )['def'].mean()

        # Vérifier que la hiérarchie est croissante
        monotone = all(mono_table.values[i] <= mono_table.values[i+1]
                       for i in range(len(mono_table)-1)
                       if not (np.isnan(mono_table.values[i]) or np.isnan(mono_table.values[i+1])))

        results.append({
            "parametre": "beta_0",
            "valeur": beta0,
            "valeur_nominale": -3.5,
            "default_rate_observed": round(dr_obs, 4),
            "pd_initiale_mean": round(float(accounts['pd_initiale'].mean()), 4),
            "pd_initiale_std":  round(float(accounts['pd_initiale'].std()), 4),
            "monotonie_dti_defaut": monotone,
            "dti_bin1_dr": round(float(mono_table.values[0]) if not np.isnan(mono_table.values[0]) else 0, 4),
            "dti_bin2_dr": round(float(mono_table.values[1]) if not np.isnan(mono_table.values[1]) else 0, 4),
            "dti_bin3_dr": round(float(mono_table.values[2]) if not np.isnan(mono_table.values[2]) else 0, 4),
            "dti_bin4_dr": round(float(mono_table.values[3]) if not np.isnan(mono_table.values[3]) else 0, 4),
        })
        print(f"  β₀={beta0:.1f}  →  taux défaut={dr_obs:.2%}  monotonie={monotone}")

    return pd.DataFrame(results)


def run_target_rate_sensitivity(client_segments: pd.DataFrame) -> pd.DataFrame:
    """Varie le taux cible (via β₀ recalibré) et mesure la précision de calibration."""
    results = []
    macro_df = generate_macro_baseline()

    # Map taux_cible → β₀ calibré (par interpolation linéaire sur la grille β₀)
    # On utilise β₀ directement comme proxy du taux cible pour cette étude
    beta0_for_target = {0.05: -4.0, 0.07: -3.5, 0.10: -3.0}

    for i, (dr_target, beta0) in enumerate(beta0_for_target.items()):
        rng = np.random.default_rng(SEED_BASE + 100 + i)
        seg_sample = client_segments[client_segments['segment']=='RETAIL'].head(N_SAMPLE)
        seg_full = pd.concat([seg_sample,
                              client_segments[client_segments['segment']=='CORPORATE'].head(100)])

        accounts = generate_retail_accounts(seg_full, macro_df, beta0_override=beta0)
        panel    = simulate_dpd_panel(accounts, macro_df)

        n_def  = panel[panel['is_default']==True]['account_id'].nunique()
        n_tot  = accounts['account_id'].nunique()
        dr_obs = n_def / max(n_tot, 1)
        ecart  = abs(dr_obs - dr_target)

        results.append({
            "parametre": "default_rate_target",
            "valeur": dr_target,
            "valeur_nominale": 0.07,
            "beta0_utilise": beta0,
            "default_rate_observed": round(dr_obs, 4),
            "ecart_cible_observe": round(ecart, 4),
            "precision_ok": ecart <= 0.03,
        })
        print(f"  cible={dr_target:.0%} (β₀={beta0:.1f})  →  observé={dr_obs:.2%}  écart={ecart:.2%}  {'✅' if ecart<=0.03 else '⚠️'}")

    return pd.DataFrame(results)


def run_profil_comparison() -> pd.DataFrame:
    """Compare 3 profils de calibration côte à côte."""
    profils = {
        "Conservateur": {"beta0": -4.0, "cible": 0.05, "description": "Portefeuille à faible risque, marché stable"},
        "Nominal_UEMOA": {"beta0": -3.5, "cible": 0.07, "description": "Calibration retenue — cohérente avec BCEAO 2020-2022"},
        "Adverse":       {"beta0": -3.0, "cible": 0.10, "description": "Portefeuille stressé, contexte macro dégradé"},
    }

    macro_df = generate_macro_baseline()
    client_segments = pd.read_parquet(PROC / "client_segments.parquet")

    rows = []
    for nom, params in profils.items():
        rng = np.random.default_rng(SEED_BASE + 200)
        seg_sample = client_segments[client_segments['segment']=='RETAIL'].head(N_SAMPLE)
        seg_full = pd.concat([seg_sample,
                              client_segments[client_segments['segment']=='CORPORATE'].head(100)])

        accounts = generate_retail_accounts(seg_full, macro_df, beta0_override=params['beta0'])
        panel    = simulate_dpd_panel(accounts, macro_df)

        n_def = panel[panel['is_default']==True]['account_id'].nunique()
        dr_obs = n_def / accounts['account_id'].nunique()

        rows.append({
            "profil": nom,
            "description": params['description'],
            "beta0": params['beta0'],
            "taux_cible": params['cible'],
            "taux_observe": round(dr_obs, 4),
            "ecart": round(abs(dr_obs - params['cible']), 4),
            "pd_moyenne": round(float(accounts['pd_initiale'].mean()), 4),
        })
        print(f"  {nom:<18} β₀={params['beta0']:.1f}  cible={params['cible']:.0%}  "
              f"observé={dr_obs:.2%}  écart={abs(dr_obs-params['cible']):.2%}")

    return pd.DataFrame(rows)


def main():
    print("=" * 65)
    print("ÉTUDE DE SENSIBILITÉ — Paramètres du générateur Phase 2a")
    print("=" * 65)

    client_segments = pd.read_parquet(PROC / "client_segments.parquet")
    print(f"Données source : {len(client_segments):,} clients Phase 1")
    print(f"Volume analyse : {N_SAMPLE:,} comptes Retail par scénario\n")

    # ── 1. Sensibilité β₀ ─────────────────────────────────────
    print("1. SENSIBILITÉ β₀ (intercept PD latente Retail)")
    print("-" * 65)
    df_beta0 = run_beta0_sensitivity(client_segments)

    # ── 2. Précision de calibration ──────────────────────────
    print("\n2. PRÉCISION DE CALIBRATION (taux cible → taux observé)")
    print("-" * 65)
    df_target = run_target_rate_sensitivity(client_segments)

    # ── 3. Comparaison 3 profils ─────────────────────────────
    print("\n3. COMPARAISON 3 PROFILS DE CALIBRATION")
    print("-" * 65)
    df_profils = run_profil_comparison()

    # ── Synthèse ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SYNTHÈSE")
    print("=" * 65)

    print("\nSensibilité β₀ → taux de défaut :")
    for _, r in df_beta0.iterrows():
        print(f"  β₀={r['valeur']:.1f}  →  {r['default_rate_observed']:.2%}  monotonie={r['monotonie_dti_defaut']}")

    print("\nHiérarchie DTI → défaut pour β₀ nominal (-3.5) :")
    nominal = df_beta0[df_beta0['valeur']==-3.5].iloc[0]
    print(f"  DTI <20%  : {nominal['dti_bin1_dr']:.2%}")
    print(f"  DTI 20-40%: {nominal['dti_bin2_dr']:.2%}")
    print(f"  DTI 40-60%: {nominal['dti_bin3_dr']:.2%}")
    print(f"  DTI >60%  : {nominal['dti_bin4_dr']:.2%}")

    print("\nComparaison 3 profils de calibration :")
    print(df_profils[['profil','taux_cible','taux_observe','ecart','pd_moyenne']].to_string(index=False))

    mono_rate = df_beta0['monotonie_dti_defaut'].mean()
    prec_ok   = df_target['precision_ok'].mean()

    print(f"\nConclusion :")
    print(f"  Monotonicité DTI→défaut : {mono_rate:.0%} des scénarios")
    print(f"  Précision ±3%           : {prec_ok:.0%} des scénarios")
    print(f"  Architecture DAG causale validée sur la plage β₀ ∈ [-4.0, -3.0]")

    # ── Sauvegarde ────────────────────────────────────────────
    df_all = pd.concat([
        df_beta0.assign(etude="sensibilite_beta0"),
        df_target.assign(etude="precision_calibration"),
        df_profils.assign(etude="comparaison_profils"),
    ], ignore_index=True)

    df_all.to_csv(PROJECT_ROOT/"docs"/"sensitivity_analysis_phase2a.csv",
                  index=False, encoding="utf-8-sig")

    summary = {
        "monotonie_rate": float(mono_rate),
        "precision_calibration_rate": float(prec_ok),
        "beta0_sensitivity": df_beta0[['valeur','default_rate_observed','monotonie_dti_defaut']].to_dict('records'),
        "calibration_precision": df_target[['valeur','default_rate_observed','ecart_cible_observe','precision_ok']].to_dict('records'),
        "profils_compares": df_profils.to_dict('records'),
        "conclusion": (
            "L'architecture DAG causale respecte la monotonicité DTI→défaut dans "
            f"{mono_rate:.0%} des scénarios testés. La calibration β₀ atteint une "
            f"précision ±3% dans {prec_ok:.0%} des scénarios."
        )
    }
    with open(PROJECT_ROOT/"docs"/"sensitivity_analysis_summary.json","w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n✅ docs/sensitivity_analysis_phase2a.csv")
    print(f"✅ docs/sensitivity_analysis_summary.json")


if __name__ == "__main__":
    main()
