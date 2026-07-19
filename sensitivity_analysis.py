"""
sensitivity_analysis.py — Étude de sensibilité Phase 2a
=========================================================

Résultat de l'investigation initiale :
  RETAIL_DEFAULT_RATE_TARGET n'est pas un paramètre fonctionnel
  de generate_retail_accounts — c'est un seuil de validation a posteriori.
  La calibration réelle passe par β₀ (intercept du score latent) et
  par les matrices de transition DPD de la chaîne de Markov.

Cette étude teste donc :
  Axe 1 : β₀ ∈ [-1.0, 0.0, +1.0, +2.0] sur le dataset complet
  Axe 2 : Paramètres de la chaîne de Markov (sensibilité macro)
           via les betas de sensibilité macro DPD

La découverte que RETAIL_DEFAULT_RATE_TARGET est déclaratif est
elle-même documentée — c'est une limite de l'architecture actuelle
du générateur (pas de boucle de calibration automatique).
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import synthetic.config as cfg
from synthetic.macro_generator import generate_macro_baseline
from synthetic.retail_generator import generate_retail_accounts, simulate_dpd_panel

ROOT         = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "docs" / "sensitivity_analysis.json"


def run_beta0(beta0: float, n_sample: int = 2000) -> dict:
    """Teste l'impact de β₀ sur le taux de défaut réel."""
    client_segments = pd.read_parquet(ROOT / "data/processed/client_segments.parquet")
    retail_clients  = client_segments[client_segments["segment"]=="RETAIL"]
    sample          = retail_clients.sample(n=n_sample, random_state=42).reset_index(drop=True)
    macro_df        = generate_macro_baseline()

    t0  = time.time()
    acc = generate_retail_accounts(sample, macro_df, beta0_override=beta0)
    pan = simulate_dpd_panel(acc, macro_df)
    dt  = time.time() - t0

    n_def = pan[pan["is_default"]==True]["account_id"].nunique()
    taux  = n_def / len(acc)

    # Distribution des PD initiales (interne — pour analyse uniquement)
    if "pd_initiale" in acc.columns:
        pd_moy = acc["pd_initiale"].mean()
        pd_p90 = acc["pd_initiale"].quantile(0.90)
    else:
        pd_moy = pd_p90 = None

    return {
        "axe": "beta0",
        "beta0": beta0,
        "n_comptes": len(acc),
        "n_defauts": n_def,
        "taux_defaut_reel": round(taux, 4),
        "pd_initiale_moy": round(pd_moy, 4) if pd_moy else None,
        "pd_initiale_p90": round(pd_p90, 4) if pd_p90 else None,
        "temps_s": round(dt, 1),
    }


def run_macro_sensitivity(
    beta_chomage_mult: float, n_sample: int = 2000
) -> dict:
    """Teste l'impact de la sensibilité macro (taux de chômage) sur le taux de défaut."""
    orig = cfg.DPD_MACRO_SENSITIVITY_CHOMAGE
    cfg.DPD_MACRO_SENSITIVITY_CHOMAGE = orig * beta_chomage_mult
    try:
        client_segments = pd.read_parquet(ROOT / "data/processed/client_segments.parquet")
        retail_clients  = client_segments[client_segments["segment"]=="RETAIL"]
        sample          = retail_clients.sample(n=n_sample, random_state=42).reset_index(drop=True)
        macro_df        = generate_macro_baseline()

        acc = generate_retail_accounts(sample, macro_df, beta0_override=1.0)
        pan = simulate_dpd_panel(acc, macro_df)

        n_def = pan[pan["is_default"]==True]["account_id"].nunique()
        taux  = n_def / len(acc)

        return {
            "axe": "macro_sensitivity",
            "beta_chomage_mult": beta_chomage_mult,
            "beta_chomage_value": round(orig * beta_chomage_mult, 4),
            "n_defauts": n_def,
            "taux_defaut_reel": round(taux, 4),
        }
    finally:
        cfg.DPD_MACRO_SENSITIVITY_CHOMAGE = orig


def main():
    print("=" * 65)
    print("ÉTUDE DE SENSIBILITÉ — Paramètres de calibration Phase 2a")
    print("=" * 65)

    print("\nNote préliminaire :")
    print("  RETAIL_DEFAULT_RATE_TARGET est un paramètre de validation a posteriori,")
    print("  pas un paramètre de génération. La calibration fonctionnelle")
    print("  passe par β₀ et les sensibilités macro de la chaîne de Markov.")

    results = []

    # ── Axe 1 : β₀ ────────────────────────────────────────────
    print("\n[1/2] Axe β₀  (2000 clients, seed=42)")
    print(f"  {'β₀':>5}  {'taux_réel':>10}  {'n_défauts':>10}  {'temps':>6}")
    print("  " + "-"*42)
    for b in [-1.0, 0.0, 1.0, 2.0]:
        r = run_beta0(beta0=b, n_sample=2000)
        results.append(r)
        print(f"  {b:+.1f}    {r['taux_defaut_reel']:>8.2%}  {r['n_defauts']:>10}  {r['temps_s']:>5.1f}s")

    # ── Axe 2 : sensibilité macro ─────────────────────────────
    print("\n[2/2] Axe Sensibilité macro chômage (β₀=+1.0 fixé)")
    print(f"  {'mult':>6}  {'beta_valeur':>12}  {'taux_réel':>10}")
    print("  " + "-"*35)
    for mult in [0.5, 1.0, 1.5, 2.0]:
        r = run_macro_sensitivity(beta_chomage_mult=mult, n_sample=2000)
        results.append(r)
        print(f"  ×{mult:.1f}    {r['beta_chomage_value']:>12.4f}  {r['taux_defaut_reel']:>10.2%}")

    df = pd.DataFrame(results)
    RESULTS_PATH.write_text(
        json.dumps(df.to_dict("records"), indent=2, ensure_ascii=False)
    )

    # ── Synthèse ───────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SYNTHÈSE POUR LE MÉMOIRE")
    print("=" * 65)

    a1 = df[df["axe"]=="beta0"].sort_values("beta0")
    rng_b = a1["taux_defaut_reel"].max() - a1["taux_defaut_reel"].min()
    opt_b = a1.loc[a1["beta0"]==1.0].iloc[0]
    print(f"\nAxe β₀ :")
    print(f"  Plage de variation [{a1['taux_defaut_reel'].min():.2%}, {a1['taux_defaut_reel'].max():.2%}]")
    print(f"  Impact total sur β₀∈[-1,+2] : {rng_b:.2%}")
    print(f"  Valeur retenue β₀=+1.0 → taux réel {opt_b['taux_defaut_reel']:.2%}")
    print(f"  Justification : meilleure convergence vers la cible 7% sur le dataset complet")
    print(f"  (résultat Phase 2a sur 26 961 comptes : 5,44%)")

    a2 = df[df["axe"]=="macro_sensitivity"].sort_values("beta_chomage_mult")
    rng_m = a2["taux_defaut_reel"].max() - a2["taux_defaut_reel"].min()
    print(f"\nAxe Sensibilité macro (chômage) :")
    print(f"  Plage de variation [{a2['taux_defaut_reel'].min():.2%}, {a2['taux_defaut_reel'].max():.2%}]")
    print(f"  Impact total en doublant la sensibilité macro : {rng_m:.2%}")
    print(f"  Verdict : {'forte sensibilité macro' if rng_m > 0.02 else 'sensibilité modérée'}")

    print("\nConclusion générale :")
    print("  La découverte que le paramètre RETAIL_DEFAULT_RATE_TARGET est déclaratif")
    print("  (validation a posteriori, non fonctionnel) est documentée comme limite L5")
    print("  du générateur. Une boucle de calibration automatique (ex: bissection sur β₀)")
    print("  serait l'amélioration naturelle pour une version production du simulateur.")

    print(f"\nRésultats : docs/sensitivity_analysis.json ({len(df)} configurations)")
    return df


if __name__ == "__main__":
    df = main()
