"""
generate_demo_documents.py — Génération des documents de démonstration
=======================================================================

Génère des PDFs réalistes pour valider le pipeline OCR :
  - Bulletin de salaire (Retail)
  - Relevé bancaire (Retail)
  - Bilan financier simplifié (Corporate)

Ces documents sont générés programmatiquement avec reportlab.
Ils servent de base de démonstration pour le pipeline OCR/extraction.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "src"))

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph,
    Spacer, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "documents" / "samples"


def generate_bulletin_salaire(
    output_path: Path,
    nom:        str = "KONÉ Amadou",
    client_id:  str = "CLI001234",
    salaire_brut: float = 450_000,
    salaire_net:  float = 382_500,
    employeur:  str = "SOCIÉTÉ GÉNÉRALE CÔTE D'IVOIRE",
    poste:      str = "Analyste Financier Senior",
    mois:       str = "Juin 2026",
) -> Path:
    """Génère un bulletin de salaire réaliste en XOF."""
    doc    = SimpleDocTemplate(str(output_path), pagesize=A4,
                               rightMargin=2*cm, leftMargin=2*cm,
                               topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []

    title_style  = ParagraphStyle("title",  fontSize=14, fontName="Helvetica-Bold",
                                   alignment=TA_CENTER, spaceAfter=12)
    header_style = ParagraphStyle("header", fontSize=10, fontName="Helvetica-Bold",
                                   spaceAfter=4)
    normal_style = styles["Normal"]
    normal_style.fontSize = 9

    # ── En-tête ───────────────────────────────────────────────
    story.append(Paragraph(employeur, title_style))
    story.append(Paragraph("BULLETIN DE PAIE", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.darkblue))
    story.append(Spacer(1, 0.3*cm))

    # Informations employé / employeur
    info_data = [
        ["EMPLOYEUR", "", "EMPLOYÉ", ""],
        [employeur, "", f"Nom : {nom}", ""],
        [f"RC : CI-ABJ-2005-B-12345", "", f"Matricule : {client_id}", ""],
        [f"SIÈGE : Abidjan, Plateau", "", f"Poste : {poste}", ""],
        ["", "", f"Date d'embauche : 15/03/2019", ""],
    ]
    info_table = Table(info_data, colWidths=[7*cm, 0.5*cm, 7*cm, 0.5*cm])
    info_table.setStyle(TableStyle([
        ("FONTNAME",  (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",  (0,0), (-1,-1), 9),
        ("TOPPADDING",   (0,0), (-1,-1), 2),
        ("BOTTOMPADDING",(0,0), (-1,-1), 2),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph(f"Période de paie : {mois}", header_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Spacer(1, 0.3*cm))

    # ── Détail de la paie ────────────────────────────────────
    pay_data = [
        ["LIBELLÉ", "BASE", "TAUX", "MONTANT (XOF)"],
        ["Salaire de base", "1", f"{salaire_brut:,.0f}", f"{salaire_brut:,.0f}"],
        ["Prime ancienneté (7 ans)", "1", "7%", f"{salaire_brut*0.07:,.0f}"],
        ["Indemnité logement", "1", "Fixe", "45 000"],
        ["Indemnité transport", "1", "Fixe", "25 000"],
        ["", "", "", ""],
        ["TOTAL BRUT", "", "", f"{salaire_brut*1.07+70000:,.0f}"],
        ["", "", "", ""],
        ["CNPS (part salariale)", "", "6.3%", f"-{salaire_brut*0.063:,.0f}"],
        ["Impôt sur le revenu (IGR)", "", "15.2%", f"-{salaire_brut*0.152:,.0f}"],
        ["", "", "", ""],
        ["NET À PAYER", "", "", f"{salaire_net:,.0f}"],
    ]
    pay_table = Table(pay_data, colWidths=[8*cm, 2*cm, 3*cm, 4*cm])
    pay_table.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),  (-1,0),  colors.darkblue),
        ("TEXTCOLOR",    (0,0),  (-1,0),  colors.white),
        ("FONTNAME",     (0,0),  (-1,0),  "Helvetica-Bold"),
        ("FONTNAME",     (0,6),  (-1,6),  "Helvetica-Bold"),
        ("FONTNAME",     (0,11), (-1,11), "Helvetica-Bold"),
        ("BACKGROUND",   (0,6),  (-1,6),  colors.lightblue),
        ("BACKGROUND",   (0,11), (-1,11), colors.lightgreen),
        ("FONTSIZE",     (0,0),  (-1,-1), 9),
        ("ALIGN",        (1,0),  (-1,-1), "RIGHT"),
        ("GRID",         (0,0),  (-1,-1), 0.5, colors.lightgrey),
        ("TOPPADDING",   (0,0),  (-1,-1), 3),
        ("BOTTOMPADDING",(0,0),  (-1,-1), 3),
    ]))
    story.append(pay_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Cumuls ────────────────────────────────────────────────
    cumul_data = [
        ["CUMULS ANNUELS", "Brut cumulé", "Net cumulé", "IGR cumulé"],
        ["Au 30/06/2026",
         f"{salaire_brut*1.07*6+70000*6:,.0f} XOF",
         f"{salaire_net*6:,.0f} XOF",
         f"{salaire_brut*0.152*6:,.0f} XOF"],
    ]
    cumul_table = Table(cumul_data, colWidths=[4*cm, 4.5*cm, 4.5*cm, 4*cm])
    cumul_table.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), colors.grey),
        ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
        ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,-1), 9),
        ("ALIGN",        (1,0), (-1,-1), "CENTER"),
        ("GRID",         (0,0), (-1,-1), 0.5, colors.lightgrey),
        ("TOPPADDING",   (0,0), (-1,-1), 3),
        ("BOTTOMPADDING",(0,0), (-1,-1), 3),
    ]))
    story.append(cumul_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Pied de page ─────────────────────────────────────────
    footer_style = ParagraphStyle("footer", fontSize=8, textColor=colors.grey,
                                   alignment=TA_CENTER)
    story.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    story.append(Paragraph(
        f"Document généré le 30/{mois.split()[1] if len(mois.split())>1 else '06'}/2026 — "
        f"Confidentiel — {employeur}",
        footer_style
    ))

    doc.build(story)
    return output_path


def generate_releve_bancaire(
    output_path: Path,
    nom:        str = "KONÉ Amadou",
    client_id:  str = "CLI001234",
    iban:       str = "CI93 CI0080 11101 300030350001 74",
    solde_init: float = 1_250_000,
    mois:       str = "Juin 2026",
) -> Path:
    """Génère un relevé bancaire simplifié."""
    import random
    rng = random.Random(42)

    doc    = SimpleDocTemplate(str(output_path), pagesize=A4,
                               rightMargin=2*cm, leftMargin=2*cm,
                               topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []
    title_style = ParagraphStyle("title", fontSize=13, fontName="Helvetica-Bold",
                                  alignment=TA_CENTER, spaceAfter=8)
    normal = styles["Normal"]
    normal.fontSize = 9

    story.append(Paragraph("BANQUE ATLANTIQUE CÔTE D'IVOIRE", title_style))
    story.append(Paragraph("RELEVÉ DE COMPTE", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.darkblue))
    story.append(Spacer(1, 0.3*cm))

    # Info client
    info = [
        [f"Client : {nom}", f"N° Compte : {iban}"],
        [f"ID Client : {client_id}", f"Période : {mois}"],
        [f"Solde initial : {solde_init:,.0f} XOF", ""],
    ]
    t = Table(info, colWidths=[9*cm, 8*cm])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0,0), (-1,-1), 9),
        ("TOPPADDING", (0,0), (-1,-1), 3),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.4*cm))

    # Transactions
    ops = [["DATE", "LIBELLÉ", "DÉBIT (XOF)", "CRÉDIT (XOF)", "SOLDE (XOF)"]]
    solde = solde_init
    transactions = [
        ("01/06", "Solde précédent reporté", 0, 0),
        ("05/06", "Virement salaire SGCI", 0, 382_500),
        ("06/06", "Prélèvement loyer", 150_000, 0),
        ("08/06", "Retrait DAB Plateau", 50_000, 0),
        ("10/06", "Achat supermarché SOCOCE", 32_500, 0),
        ("12/06", "Virement reçu famille", 0, 75_000),
        ("15/06", "Paiement facture CIE", 18_750, 0),
        ("18/06", "Achat en ligne", 45_000, 0),
        ("20/06", "Remise chèque", 0, 120_000),
        ("25/06", "Retrait espèces", 80_000, 0),
        ("28/06", "Frais tenue de compte", 2_500, 0),
        ("30/06", "Intérêts créditeurs", 0, 1_250),
    ]
    for date, lib, debit, credit in transactions:
        if debit:
            solde -= debit
        if credit:
            solde += credit
        ops.append([
            date, lib,
            f"{debit:,.0f}" if debit else "",
            f"{credit:,.0f}" if credit else "",
            f"{solde:,.0f}",
        ])
    ops.append(["", "SOLDE FINAL", "", "", f"{solde:,.0f}"])

    t2 = Table(ops, colWidths=[1.8*cm, 7.2*cm, 3*cm, 3*cm, 3*cm])
    t2.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),  (-1,0),  colors.darkblue),
        ("TEXTCOLOR",    (0,0),  (-1,0),  colors.white),
        ("FONTNAME",     (0,0),  (-1,0),  "Helvetica-Bold"),
        ("FONTNAME",     (0,-1), (-1,-1), "Helvetica-Bold"),
        ("BACKGROUND",   (0,-1), (-1,-1), colors.lightblue),
        ("FONTSIZE",     (0,0),  (-1,-1), 8),
        ("ALIGN",        (2,0),  (-1,-1), "RIGHT"),
        ("GRID",         (0,0),  (-1,-1), 0.3, colors.lightgrey),
        ("TOPPADDING",   (0,0),  (-1,-1), 2),
        ("BOTTOMPADDING",(0,0),  (-1,-1), 2),
    ]))
    story.append(t2)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        "Ce relevé est confidentiel et destiné exclusivement au titulaire du compte.",
        ParagraphStyle("foot", fontSize=7, textColor=colors.grey, alignment=TA_CENTER)
    ))
    doc.build(story)
    return output_path


def generate_bilan_corporate(
    output_path: Path,
    entreprise: str = "COTIVOIRE AGRO SA",
    client_id:  str = "CORP000234",
    exercice:   str = "2025",
    ca:         float = 2_850_000_000,
    ebit:       float = 342_000_000,
    total_actif:float = 4_200_000_000,
    dettes_lt:  float = 980_000_000,
    capitaux:   float = 1_750_000_000,
) -> Path:
    """Génère un bilan financier simplifié Corporate."""
    doc    = SimpleDocTemplate(str(output_path), pagesize=A4,
                               rightMargin=2*cm, leftMargin=2*cm,
                               topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []
    title_style = ParagraphStyle("title", fontSize=13, fontName="Helvetica-Bold",
                                  alignment=TA_CENTER, spaceAfter=8)

    story.append(Paragraph(entreprise, title_style))
    story.append(Paragraph(f"ÉTATS FINANCIERS SIMPLIFIÉS — EXERCICE {exercice}", title_style))
    story.append(Paragraph(f"Référence client : {client_id}", ParagraphStyle(
        "sub", fontSize=9, alignment=TA_CENTER, textColor=colors.grey, spaceAfter=10)))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.darkblue))
    story.append(Spacer(1, 0.4*cm))

    # BILAN ACTIF
    story.append(Paragraph("BILAN — ACTIF (en milliers XOF)", ParagraphStyle(
        "h2", fontSize=10, fontName="Helvetica-Bold", spaceAfter=4)))
    actif_data = [
        ["ACTIF", f"{exercice}", f"{int(exercice)-1}"],
        ["Immobilisations corporelles nettes", f"{total_actif*0.45/1e3:,.0f}", f"{total_actif*0.42/1e3:,.0f}"],
        ["Immobilisations financières", f"{total_actif*0.08/1e3:,.0f}", f"{total_actif*0.09/1e3:,.0f}"],
        ["Stocks", f"{total_actif*0.18/1e3:,.0f}", f"{total_actif*0.19/1e3:,.0f}"],
        ["Créances clients", f"{total_actif*0.20/1e3:,.0f}", f"{total_actif*0.22/1e3:,.0f}"],
        ["Trésorerie & équivalents", f"{total_actif*0.09/1e3:,.0f}", f"{total_actif*0.08/1e3:,.0f}"],
        ["TOTAL ACTIF", f"{total_actif/1e3:,.0f}", f"{total_actif*0.95/1e3:,.0f}"],
    ]
    t_actif = Table(actif_data, colWidths=[9*cm, 4*cm, 4*cm])
    t_actif.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),  (-1,0),  colors.darkblue),
        ("TEXTCOLOR",    (0,0),  (-1,0),  colors.white),
        ("FONTNAME",     (0,0),  (-1,0),  "Helvetica-Bold"),
        ("FONTNAME",     (0,-1), (-1,-1), "Helvetica-Bold"),
        ("BACKGROUND",   (0,-1), (-1,-1), colors.lightblue),
        ("FONTSIZE",     (0,0),  (-1,-1), 9),
        ("ALIGN",        (1,0),  (-1,-1), "RIGHT"),
        ("GRID",         (0,0),  (-1,-1), 0.3, colors.lightgrey),
        ("TOPPADDING",   (0,0),  (-1,-1), 3),
        ("BOTTOMPADDING",(0,0),  (-1,-1), 3),
    ]))
    story.append(t_actif)
    story.append(Spacer(1, 0.4*cm))

    # COMPTE DE RÉSULTAT
    story.append(Paragraph("COMPTE DE RÉSULTAT (en milliers XOF)", ParagraphStyle(
        "h2", fontSize=10, fontName="Helvetica-Bold", spaceAfter=4)))
    cr_data = [
        ["LIBELLÉ", f"{exercice}", f"{int(exercice)-1}"],
        ["Chiffre d'affaires", f"{ca/1e3:,.0f}", f"{ca*0.88/1e3:,.0f}"],
        ["Achats consommés", f"{-ca*0.52/1e3:,.0f}", f"{-ca*0.88*0.53/1e3:,.0f}"],
        ["Valeur ajoutée", f"{ca*0.48/1e3:,.0f}", f"{ca*0.88*0.47/1e3:,.0f}"],
        ["Charges de personnel", f"{-ca*0.18/1e3:,.0f}", f"{-ca*0.88*0.19/1e3:,.0f}"],
        ["EBITDA", f"{ca*0.30/1e3:,.0f}", f"{ca*0.88*0.28/1e3:,.0f}"],
        ["Amortissements", f"{-ca*0.06/1e3:,.0f}", f"{-ca*0.88*0.06/1e3:,.0f}"],
        ["EBIT (Résultat d'exploitation)", f"{ebit/1e3:,.0f}", f"{ebit*0.82/1e3:,.0f}"],
        ["Charges financières nettes", f"{-ebit*0.22/1e3:,.0f}", f"{-ebit*0.82*0.25/1e3:,.0f}"],
        ["Résultat avant impôt", f"{ebit*0.78/1e3:,.0f}", f"{ebit*0.82*0.75/1e3:,.0f}"],
        ["Impôt sur les bénéfices (25%)", f"{-ebit*0.78*0.25/1e3:,.0f}", f"{-ebit*0.82*0.75*0.25/1e3:,.0f}"],
        ["RÉSULTAT NET", f"{ebit*0.78*0.75/1e3:,.0f}", f"{ebit*0.82*0.75*0.75/1e3:,.0f}"],
    ]
    t_cr = Table(cr_data, colWidths=[9*cm, 4*cm, 4*cm])
    t_cr.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),  (-1,0),  colors.darkblue),
        ("TEXTCOLOR",    (0,0),  (-1,0),  colors.white),
        ("FONTNAME",     (0,0),  (-1,0),  "Helvetica-Bold"),
        ("FONTNAME",     (0,-1), (-1,-1), "Helvetica-Bold"),
        ("BACKGROUND",   (0,-1), (-1,-1), colors.lightgreen),
        ("FONTSIZE",     (0,0),  (-1,-1), 9),
        ("ALIGN",        (1,0),  (-1,-1), "RIGHT"),
        ("GRID",         (0,0),  (-1,-1), 0.3, colors.lightgrey),
        ("TOPPADDING",   (0,0),  (-1,-1), 3),
        ("BOTTOMPADDING",(0,0),  (-1,-1), 3),
    ]))
    story.append(t_cr)
    story.append(Spacer(1, 0.3*cm))

    # Ratios clés
    ratios = [
        ["RATIOS FINANCIERS CLÉS", f"{exercice}"],
        ["Marge EBIT", f"{ebit/ca:.1%}"],
        ["Rentabilité des capitaux propres (ROE)", f"{ebit*0.78*0.75/capitaux:.1%}"],
        ["Ratio d'endettement (Dettes LT / Capitaux)", f"{dettes_lt/capitaux:.2f}x"],
        ["Chiffre d'affaires / Total actif", f"{ca/total_actif:.2f}x"],
    ]
    t_rat = Table(ratios, colWidths=[10*cm, 7*cm])
    t_rat.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), colors.grey),
        ("TEXTCOLOR",    (0,0), (-1,0), colors.white),
        ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0), (-1,-1), 9),
        ("ALIGN",        (1,0), (-1,-1), "RIGHT"),
        ("GRID",         (0,0), (-1,-1), 0.3, colors.lightgrey),
        ("TOPPADDING",   (0,0), (-1,-1), 3),
        ("BOTTOMPADDING",(0,0), (-1,-1), 3),
    ]))
    story.append(t_rat)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        f"Certifié conforme par : Cabinet FIDUCIAIRE ABIDJAN — Commissariat aux comptes",
        ParagraphStyle("cert", fontSize=8, textColor=colors.grey, alignment=TA_CENTER)
    ))
    doc.build(story)
    return output_path


if __name__ == "__main__":
    print("Génération des documents de démonstration ...")

    p1 = generate_bulletin_salaire(OUTPUT_DIR / "bulletin_salaire_CLI001234.pdf")
    print(f"  ✅ {p1.name}")

    p2 = generate_bulletin_salaire(
        OUTPUT_DIR / "bulletin_salaire_CLI001235.pdf",
        nom="DIALLO Fatou", client_id="CLI001235",
        salaire_brut=280_000, salaire_net=238_000,
        employeur="ORANGE MONEY CI", poste="Chargée de clientèle",
    )
    print(f"  ✅ {p2.name}")

    p3 = generate_releve_bancaire(OUTPUT_DIR / "releve_bancaire_CLI001234.pdf")
    print(f"  ✅ {p3.name}")

    p4 = generate_bilan_corporate(OUTPUT_DIR / "bilan_CORP000234.pdf")
    print(f"  ✅ {p4.name}")

    p5 = generate_bilan_corporate(
        OUTPUT_DIR / "bilan_CORP000235.pdf",
        entreprise="PALMCI SA",
        client_id="CORP000235",
        exercice="2025",
        ca=1_200_000_000,
        ebit=96_000_000,
        total_actif=1_850_000_000,
        dettes_lt=520_000_000,
        capitaux=780_000_000,
    )
    print(f"  ✅ {p5.name}")

    print(f"\n5 documents générés dans {OUTPUT_DIR}")
