"""
document_ai.py — Document AI Engine
=====================================

Pipeline OCR + Classification + Extraction structurée générique.

Chaque champ extrait porte sa provenance complète :
  source_document, extraction_method, confidence, timestamp

Extraction générique : fonctionne pour n'importe quel employeur/format.
"""

from __future__ import annotations
import re
import time
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DOC_BULLETIN_SALAIRE = "BULLETIN_SALAIRE"
DOC_RELEVE_BANCAIRE  = "RELEVE_BANCAIRE"
DOC_BILAN_CORPORATE  = "BILAN_CORPORATE"
DOC_UNKNOWN          = "UNKNOWN"


@dataclass
class ExtractedField:
    """Un champ extrait avec traçabilité complète."""
    name:       str
    value:      float | str | None
    confidence: float
    method:     str       # "regex" | "position" | "llm"
    raw_text:   str = ""
    timestamp:  str = field(default_factory=lambda: __import__("datetime").datetime.now().isoformat())


@dataclass
class DocumentAIResult:
    """Résultat complet du traitement d'un document."""
    document_path:      str
    document_type:      str
    client_id:          str | None
    ocr_text:           str
    ocr_confidence:     float
    classification_confidence: float = 0.0
    fields:             dict[str, ExtractedField] = field(default_factory=dict)
    risk_features:      dict = field(default_factory=dict)
    validation_errors:  list[str] = field(default_factory=list)
    validation_warnings:list[str] = field(default_factory=list)
    is_valid:           bool = False
    processing_ms:      float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class OCREngine:
    """PaddleOCR avec fallback PyMuPDF."""

    def __init__(self):
        self._paddle      = None
        self._initialized = False

    def _init(self) -> None:
        if self._initialized:
            return
        try:
            from paddleocr import PaddleOCR
            self._paddle = PaddleOCR(use_angle_cls=True, lang="fr", show_log=False)
        except Exception as e:
            logger.warning(f"PaddleOCR non disponible : {e}")
            self._paddle = None
        self._initialized = True

    def extract(self, pdf_path: Path) -> tuple[str, float]:
        if not pdf_path.exists():
            raise FileNotFoundError(f"Document non trouvé : {pdf_path}")

        # 1. PyMuPDF — texte natif (PDF non scanné)
        try:
            import fitz
            doc  = fitz.open(str(pdf_path))
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
            if len(text.strip()) > 50:
                return text.strip(), 0.98
        except Exception as e:
            logger.warning(f"PyMuPDF : {e}")

        # 2. PaddleOCR — PDF scanné
        self._init()
        if self._paddle is None:
            return "", 0.0

        try:
            import fitz
            doc = fitz.open(str(pdf_path))
            texts, confs = [], []
            for i, page in enumerate(doc):
                pix  = page.get_pixmap(dpi=200)
                tmp  = pdf_path.parent / f"_ocr_{i}.png"
                pix.save(str(tmp))
                res  = self._paddle.ocr(str(tmp), cls=True)
                tmp.unlink(missing_ok=True)
                if res and res[0]:
                    for line in res[0]:
                        if line and len(line) >= 2:
                            texts.append(line[1][0])
                            confs.append(float(line[1][1]))
            doc.close()
            conf = float(np.mean(confs)) if confs else 0.0
            return "\n".join(texts), conf
        except Exception as e:
            logger.error(f"PaddleOCR : {e}")
            return "", 0.0


class DocumentClassifier:
    """Classification par mots-clés pondérés."""

    KEYWORDS = {
        DOC_BULLETIN_SALAIRE: {
            "high":   ["bulletin de paie", "bulletin de salaire", "net à payer",
                       "salaire net", "salaire brut", "cnps", "igr", "net mensuel"],
            "medium": ["employeur", "matricule", "cotisation", "période de paie",
                       "indemnité", "brut mensuel", "prime"],
        },
        DOC_RELEVE_BANCAIRE: {
            "high":   ["relevé de compte", "solde final", "solde arrêté",
                       "iban", "rib", "débit", "crédit"],
            "medium": ["virement", "prélèvement", "retrait", "trésorerie",
                       "solde précédent", "compte courant"],
        },
        DOC_BILAN_CORPORATE: {
            "high":   ["bilan", "compte de résultat", "chiffre d'affaires",
                       "ebit", "résultat net", "capitaux propres", "total actif"],
            "medium": ["ebitda", "amortissements", "exercice", "commissariat",
                       "fiduciaire", "actif immobilisé"],
        },
    }

    def classify(self, text: str) -> tuple[str, float]:
        tl     = text.lower()
        scores = {}
        for doc_type, kw in self.KEYWORDS.items():
            score = sum(2.0 for k in kw["high"] if k in tl) / len(kw["high"])
            score += sum(1.0 for k in kw["medium"] if k in tl) / len(kw["medium"])
            scores[doc_type] = score / 3.0
        best = max(scores, key=lambda k: scores[k])
        conf = min(scores[best], 1.0)
        return (DOC_UNKNOWN, conf) if conf < 0.08 else (best, conf)


class GenericExtractor:
    """Extraction générique multi-variantes par type de document.

    Indépendant du template : fonctionne pour n'importe quel
    employeur, format ou mise en page.
    """

    PATTERNS = {
        DOC_BULLETIN_SALAIRE: {
            "salaire_net": [
                r"net\s+[àa]\s+payer[^\d\-]*([\d\s,.]+)",
                r"salaire\s+net[^\d\-]*([\d\s,.]+)",
                r"net\s+mensuel[^\d\-]*([\d\s,.]+)",
                r"total\s+net[^\d\-]*([\d\s,.]+)",
                r"montant\s+net[^\d\-]*([\d\s,.]+)",
                r"net\s+pay[ée][^\d\-]*([\d\s,.]+)",
            ],
            "salaire_brut": [
                r"(?:total\s+)?(?:salaire\s+)?brut[^\d\-]*([\d\s,.]+)",
                r"r[ée]mun[ée]ration\s+brute[^\d\-]*([\d\s,.]+)",
                r"traitement\s+brut[^\d\-]*([\d\s,.]+)",
            ],
            "employeur": [
                r"employeur\s*:?\s*([A-ZÀ-Üa-zà-ü][A-ZÀ-Üa-zà-ü\s\-&]{4,60})",
                r"soci[ée]t[ée]\s*:?\s*([A-ZÀ-Üa-zà-ü][A-ZÀ-Üa-zà-ü\s\-&]{4,60})",
            ],
            "periode": [
                r"p[ée]riode\s+(?:de\s+paie)?\s*:?\s*([\w]+ \d{4})",
                r"(janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|"
                r"septembre|octobre|novembre|d[ée]cembre)\s+\d{4}",
            ],
        },
        DOC_RELEVE_BANCAIRE: {
            "solde_final": [
                r"solde\s+(?:final|arr[êe]t[ée]|[àa]\s+nouveau)[^\d\-]*([\-\d\s,.]+)",
                r"nouveau\s+solde[^\d\-]*([\-\d\s,.]+)",
            ],
            "solde_initial": [
                r"solde\s+(?:pr[ée]c[ée]dent|initial|report[ée])[^\d\-]*([\-\d\s,.]+)",
            ],
            "iban": [r"([A-Z]{2}\d{2}[A-Z0-9\s]{10,32})"],
        },
        DOC_BILAN_CORPORATE: {
            "chiffre_affaires": [
                r"chiffre\s+d['']affaires[^\d\-]*([\d\s,.]+)",
                r"(?:total\s+)?(?:produits?\s+)?ca[^\d\-]*([\d\s,.]+)",
            ],
            "ebit": [
                r"ebit\b[^\d\-]*([\d\s,.]+)",
                r"r[ée]sultat\s+d['']exploitation[^\d\-]*([\d\s,.]+)",
            ],
            "resultat_net": [
                r"r[ée]sultat\s+net[^\d\-]*([\d\s,.]+)",
                r"b[ée]n[ée]fice\s+net[^\d\-]*([\d\s,.]+)",
            ],
            "total_actif": [
                r"total\s+(?:du\s+)?(?:actif|bilan)[^\d\-]*([\d\s,.]+)",
            ],
            "capitaux_propres": [
                r"capitaux\s+propres[^\d\-]*([\d\s,.]+)",
                r"fonds\s+propres[^\d\-]*([\d\s,.]+)",
            ],
        },
    }

    NUMERIC_FIELDS = {
        DOC_BULLETIN_SALAIRE: ["salaire_net", "salaire_brut"],
        DOC_RELEVE_BANCAIRE:  ["solde_final", "solde_initial"],
        DOC_BILAN_CORPORATE:  ["chiffre_affaires", "ebit", "resultat_net",
                               "total_actif", "capitaux_propres"],
    }

    @staticmethod
    def _parse_number(s: str) -> float | None:
        s = re.sub(r"[\s\xa0]", "", s).replace(",", ".")
        s = re.sub(r"[^\d.\-]", "", s)
        try:
            v = float(s)
            return v if abs(v) < 1e12 else None
        except ValueError:
            return None

    def extract(self, text: str, doc_type: str) -> dict[str, ExtractedField]:
        fields     = {}
        patterns   = self.PATTERNS.get(doc_type, {})
        numeric    = self.NUMERIC_FIELDS.get(doc_type, [])
        ts         = __import__("datetime").datetime.now().isoformat()

        for field_name, field_patterns in patterns.items():
            is_numeric = field_name in numeric
            for pattern in field_patterns:
                m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
                if m:
                    raw = m.group(1).strip()
                    if is_numeric:
                        val = self._parse_number(raw)
                        if val is None or (field_name != "solde_final" and val < 1_000):
                            continue
                    else:
                        val = raw[:100] if len(raw) > 3 else None
                        if val is None:
                            continue

                    fields[field_name] = ExtractedField(
                        name      = field_name,
                        value     = val,
                        confidence= 0.85,
                        method    = "regex",
                        raw_text  = raw,
                        timestamp = ts,
                    )
                    break
        return fields


class ExtractionValidator:
    """Validation interne au document."""

    REQUIRED = {
        DOC_BULLETIN_SALAIRE: ["salaire_net"],
        DOC_RELEVE_BANCAIRE:  ["solde_final"],
        DOC_BILAN_CORPORATE:  ["chiffre_affaires", "total_actif"],
    }

    RANGES = {
        "salaire_net":       (30_000, 50_000_000),
        "salaire_brut":      (30_000, 60_000_000),
        "solde_final":       (-50_000_000, 1_000_000_000),
        "chiffre_affaires":  (100_000, 1e12),
        "total_actif":       (100_000, 1e12),
    }

    def validate(
        self,
        fields: dict[str, ExtractedField],
        doc_type: str,
    ) -> tuple[list[str], list[str]]:
        errors, warnings = [], []

        for req in self.REQUIRED.get(doc_type, []):
            if req not in fields or fields[req].value is None:
                errors.append(f"Champ obligatoire manquant : {req}")

        for name, f in fields.items():
            if name in self.RANGES and isinstance(f.value, (int, float)):
                lo, hi = self.RANGES[name]
                if not (lo <= f.value <= hi):
                    errors.append(
                        f"{name}={f.value:,.0f} hors plage [{lo:,.0f}, {hi:,.0f}]"
                    )

        if doc_type == DOC_BULLETIN_SALAIRE:
            brut = fields.get("salaire_brut")
            net  = fields.get("salaire_net")
            if brut and net and brut.value and net.value:
                if brut.value < net.value:
                    errors.append(
                        f"Incohérence : brut ({brut.value:,.0f}) < net ({net.value:,.0f})"
                    )
                ratio = net.value / brut.value if brut.value > 0 else 0
                if not (0.50 <= ratio <= 0.99):
                    warnings.append(f"Ratio net/brut inhabituel : {ratio:.2%}")

        return errors, warnings


class FeatureMapper:
    """Mappe les champs extraits vers les features du Feature Store Global."""

    # Mapping explicite : champ document → feature engine + transformation
    MAPPING = {
        DOC_BULLETIN_SALAIRE: {
            "salaire_net":  ("revenu_mensuel_xof", lambda v, _: v),
            "salaire_brut": ("salaire_brut_xof",   lambda v, _: v),
        },
        DOC_RELEVE_BANCAIRE: {
            "solde_final":  ("solde_bancaire_xof", lambda v, _: v),
        },
        DOC_BILAN_CORPORATE: {
            "chiffre_affaires": ("chiffre_affaires_xof", lambda v, _: v),
            "ebit":             ("ebit_xof",              lambda v, _: v),
            "total_actif":      ("total_actif_xof",       lambda v, _: v),
            "capitaux_propres": ("capitaux_propres_xof",  lambda v, _: v),
        },
    }

    def map(
        self,
        fields:   dict[str, ExtractedField],
        doc_type: str,
        existing: dict | None = None,
    ) -> dict:
        """Retourne les features mises à jour avec provenance."""
        features = dict(existing or {})
        mapping  = self.MAPPING.get(doc_type, {})

        for field_name, (feature_name, transform) in mapping.items():
            f = fields.get(field_name)
            if f and f.value is not None:
                try:
                    features[feature_name] = transform(f.value, existing or {})
                except Exception:
                    pass

        # Features dérivées
        if doc_type == DOC_BULLETIN_SALAIRE:
            rev = features.get("revenu_mensuel_xof")
            pay = existing.get("monthly_payment_xof") if existing else None
            if rev and pay and rev > 0:
                features["dti"] = pay / rev

        if doc_type == DOC_BILAN_CORPORATE:
            actif = features.get("total_actif_xof", 0)
            if actif > 0:
                if "ebit_xof" in features:
                    features["ebit_ta"] = features["ebit_xof"] / actif
                if "chiffre_affaires_xof" in features:
                    features["s_ta"] = features["chiffre_affaires_xof"] / actif
                if "capitaux_propres_xof" in features:
                    features["bve_tl"] = features["capitaux_propres_xof"] / actif
            # Z-score Altman
            z = (
                1.2 * features.get("wc_ta", 0.15)
                + 1.4 * features.get("re_ta", 0.08)
                + 3.3 * features.get("ebit_ta", 0.10)
                + 0.6 * features.get("bve_tl", 1.20)
                + features.get("s_ta", 0.70)
            )
            features["z_score"] = z

        return features


class DocumentAIEngine:
    """Engine principal : OCR → Classification → Extraction → Validation → Mapping."""

    def __init__(self):
        self.ocr        = OCREngine()
        self.classifier = DocumentClassifier()
        self.extractor  = GenericExtractor()
        self.validator  = ExtractionValidator()
        self.mapper     = FeatureMapper()

    def process(
        self,
        doc_path:          str | Path,
        client_id:         str | None = None,
        existing_features: dict | None = None,
    ) -> DocumentAIResult:
        t0       = time.time()
        doc_path = Path(doc_path)
        result   = DocumentAIResult(
            document_path  = str(doc_path),
            document_type  = DOC_UNKNOWN,
            client_id      = client_id,
            ocr_text       = "",
            ocr_confidence = 0.0,
        )

        try:
            # 1. OCR
            text, conf = self.ocr.extract(doc_path)
            result.ocr_text       = text
            result.ocr_confidence = conf

            if not text.strip():
                result.validation_errors.append("OCR : aucun texte extrait")
                return result

            # 2. Classification
            doc_type, class_conf = self.classifier.classify(text)
            result.document_type             = doc_type
            result.classification_confidence = class_conf

            if doc_type == DOC_UNKNOWN:
                result.validation_errors.append(
                    f"Type de document non reconnu (conf={class_conf:.2f})"
                )
                return result

            # 3. Extraction structurée
            fields        = self.extractor.extract(text, doc_type)
            result.fields = fields

            # 4. Validation interne
            errors, warnings             = self.validator.validate(fields, doc_type)
            result.validation_errors     = errors
            result.validation_warnings   = warnings

            # 5. Mapping vers features
            result.risk_features = self.mapper.map(fields, doc_type, existing_features)
            result.is_valid      = len(errors) == 0

        except Exception as e:
            result.validation_errors.append(f"Erreur : {e}")
            logger.error(f"DocumentAIEngine : {e}", exc_info=True)

        result.processing_ms = (time.time() - t0) * 1000
        return result
