"""
llm/api_provider.py — Implémentations LLM (Groq + Anthropic)
==============================================================

GroqProvider  : utilise l'implémentation existante du projet RAG
AnthropicProvider : Claude via API (fallback ou production)
MockProvider  : pour les tests sans API key
"""
from __future__ import annotations
import os
from pathlib import Path
from .base import LLMProvider, LLMResponse

# Charger le .env du projet (racine credit_risk_v2/)
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    load_dotenv(_env_path)
except ImportError:
    pass  # python-dotenv non installé — variables déjà dans l'environnement


class GroqProvider(LLMProvider):
    """Provider Groq/LLaMA — adapté depuis le projet RAG existant."""

    def __init__(self, model: str = None, temperature: float = None):
        # Lire depuis .env si non fourni explicitement
        self.model       = model       or os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
        self.temperature = temperature or float(os.getenv("LLM_TEMPERATURE", "0.2"))
        self._client     = None
        self._init()

    def _init(self) -> None:
        try:
            from groq import Client
            api_key = os.getenv("GROQ_API_KEY")
            if api_key:
                self._client = Client(api_key=api_key)
        except Exception:
            self._client = None

    def is_available(self) -> bool:
        return self._client is not None

    @property
    def name(self) -> str:
        return f"groq/{self.model}"

    def generate(self, prompt: str, system: str = "", temperature: float = None) -> LLMResponse:
        if not self._client:
            return LLMResponse("Provider Groq non configuré (GROQ_API_KEY manquante).",
                                self.model, "groq")
        try:
            t = temperature if temperature is not None else self.temperature
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=t
            )
            content = resp.choices[0].message.content.strip()
            return LLMResponse(
                content    = content,
                model      = self.model,
                provider   = "groq",
                tokens_in  = resp.usage.prompt_tokens,
                tokens_out = resp.usage.completion_tokens,
            )
        except Exception as e:
            return LLMResponse(f"Erreur Groq : {e}", self.model, "groq")


class AnthropicProvider(LLMProvider):
    """Provider Anthropic Claude via API."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model   = model
        self._client = None
        self._init()

    def _init(self) -> None:
        try:
            import anthropic
            self._client = anthropic.Anthropic()
        except Exception:
            self._client = None

    def is_available(self) -> bool:
        return self._client is not None

    @property
    def name(self) -> str:
        return f"anthropic/{self.model}"

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> LLMResponse:
        if not self._client:
            return LLMResponse("Provider Anthropic non configuré.", self.model, "anthropic")
        try:
            kwargs = {"model": self.model, "max_tokens": 1024,
                      "messages": [{"role": "user", "content": prompt}]}
            if system:
                kwargs["system"] = system
            resp    = self._client.messages.create(**kwargs)
            content = resp.content[0].text
            return LLMResponse(content=content, model=self.model, provider="anthropic",
                               tokens_in=resp.usage.input_tokens,
                               tokens_out=resp.usage.output_tokens)
        except Exception as e:
            return LLMResponse(f"Erreur Anthropic : {e}", self.model, "anthropic")


class MockProvider(LLMProvider):
    """Provider mock pour les tests sans API key."""

    @property
    def name(self) -> str: return "mock"

    def is_available(self) -> bool: return True

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> LLMResponse:
        # Réponse déterministe basée sur des mots-clés
        p = prompt.lower()
        if "stage 2" in p or "sicr" in p:
            content = ("Selon IFRS 9 §5.5.3, le Stage 2 s'applique lorsqu'il y a eu "
                       "une augmentation significative du risque de crédit (SICR) depuis "
                       "la comptabilisation initiale. Les critères incluent : DPD ≥ 30 jours, "
                       "dégradation du rating interne, ou indicateurs macro défavorables. "
                       "[Source: IFRS9_synthese.md §5.5.3]")
        elif "ecl" in p or "provision" in p:
            content = ("L'ECL (Expected Credit Loss) total du portefeuille est de 2.332 Mds XOF "
                       "avec un coverage ratio de 2.62%. Stage 1: 17.1% des comptes, "
                       "Stage 2: 82.9% des comptes. [Source: ifrs9_ecl_results.parquet]")
        elif "raroc" in p:
            content = ("Le RAROC global du portefeuille est de -8.81%, inférieur au hurdle rate "
                       "de 13% (Retail) et 15% (Corporate). Le segment Corporate présente un "
                       "RAROC de -33.58% en raison d'un sous-pricing. [Source: profitability_results.parquet]")
        elif "reject" in p or "rejet" in p or "refus" in p:
            content = ("La décision de rejet s'explique par : PD élevée (>15%), RAROC négatif, "
                       "et Stage IFRS 9 défavorable. Les principaux facteurs SHAP sont : "
                       "dpd_worst_state (+0.32), pct_months_late (+0.18). [Source: DecisionEngine Phase 8]")
        else:
            content = ("Je suis l'assistant bancaire UEMOA. Je peux répondre à vos questions "
                       "sur IFRS 9, BCEAO, le portefeuille de crédit, les décisions crédit, "
                       "et l'explication des modèles de risque.")
        return LLMResponse(content=content, model="mock", provider="mock")


def get_best_provider() -> LLMProvider:
    """Retourne le meilleur provider disponible."""
    for ProviderClass in [GroqProvider, AnthropicProvider, MockProvider]:
        try:
            p = ProviderClass()
            if p.is_available():
                return p
        except Exception:
            continue
    return MockProvider()
