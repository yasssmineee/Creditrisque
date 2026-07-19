"""
llm/base.py — LLM Provider Abstraction
========================================

Interface abstraite qui découple le projet de tout fournisseur LLM.
Brancher Claude, Groq/LLaMA, Ollama ou OpenAI sans changer le code appelant.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator


@dataclass
class LLMResponse:
    content:    str
    model:      str
    provider:   str
    tokens_in:  int = 0
    tokens_out: int = 0


class LLMProvider(ABC):
    """Interface commune à tous les fournisseurs LLM."""

    @abstractmethod
    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> LLMResponse:
        """Génère une réponse complète."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Vérifie si le provider est configuré et accessible."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Nom du provider."""
        ...
