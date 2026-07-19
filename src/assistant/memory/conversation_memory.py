"""
memory/conversation_memory.py — Conversation Memory
=====================================================

Mémoire de session pour l'assistant bancaire.
Permet à l'assistant de comprendre les références au contexte précédent.

Exemple :
  User : "Pourquoi CLI001234 est en Stage 2 ?"
  Ass  : "Le client est en Stage 2 car DPD = 45 jours..."
  User : "Et son RAROC ?"  ← l'assistant sait de quel client on parle
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import List


@dataclass
class Turn:
    """Un échange question/réponse."""
    question:  str
    answer:    str
    route:     str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ConversationMemory:
    """Mémoire de session légère — n derniers échanges.

    Utilisé pour :
      - Résoudre les références pronominales ("ce client", "son RAROC")
      - Fournir le contexte historique au LLM
      - Maintenir la cohérence de la conversation
    """

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.turns:    List[Turn] = []
        self.session_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")

    def add(self, question: str, answer: str, route: str) -> None:
        """Ajoute un échange à la mémoire."""
        self.turns.append(Turn(question=question, answer=answer, route=route))
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)

    def get_history_text(self, n_last: int = 3) -> str:
        """Retourne les n derniers échanges sous forme de texte."""
        turns = self.turns[-n_last:]
        if not turns:
            return ""
        lines = []
        for t in turns:
            lines.append(f"Q: {t.question[:200]}")
            lines.append(f"R: {t.answer[:300]}")
        return "\n".join(lines)

    def get_last_client_id(self) -> str | None:
        """Extrait le dernier client_id mentionné dans la conversation."""
        import re
        patterns = [r'\b(R\d{7})\b', r'\b(C\d{7})\b', r'\b(CLI\d+)\b', r'\b(CORP\w+)\b']
        for turn in reversed(self.turns):
            for text in [turn.question, turn.answer]:
                for pat in patterns:
                    m = re.search(pat, text, re.IGNORECASE)
                    if m:
                        return m.group(1)
        return None

    def get_last_category(self) -> str | None:
        """Retourne la catégorie du dernier échange."""
        if self.turns:
            return self.turns[-1].route
        return None

    def clear(self) -> None:
        """Vide la mémoire de session."""
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)
