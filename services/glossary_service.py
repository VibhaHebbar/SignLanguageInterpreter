"""ISL glossary lookup from sign_glosses.csv."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List, Optional


class ISLGlossaryService:
    """Maps English sentences/phrases to ISL gloss strings."""

    def __init__(self, glossary_path: Path) -> None:
        self.glossary_path = Path(glossary_path)
        self._entries: List[dict] = []
        self._load()

    def _normalize(self, text: str) -> str:
        """Normalize text for fuzzy matching."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def _load(self) -> None:
        """Load glossary CSV (flexible column names)."""
        if not self.glossary_path.exists():
            return

        with open(self.glossary_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                english = (
                    row.get("english")
                    or row.get("English")
                    or row.get("sentence")
                    or row.get("text")
                    or row.get("phrase")
                    or ""
                ).strip()
                gloss = (
                    row.get("isl_gloss")
                    or row.get("ISL Gloss")
                    or row.get("gloss")
                    or row.get("ISL_Gloss")
                    or ""
                ).strip()
                if english and gloss:
                    self._entries.append(
                        {
                            "english": english,
                            "gloss": gloss,
                            "normalized": self._normalize(english),
                        }
                    )

    def lookup(self, sentence: str) -> Optional[str]:
        """Find ISL gloss for a recognized sentence."""
        if not sentence or not self._entries:
            return None

        norm = self._normalize(sentence)
        for entry in self._entries:
            if entry["normalized"] == norm:
                return entry["gloss"]

        for entry in self._entries:
            if norm in entry["normalized"] or entry["normalized"] in norm:
                return entry["gloss"]

        tokens = set(norm.split())
        best_gloss = None
        best_score = 0
        for entry in self._entries:
            entry_tokens = set(entry["normalized"].split())
            overlap = len(tokens & entry_tokens)
            if overlap > best_score:
                best_score = overlap
                best_gloss = entry["gloss"]

        if best_score >= max(1, len(tokens) // 2):
            return best_gloss
        return None

    def tokenize_gloss(self, gloss: str) -> List[str]:
        """Split gloss into individual sign tokens for video lookup."""
        return [t.strip() for t in gloss.upper().split() if t.strip()]
