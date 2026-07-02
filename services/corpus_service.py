"""Video mapping from ISL CSLRT corpus (xlsx or CSV fallback)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional


class CorpusVideoService:
    """Resolves gloss tokens to sign language video filenames."""

    def __init__(
        self,
        corpus_xlsx: Path,
        corpus_csv: Path,
        videos_dir: Path,
    ) -> None:
        self.corpus_xlsx = Path(corpus_xlsx)
        self.corpus_csv = Path(corpus_csv)
        self.videos_dir = Path(videos_dir)
        self._map: Dict[str, str] = {}
        self._load()

    @staticmethod
    def _normalize_key(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    def _load(self) -> None:
        """Load mappings from xlsx (preferred) or corpus_videos.csv."""
        if self.corpus_xlsx.exists():
            self._load_xlsx()
        elif self.corpus_csv.exists():
            self._load_csv(self.corpus_csv)

    def _load_xlsx(self) -> None:
        """Parse ISL_CSLRT_Corpus_details.xlsx."""
        try:
            import pandas as pd

            df = pd.read_excel(self.corpus_xlsx)
            cols = {c.lower(): c for c in df.columns}

            gloss_col = (
                cols.get("gloss")
                or cols.get("sign")
                or cols.get("word")
                or cols.get("label")
            )
            video_col = (
                cols.get("video")
                or cols.get("filename")
                or cols.get("file")
                or cols.get("video_file")
            )

            if not gloss_col or not video_col:
                for _, row in df.iterrows():
                    values = [str(v).strip() for v in row.values if str(v).strip()]
                    if len(values) >= 2:
                        self._register(values[0], values[1])
                return

            for _, row in df.iterrows():
                gloss = str(row[gloss_col]).strip()
                video = str(row[video_col]).strip()
                if gloss and video and gloss.lower() != "nan":
                    self._register(gloss, video)
        except Exception:
            if self.corpus_csv.exists():
                self._load_csv(self.corpus_csv)

    def _load_csv(self, path: Path) -> None:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                gloss = (
                    row.get("gloss")
                    or row.get("Gloss")
                    or row.get("sign")
                    or row.get("word")
                    or ""
                ).strip()
                video = (
                    row.get("video")
                    or row.get("Video")
                    or row.get("filename")
                    or row.get("file")
                    or ""
                ).strip()
                if gloss and video:
                    self._register(gloss, video)

    def _register(self, gloss: str, video: str) -> None:
        if not video.lower().endswith(".mp4"):
            video = f"{video}.mp4" if "." not in video else video
        self._map[self._normalize_key(gloss)] = video

    def resolve_video(self, gloss_token: str) -> Optional[dict]:
        """Return video info for a gloss token, or None if missing."""
        key = self._normalize_key(gloss_token)
        filename = self._map.get(key)
        if not filename:
            alt = self._normalize_key(gloss_token.replace(" ", ""))
            filename = self._map.get(alt)
        if not filename:
            return None

        path = self.videos_dir / filename
        exists = path.exists()
        return {
            "gloss": gloss_token.upper(),
            "filename": filename,
            "exists": exists,
            "url": f"/static/videos/{filename}" if exists else None,
            "message": None if exists else f"Video '{filename}' not found in static/videos/",
        }

    def resolve_gloss_sequence(self, gloss: str) -> List[dict]:
        """Map full gloss phrase to a single video entry."""
        gloss = gloss.upper().strip()

        # Try full phrase first
        result = self.resolve_video(gloss)
        if result:
            return [result]

        # Try word by word as fallback
        tokens = [t for t in gloss.split() if t.strip()]
        return [self.resolve_video(t) or self._missing_entry(t) for t in tokens]

    @staticmethod
    def _missing_entry(token: str) -> dict:
        return {
            "gloss": token,
            "filename": None,
            "exists": False,
            "url": None,
            "message": f"No video mapping found for sign '{token}'.",
        }