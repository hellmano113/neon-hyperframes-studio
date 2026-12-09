"""Forced alignment via stable-ts + faster-whisper with Chinese/English normalization."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple

from pipeline.models import AlignedWord
from pipeline.tts_voxcpm2 import get_wav_duration

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:['’._%+-][A-Za-z0-9]+)*%?|[\u4e00-\u9fff\u3400-\u4dbf]"
)


def tokenize_mixed_text(text: str) -> List[str]:
    """Split mixed Chinese/English text into CJK characters and English/numeric words."""
    return _TOKEN_RE.findall(text)


def _token_weight(token: str) -> float:
    """Estimate relative spoken weight of a token for proportional sub-splitting."""
    if len(token) == 1 and "\u4e00" <= token <= "\u9fff":
        return 1.0
    return max(1.0, 0.35 * len(token))


def normalize_word_timings(
    raw_words: List[Tuple[str, float, float, Optional[float]]],
    max_duration: Optional[float] = None,
) -> List[AlignedWord]:
    """Normalize raw Whisper/stable-ts tokens into clean CJK-char / English-word timings."""
    normalized: List[AlignedWord] = []
    prev_end = 0.0

    for raw_text, raw_start, raw_end, conf in raw_words:
        cleaned = raw_text.strip()
        if not cleaned:
            continue

        start = max(0.0, float(raw_start))
        end = max(start, float(raw_end))
        if max_duration is not None and max_duration > 0:
            start = min(start, max_duration)
            end = min(end, max_duration)
        if start < prev_end:
            start = prev_end
            if end < start:
                end = start

        subtokens = tokenize_mixed_text(cleaned)
        if not subtokens:
            # Skip standalone punctuation tokens so cue matching operates on spoken units
            continue

        if len(subtokens) == 1:
            s_r = round(start, 3)
            e_r = round(max(start, end), 3)
            normalized.append(
                AlignedWord(
                    word=subtokens[0],
                    start=s_r,
                    end=e_r,
                    confidence=round(float(conf), 4) if conf is not None else None,
                )
            )
            prev_end = e_r
            continue

        weights = [_token_weight(tok) for tok in subtokens]
        total_weight = sum(weights) or float(len(subtokens))
        span = max(0.0, end - start)
        cursor = start

        for idx, (tok, w) in enumerate(zip(subtokens, weights)):
            if idx == len(subtokens) - 1:
                tok_end = end
            else:
                tok_end = cursor + span * (w / total_weight)
            s_r = round(cursor, 3)
            e_r = round(max(cursor, tok_end), 3)
            normalized.append(
                AlignedWord(
                    word=tok,
                    start=s_r,
                    end=e_r,
                    confidence=round(float(conf), 4) if conf is not None else None,
                )
            )
            cursor = tok_end
            prev_end = e_r

    return normalized


def resolve_device_and_compute_type(device: str = "auto") -> Tuple[str, str]:
    """Select CUDA/CPU and T4-safe compute_type ('float16' on CUDA, 'int8' on CPU)."""
    resolved = device
    if resolved == "auto":
        try:
            import torch  # type: ignore

            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            resolved = "cpu"
    compute_type = "float16" if resolved == "cuda" else "int8"
    return resolved, compute_type


def _extract_raw_words(result: Any) -> List[Tuple[str, float, float, Optional[float]]]:
    """Extract (word, start, end, confidence) tuples from a stable-ts result object."""
    raw: List[Tuple[str, float, float, Optional[float]]] = []
    if result is None:
        return raw
    segments = getattr(result, "segments", None)
    if segments is None and isinstance(result, dict):
        segments = result.get("segments", [])
    if not segments:
        return raw

    for seg in segments:
        words = getattr(seg, "words", None)
        if words is None and isinstance(seg, dict):
            words = seg.get("words", [])
        if not words:
            continue
        for w in words:
            if isinstance(w, dict):
                text = str(w.get("word", ""))
                start = float(w.get("start", 0.0))
                end = float(w.get("end", start))
                prob = w.get("probability", w.get("confidence"))
            else:
                text = str(getattr(w, "word", ""))
                start = float(getattr(w, "start", 0.0))
                end = float(getattr(w, "end", start))
                prob = getattr(w, "probability", getattr(w, "confidence", None))
            conf: Optional[float] = None
            if prob is not None:
                conf = max(0.0, min(1.0, float(prob)))
            raw.append((text, start, end, conf))
    return raw


def _mock_align_text(scene_text: str, duration: float) -> List[AlignedWord]:
    """Produce deterministic proportional word/character alignments for --mock runs."""
    tokens = tokenize_mixed_text(scene_text)
    if not tokens:
        return []
    pad = min(0.06, duration * 0.05)
    active_start = pad
    active_end = max(active_start + 0.05, duration - pad)
    active_span = active_end - active_start

    weights = [_token_weight(tok) for tok in tokens]
    total_weight = sum(weights) or float(len(tokens))
    cursor = active_start
    aligned: List[AlignedWord] = []

    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        tok_end = active_end if idx == len(tokens) - 1 else cursor + active_span * (w / total_weight)
        aligned.append(
            AlignedWord(
                word=tok,
                start=round(cursor, 3),
                end=round(max(cursor, tok_end), 3),
                confidence=0.98,
            )
        )
        cursor = tok_end

    return aligned


class StableWhisperAligner:
    """Forced aligner backed by stable-ts + faster-whisper (T4 float16 / CPU int8)."""

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "auto",
        mock: bool = False,
    ) -> None:
        self.model_size = model_size
        self.device_pref = device
        self.mock = mock
        self.device: Optional[str] = None
        self.compute_type: Optional[str] = None
        self._model: Any = None

    @property
    def engine_name(self) -> str:
        return "mock" if self.mock else "stable-ts+faster-whisper"

    def load(self) -> None:
        """Load stable-ts faster-whisper model lazily with T4-safe compute_type."""
        if self.mock or self._model is not None:
            return
        import stable_whisper  # type: ignore

        device, compute_type = resolve_device_and_compute_type(self.device_pref)
        self.device = device
        self.compute_type = compute_type
        self._model = stable_whisper.load_faster_whisper(
            self.model_size,
            device=device,
            compute_type=compute_type,
        )

    def align_scene(
        self,
        audio_path: Path,
        scene_text: str,
        language: str = "zh",
    ) -> List[AlignedWord]:
        """Align known scene_text against audio_path, with transcribe fallback if empty."""
        duration = get_wav_duration(audio_path)
        if self.mock:
            return _mock_align_text(scene_text, duration)

        self.load()
        raw_words: List[Tuple[str, float, float, Optional[float]]] = []

        try:
            align_res = self._model.align(str(audio_path), scene_text, language=language)
            raw_words = _extract_raw_words(align_res)
        except Exception:
            raw_words = []

        normalized = normalize_word_timings(raw_words, max_duration=duration)
        if normalized:
            return normalized

        # Fallback to full transcription with word timestamps when align yields no words
        try:
            trans_res = self._model.transcribe(
                str(audio_path),
                language=language,
                word_timestamps=True,
            )
        except TypeError:
            trans_res = self._model.transcribe(str(audio_path), language=language)

        raw_words = _extract_raw_words(trans_res)
        return normalize_word_timings(raw_words, max_duration=duration)

    def unload(self) -> None:
        """Release Whisper model references and free CUDA VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
