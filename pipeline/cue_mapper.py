"""Map storyboard cues onto aligned words and build canonical timeline.json."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline.models import (
    DEFAULT_CUE_LEAD_MS,
    SAMPLE_RATE,
    AlignedWord,
    CuePoint,
    FlatWord,
    Storyboard,
    StoryboardCue,
    Timeline,
    TimelineMeta,
    TimelineScene,
)

_NORM_STRIP_RE = re.compile(r"[^\w\u4e00-\u9fff\u3400-\u4dbf%]+", re.UNICODE)


def _normalize_match_text(text: str) -> str:
    """Normalize text for substring cue matching (lowercase, strip whitespace/punctuation)."""
    cleaned = _NORM_STRIP_RE.sub("", text).replace("_", "")
    return cleaned.lower()


def _is_pure_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


def match_cue_in_words(
    words: Sequence[AlignedWord],
    match_text: str,
    occurrence: int = 1,
) -> Optional[Tuple[float, float]]:
    """Find the N-th (1-indexed) occurrence of match_text across aligned words.

    Supports single words, multi-word English phrases, and multi-character Chinese
    substrings spanning adjacent tokens (as well as substrings within a token).
    Returns (word_start, word_end) or None if not found.
    """
    if occurrence < 1 or not words:
        return None

    needle = _normalize_match_text(match_text)
    if not needle:
        return None

    stream_parts: List[str] = []
    char_to_token: List[int] = []
    token_boundaries: List[Tuple[int, int]] = []
    cursor = 0

    for tok_idx, w in enumerate(words):
        norm_tok = _normalize_match_text(w.word)
        if not norm_tok:
            token_boundaries.append((cursor, cursor))
            continue
        start_pos = cursor
        stream_parts.append(norm_tok)
        char_to_token.extend([tok_idx] * len(norm_tok))
        cursor += len(norm_tok)
        token_boundaries.append((start_pos, cursor))

    stream = "".join(stream_parts)
    if not stream or needle not in stream:
        return None

    token_starts = {s for s, e in token_boundaries if e > s}
    token_ends = {e for s, e in token_boundaries if e > s}

    all_spans: List[Tuple[int, int]] = []
    search_from = 0
    while True:
        pos = stream.find(needle, search_from)
        if pos == -1:
            break
        end_pos = pos + len(needle)
        all_spans.append((pos, end_pos))
        search_from = end_pos

    if not all_spans:
        return None

    # For pure-ASCII cues (e.g. "frame"), prefer exact token-boundary matches first
    # so "frame" does not accidentally match inside "HyperFrames" when a standalone
    # "frame" token exists.
    chosen_spans = all_spans
    if _is_pure_ascii(needle):
        boundary_spans = [
            (s, e) for (s, e) in all_spans if s in token_starts and e in token_ends
        ]
        if boundary_spans:
            chosen_spans = boundary_spans

    if len(chosen_spans) < occurrence:
        return None

    match_start_char, match_end_char = chosen_spans[occurrence - 1]
    start_tok_idx = char_to_token[match_start_char]
    end_tok_idx = char_to_token[match_end_char - 1]
    return float(words[start_tok_idx].start), float(words[end_tok_idx].end)


def map_cue_to_point(
    cue: StoryboardCue,
    scene_id: str,
    scene_words: Sequence[AlignedWord],
    fps: int,
    default_lead_ms: int = DEFAULT_CUE_LEAD_MS,
) -> CuePoint:
    """Map a single StoryboardCue to a CuePoint using scene_words (in global time)."""
    lead_ms = int(cue.lead_ms) if cue.lead_ms is not None else int(default_lead_ms)
    matched_span = match_cue_in_words(
        scene_words,
        match_text=cue.match_text,
        occurrence=cue.occurrence,
    )
    if matched_span is None:
        return CuePoint(
            id=cue.id,
            scene_id=scene_id,
            match_text=cue.match_text,
            word_start=None,
            word_end=None,
            lead_ms=lead_ms,
            trigger_time=None,
            trigger_frame=None,
            action=cue.action,
            target=cue.target,
            matched=False,
        )

    word_start = round(matched_span[0], 3)
    word_end = round(max(word_start, matched_span[1]), 3)
    trigger_time = max(0.0, round(word_start + lead_ms / 1000.0, 3))
    trigger_frame = int(round(trigger_time * fps))
    return CuePoint(
        id=cue.id,
        scene_id=scene_id,
        match_text=cue.match_text,
        word_start=word_start,
        word_end=word_end,
        lead_ms=lead_ms,
        trigger_time=trigger_time,
        trigger_frame=trigger_frame,
        action=cue.action,
        target=cue.target,
        matched=True,
    )


def build_timeline(
    storyboard: Storyboard,
    scene_spans: Sequence[Tuple[float, float, float]],
    scene_local_words: Dict[str, List[AlignedWord]],
    total_duration: float,
    aligner_engine: str,
    sample_rate: int = SAMPLE_RATE,
    audio_file: str = "master_voice.wav",
) -> Timeline:
    """Assemble the canonical Timeline from scene spans, aligned words, and cues."""
    if len(scene_spans) != len(storyboard.scenes):
        raise ValueError(
            f"scene_spans length ({len(scene_spans)}) != storyboard.scenes ({len(storyboard.scenes)})"
        )

    fps = storyboard.meta.fps
    default_lead = storyboard.meta.cue_lead_ms
    timeline_scenes: List[TimelineScene] = []
    flat_words: List[FlatWord] = []
    cue_points: List[CuePoint] = []

    for scene, (start_sec, end_sec, dur_sec) in zip(storyboard.scenes, scene_spans):
        local_words = scene_local_words.get(scene.id, [])
        global_words: List[AlignedWord] = []
        for w in local_words:
            g_start = round(start_sec + float(w.start), 3)
            g_end = round(max(g_start, start_sec + float(w.end)), 3)
            gw = AlignedWord(
                word=w.word,
                start=g_start,
                end=g_end,
                confidence=w.confidence,
            )
            global_words.append(gw)
            flat_words.append(
                FlatWord(
                    scene_id=scene.id,
                    word=gw.word,
                    start=gw.start,
                    end=gw.end,
                    confidence=gw.confidence,
                )
            )

        timeline_scenes.append(
            TimelineScene(
                id=scene.id,
                text=scene.text,
                audio_file=f"scenes/{scene.id}.wav",
                start=round(start_sec, 3),
                end=round(end_sec, 3),
                duration=round(dur_sec, 3),
                visual=scene.visual.to_dict(),
                words=global_words,
            )
        )

        for cue in scene.cues:
            cue_points.append(
                map_cue_to_point(
                    cue=cue,
                    scene_id=scene.id,
                    scene_words=global_words,
                    fps=fps,
                    default_lead_ms=default_lead,
                )
            )

    safe_total_dur = max(0.001, round(float(total_duration), 3))
    total_frames = max(1, int(round(safe_total_dur * fps)))

    meta = TimelineMeta(
        title=storyboard.meta.title,
        language=storyboard.meta.language,
        width=storyboard.meta.width,
        height=storyboard.meta.height,
        fps=fps,
        sample_rate=sample_rate,
        total_duration=safe_total_dur,
        total_frames=total_frames,
        audio_file=audio_file,
        aligner_engine=aligner_engine,
    )

    return Timeline(
        job_id=storyboard.job_id,
        meta=meta,
        scenes=timeline_scenes,
        words=flat_words,
        cue_points=cue_points,
    )
