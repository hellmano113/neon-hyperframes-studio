#!/usr/bin/env python3
"""Pure-stdlib mock bundle generator for Neon HyperFrames Studio.

Reads a storyboard JSON (default: runs/demo-01/storyboard.json), synthesizes
48kHz 16-bit mono WAV files with speech-cadence envelopes and subtle tone
pulses at cue points, emits timeline.json conforming to
docs/contracts/timeline.schema.json, and self-validates all required fields
and WAV properties.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import struct
import sys
import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 48000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM
MAX_INT16 = 32767

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[\u4e00-\u9fff]|[，。、！？,.!?;；:：]")
PUNCTUATION_SET = set("，。、！？,.!?;；:：")
ASCII_WORD_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def tokenize_narration(text: str) -> list[dict[str, Any]]:
    """Split mixed Chinese/English narration into timing tokens and pauses."""
    tokens: list[dict[str, Any]] = []
    for match in TOKEN_PATTERN.finditer(text):
        surface = match.group(0)
        if surface in PUNCTUATION_SET:
            tokens.append({"surface": surface, "is_pause": True, "duration": 0.11})
        elif ASCII_WORD_PATTERN.match(surface):
            # Scale duration reasonably by character count for English/alphanumeric terms.
            dur = max(0.20, min(0.46, 0.11 + 0.035 * len(surface)))
            tokens.append({"surface": surface, "is_pause": False, "duration": dur})
        else:
            tokens.append({"surface": surface, "is_pause": False, "duration": 0.14})
    return tokens


def build_scene_words_and_duration(
    scene_text: str,
    scene_start: float,
    leading_pad: float = 0.04,
    trailing_pad: float = 0.12,
) -> tuple[list[dict[str, Any]], float]:
    """Generate realistic local/global word timestamps for a scene."""
    tokens = tokenize_narration(scene_text)
    cursor = leading_pad
    words: list[dict[str, Any]] = []

    for idx, tok in enumerate(tokens):
        if tok["is_pause"]:
            cursor += tok["duration"]
            continue
        word_start_local = round(cursor, 3)
        word_end_local = round(cursor + tok["duration"], 3)
        # Slight natural confidence variation in [0.94, 0.99].
        conf = round(0.94 + ((idx * 7) % 6) * 0.01, 2)
        words.append(
            {
                "word": tok["surface"],
                "local_start": word_start_local,
                "local_end": word_end_local,
                "start": round(scene_start + word_start_local, 3),
                "end": round(scene_start + word_end_local, 3),
                "confidence": conf,
            }
        )
        cursor += tok["duration"] + 0.015

    scene_duration = round(cursor + trailing_pad, 3)
    return words, scene_duration


def _normalize_for_match(text: str) -> str:
    """Normalize whitespace and case minimally for token span matching."""
    return re.sub(r"\s+", "", text).lower()


def find_cue_span(
    scene_words: list[dict[str, Any]],
    match_text: str,
    occurrence: int = 1,
) -> tuple[float, float] | None:
    """Find the Nth occurrence of match_text across contiguous aligned tokens."""
    target = _normalize_for_match(match_text)
    if not target or not scene_words:
        return None

    hits: list[tuple[float, float]] = []
    n = len(scene_words)
    i = 0
    while i < n:
        accum = ""
        matched_end_idx = -1
        for j in range(i, n):
            accum += _normalize_for_match(scene_words[j]["word"])
            if accum == target:
                matched_end_idx = j
                break
            if not target.startswith(accum):
                break
        if matched_end_idx != -1:
            hits.append((scene_words[i]["start"], scene_words[matched_end_idx]["end"]))
            i = matched_end_idx + 1
        else:
            i += 1

    if occurrence <= len(hits):
        return hits[occurrence - 1]
    return None


def synthesize_scene_pcm(
    duration_sec: float,
    scene_words: list[dict[str, Any]],
    scene_start: float,
    cue_local_triggers: list[float],
    scene_index: int,
) -> bytes:
    """Synthesize 48kHz 16-bit mono PCM samples with voice cadence + cue pulses."""
    total_samples = max(1, int(round(duration_sec * SAMPLE_RATE)))
    # Base pitch varies subtly per scene for distinct narration cadence.
    base_freq = 138.0 + (scene_index % 4) * 9.0

    # Precompute word intervals in sample indices.
    word_intervals = [
        (
            int(round(w["local_start"] * SAMPLE_RATE)),
            int(round(w["local_end"] * SAMPLE_RATE)),
            idx,
        )
        for idx, w in enumerate(scene_words)
    ]

    cue_sample_points = [int(round(t * SAMPLE_RATE)) for t in cue_local_triggers]
    pulse_len_samples = int(0.085 * SAMPLE_RATE)  # 85ms subtle chime at cue point

    samples = bytearray(total_samples * 2)

    # Active word pointer for O(N) synthesis.
    w_ptr = 0
    num_words = len(word_intervals)

    for n in range(total_samples):
        t = n / SAMPLE_RATE
        while w_ptr < num_words and n > word_intervals[w_ptr][1]:
            w_ptr += 1

        val = 0.0
        if w_ptr < num_words:
            ws, we, w_idx = word_intervals[w_ptr]
            if ws <= n <= we and we > ws:
                prog = (n - ws) / (we - ws)
                # Smooth syllabic envelope (sin^0.75) + gentle pitch contour.
                env = math.sin(math.pi * prog) ** 0.75
                f0 = base_freq * (1.0 + 0.08 * math.sin(2.0 * math.pi * (0.4 * prog + w_idx * 0.17)))
                voice_wave = (
                    0.58 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.27 * math.sin(2.0 * math.pi * (2.0 * f0) * t)
                    + 0.15 * math.sin(2.0 * math.pi * (3.0 * f0) * t)
                )
                val += 0.24 * env * voice_wave

        # Add subtle neon chime pulse at each cue trigger time.
        for cs in cue_sample_points:
            delta = n - cs
            if 0 <= delta < pulse_len_samples:
                p_prog = delta / pulse_len_samples
                p_env = math.sin(math.pi * p_prog) * math.exp(-3.5 * p_prog)
                chime_freq = 880.0
                val += 0.22 * p_env * (
                    0.75 * math.sin(2.0 * math.pi * chime_freq * (delta / SAMPLE_RATE))
                    + 0.25 * math.sin(2.0 * math.pi * (chime_freq * 1.5) * (delta / SAMPLE_RATE))
                )

        clamped = max(-0.98, min(0.98, val))
        int_sample = int(round(clamped * MAX_INT16))
        struct.pack_into("<h", samples, n * 2, int_sample)

    return bytes(samples)


def write_wav(path: Path, pcm_bytes: bytes) -> None:
    """Write 48kHz 16-bit mono PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)


def validate_bundle(bundle_dir: Path, timeline: dict[str, Any]) -> None:
    """Self-validate timeline.json contract fields and WAV audio integrity."""
    required_top = {"job_id", "meta", "scenes", "words", "cue_points"}
    missing_top = required_top - set(timeline.keys())
    if missing_top:
        raise ValueError(f"timeline.json missing top-level keys: {sorted(missing_top)}")

    meta = timeline["meta"]
    required_meta = {
        "title",
        "language",
        "width",
        "height",
        "fps",
        "sample_rate",
        "total_duration",
        "total_frames",
        "audio_file",
        "aligner_engine",
    }
    missing_meta = required_meta - set(meta.keys())
    if missing_meta:
        raise ValueError(f"timeline.meta missing keys: {sorted(missing_meta)}")
    if meta["sample_rate"] != SAMPLE_RATE:
        raise ValueError(f"Expected sample_rate={SAMPLE_RATE}, got {meta['sample_rate']}")
    if meta["aligner_engine"] not in {"stable-ts+faster-whisper", "mock"}:
        raise ValueError(f"Invalid aligner_engine: {meta['aligner_engine']}")

    fps = meta["fps"]
    prev_end = 0.0
    for scene in timeline["scenes"]:
        for key in ("id", "text", "audio_file", "start", "end", "duration", "visual", "words"):
            if key not in scene:
                raise ValueError(f"Scene missing required key '{key}': {scene.get('id')}")
        if scene["start"] < prev_end - 1e-6:
            raise ValueError(f"Scene {scene['id']} overlaps previous scene (start={scene['start']}, prev_end={prev_end})")
        if scene["end"] <= scene["start"]:
            raise ValueError(f"Scene {scene['id']} has invalid end <= start")
        prev_end = scene["end"]

        scene_wav = bundle_dir / scene["audio_file"]
        with wave.open(str(scene_wav), "rb") as wf:
            if wf.getnchannels() != CHANNELS or wf.getsampwidth() != SAMPLE_WIDTH or wf.getframerate() != SAMPLE_RATE:
                raise ValueError(f"Invalid WAV format in {scene_wav}")

    master_wav = bundle_dir / meta["audio_file"]
    with wave.open(str(master_wav), "rb") as wf:
        if wf.getnchannels() != CHANNELS or wf.getsampwidth() != SAMPLE_WIDTH or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(f"Invalid WAV format in {master_wav}")
        actual_dur = round(wf.getnframes() / SAMPLE_RATE, 3)
        if abs(actual_dur - meta["total_duration"]) > 0.01:
            raise ValueError(f"master_voice.wav duration {actual_dur} != meta.total_duration {meta['total_duration']}")

    for cue in timeline["cue_points"]:
        if not cue["matched"]:
            raise ValueError(f"Cue {cue['id']} in scene {cue['scene_id']} failed to match '{cue['match_text']}'")
        expected_trigger = max(0.0, round(cue["word_start"] + cue["lead_ms"] / 1000.0, 3))
        if abs(cue["trigger_time"] - expected_trigger) > 1e-6:
            raise ValueError(
                f"Cue {cue['id']} trigger_time {cue['trigger_time']} != expected {expected_trigger}"
            )
        expected_frame = int(round(expected_trigger * fps))
        if cue["trigger_frame"] != expected_frame:
            raise ValueError(
                f"Cue {cue['id']} trigger_frame {cue['trigger_frame']} != expected {expected_frame}"
            )


def generate_mock_bundle(storyboard_path: Path, bundle_dir: Path | None = None) -> dict[str, Any]:
    """Generate scenes/*.wav, master_voice.wav, and timeline.json from storyboard."""
    with storyboard_path.open("r", encoding="utf-8") as fh:
        storyboard = json.load(fh)

    if bundle_dir is None:
        bundle_dir = storyboard_path.parent / "bundle"
    scenes_dir = bundle_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    meta_in = storyboard["meta"]
    fps = int(meta_in["fps"])
    default_lead_ms = int(meta_in.get("cue_lead_ms", -60))

    timeline_scenes: list[dict[str, Any]] = []
    flat_words: list[dict[str, Any]] = []
    cue_points: list[dict[str, Any]] = []
    master_pcm_chunks: list[bytes] = []

    current_time = 0.0
    total_samples = 0

    for idx, scene in enumerate(storyboard["scenes"]):
        scene_id = scene["id"]
        scene_text = scene["text"]
        pause_after_ms = int(scene.get("pause_after_ms", 250))

        raw_words, scene_duration = build_scene_words_and_duration(scene_text, current_time)
        scene_start = round(current_time, 3)
        scene_end = round(scene_start + scene_duration, 3)

        scene_words_public = [
            {
                "word": w["word"],
                "start": w["start"],
                "end": w["end"],
                "confidence": w["confidence"],
            }
            for w in raw_words
        ]

        for w in raw_words:
            flat_words.append(
                {
                    "scene_id": scene_id,
                    "word": w["word"],
                    "start": w["start"],
                    "end": w["end"],
                }
            )

        cue_local_triggers: list[float] = []
        for cue in scene.get("cues", []):
            lead_ms = int(cue.get("lead_ms", default_lead_ms))
            occurrence = int(cue.get("occurrence", 1))
            span = find_cue_span(raw_words, cue["match_text"], occurrence=occurrence)
            if span is None:
                cue_points.append(
                    {
                        "id": cue["id"],
                        "scene_id": scene_id,
                        "match_text": cue["match_text"],
                        "word_start": None,
                        "word_end": None,
                        "lead_ms": lead_ms,
                        "trigger_time": None,
                        "trigger_frame": None,
                        "action": cue["action"],
                        "target": cue["target"],
                        "matched": False,
                    }
                )
            else:
                w_start, w_end = span
                trigger_time = max(0.0, round(w_start + lead_ms / 1000.0, 3))
                trigger_frame = int(round(trigger_time * fps))
                cue_local_triggers.append(max(0.0, round(trigger_time - scene_start, 3)))
                cue_points.append(
                    {
                        "id": cue["id"],
                        "scene_id": scene_id,
                        "match_text": cue["match_text"],
                        "word_start": w_start,
                        "word_end": w_end,
                        "lead_ms": lead_ms,
                        "trigger_time": trigger_time,
                        "trigger_frame": trigger_frame,
                        "action": cue["action"],
                        "target": cue["target"],
                        "matched": True,
                    }
                )

        scene_pcm = synthesize_scene_pcm(
            duration_sec=scene_duration,
            scene_words=raw_words,
            scene_start=scene_start,
            cue_local_triggers=cue_local_triggers,
            scene_index=idx,
        )
        scene_rel_audio = f"scenes/{scene_id}.wav"
        write_wav(bundle_dir / scene_rel_audio, scene_pcm)

        scene_samples = len(scene_pcm) // 2
        actual_scene_dur = round(scene_samples / SAMPLE_RATE, 3)
        scene_end = round(scene_start + actual_scene_dur, 3)

        timeline_scenes.append(
            {
                "id": scene_id,
                "text": scene_text,
                "audio_file": scene_rel_audio,
                "start": scene_start,
                "end": scene_end,
                "duration": actual_scene_dur,
                "visual": copy.deepcopy(scene["visual"]),
                "words": scene_words_public,
            }
        )

        master_pcm_chunks.append(scene_pcm)
        total_samples += scene_samples

        if pause_after_ms > 0:
            pause_samples = int(round((pause_after_ms / 1000.0) * SAMPLE_RATE))
            master_pcm_chunks.append(b"\x00\x00" * pause_samples)
            total_samples += pause_samples

        current_time = round(total_samples / SAMPLE_RATE, 3)

    master_pcm = b"".join(master_pcm_chunks)
    write_wav(bundle_dir / "master_voice.wav", master_pcm)

    total_duration = round(total_samples / SAMPLE_RATE, 3)
    total_frames = int(round(total_duration * fps))

    timeline = {
        "job_id": storyboard["job_id"],
        "meta": {
            "title": meta_in["title"],
            "language": meta_in["language"],
            "width": int(meta_in["width"]),
            "height": int(meta_in["height"]),
            "fps": fps,
            "sample_rate": SAMPLE_RATE,
            "total_duration": total_duration,
            "total_frames": total_frames,
            "audio_file": "master_voice.wav",
            "aligner_engine": "mock",
        },
        "scenes": timeline_scenes,
        "words": flat_words,
        "cue_points": cue_points,
    }

    timeline_path = bundle_dir / "timeline.json"
    with timeline_path.open("w", encoding="utf-8") as fh:
        json.dump(timeline, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    validate_bundle(bundle_dir, timeline)
    return timeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate mock 48kHz WAV + timeline.json bundle.")
    parser.add_argument(
        "--storyboard",
        type=Path,
        default=Path("runs/demo-01/storyboard.json"),
        help="Path to input storyboard.json (default: runs/demo-01/storyboard.json)",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional output bundle directory (default: <storyboard_dir>/bundle)",
    )
    args = parser.parse_args()

    if not args.storyboard.exists():
        print(f"[ERROR] Storyboard not found: {args.storyboard}", file=sys.stderr)
        return 1

    timeline = generate_mock_bundle(args.storyboard, args.bundle_dir)
    out_dir = args.bundle_dir if args.bundle_dir else args.storyboard.parent / "bundle"
    print(
        f"[OK] Generated mock bundle at {out_dir} | "
        f"scenes={len(timeline['scenes'])} words={len(timeline['words'])} "
        f"cues={len(timeline['cue_points'])} duration={timeline['meta']['total_duration']}s "
        f"frames={timeline['meta']['total_frames']} sample_rate={timeline['meta']['sample_rate']}Hz"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
