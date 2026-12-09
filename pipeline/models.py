"""Typed dataclasses and schema validation helpers for storyboard & timeline contracts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

SAMPLE_RATE = 48000
DEFAULT_CUE_LEAD_MS = -60

VALID_VOICE_MODES = ("voice_design", "voice_clone")
VALID_TEMPLATES = ("hook", "stat_card", "feature_list", "cta")
VALID_ACTIONS = (
    "pop_headline",
    "highlight_stat",
    "reveal_item",
    "pulse_glow",
    "shake_emphasis",
)
VALID_ALIGNER_ENGINES = ("stable-ts+faster-whisper", "mock")

JOB_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
HEX_COLOR_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")
TARGET_PATTERN = re.compile(r"^(headline|subheadline|badge|stage|item-[0-9]+)$")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONTRACTS_DIR = _REPO_ROOT / "docs" / "contracts"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_keys(obj: Dict[str, Any], required: tuple[str, ...], ctx: str) -> None:
    for key in required:
        if key not in obj:
            raise ValueError(f"{ctx}: missing required field '{key}'")


def _reject_unknown_keys(obj: Dict[str, Any], allowed: set[str], ctx: str) -> None:
    extra = set(obj.keys()) - allowed
    if extra:
        raise ValueError(f"{ctx}: unexpected fields {sorted(extra)}")


def _validate_visual_dict(visual: Any, ctx: str) -> None:
    if not isinstance(visual, dict):
        raise ValueError(f"{ctx}: visual must be an object")
    _require_keys(visual, ("template", "headline", "subheadline", "accent_color"), ctx)
    if visual["template"] not in VALID_TEMPLATES:
        raise ValueError(
            f"{ctx}.template: must be one of {VALID_TEMPLATES}, got {visual['template']!r}"
        )
    if not isinstance(visual["headline"], str):
        raise ValueError(f"{ctx}.headline: must be a string")
    if not isinstance(visual["subheadline"], str):
        raise ValueError(f"{ctx}.subheadline: must be a string")
    if not isinstance(visual["accent_color"], str) or not HEX_COLOR_PATTERN.match(
        visual["accent_color"]
    ):
        raise ValueError(
            f"{ctx}.accent_color: must match #RRGGBB, got {visual['accent_color']!r}"
        )
    if "items" in visual:
        items = visual["items"]
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError(f"{ctx}.items: must be a list of strings")


def _maybe_validate_jsonschema(data: Dict[str, Any], schema_name: str) -> None:
    schema_path = _CONTRACTS_DIR / schema_name
    if not schema_path.is_file():
        return
    try:
        import jsonschema  # type: ignore
    except ImportError:
        return
    with schema_path.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)
    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ValueError(f"{schema_name} validation error: {exc.message}") from exc


@dataclass
class StoryboardMeta:
    title: str
    language: str
    width: int
    height: int
    fps: int
    cue_lead_ms: int = DEFAULT_CUE_LEAD_MS


@dataclass
class VoiceConfig:
    mode: str
    prompt: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None


@dataclass
class SceneVisual:
    template: str
    headline: str
    subheadline: str
    accent_color: str
    items: Optional[List[str]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "template": self.template,
            "headline": self.headline,
            "subheadline": self.subheadline,
            "accent_color": self.accent_color,
        }
        if self.items is not None:
            out["items"] = list(self.items)
        for key, value in self.extra.items():
            if key not in out:
                out[key] = value
        return out


@dataclass
class StoryboardCue:
    id: str
    match_text: str
    occurrence: int
    action: str
    target: str
    lead_ms: int = DEFAULT_CUE_LEAD_MS


@dataclass
class StoryboardScene:
    id: str
    text: str
    pause_after_ms: int
    visual: SceneVisual
    cues: List[StoryboardCue] = field(default_factory=list)


@dataclass
class Storyboard:
    job_id: str
    meta: StoryboardMeta
    voice: VoiceConfig
    scenes: List[StoryboardScene]


@dataclass
class AlignedWord:
    word: str
    start: float
    end: float
    confidence: Optional[float] = None

    def to_scene_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "word": self.word,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
        }
        if self.confidence is not None:
            out["confidence"] = round(float(self.confidence), 4)
        return out


@dataclass
class TimelineMeta:
    title: str
    language: str
    width: int
    height: int
    fps: int
    sample_rate: int
    total_duration: float
    total_frames: int
    audio_file: str
    aligner_engine: str


@dataclass
class TimelineScene:
    id: str
    text: str
    audio_file: str
    start: float
    end: float
    duration: float
    visual: Dict[str, Any]
    words: List[AlignedWord] = field(default_factory=list)


@dataclass
class FlatWord:
    scene_id: str
    word: str
    start: float
    end: float
    confidence: Optional[float] = None


@dataclass
class CuePoint:
    id: str
    scene_id: str
    match_text: str
    word_start: Optional[float]
    word_end: Optional[float]
    lead_ms: int
    trigger_time: Optional[float]
    trigger_frame: Optional[int]
    action: str
    target: str
    matched: bool


@dataclass
class Timeline:
    job_id: str
    meta: TimelineMeta
    scenes: List[TimelineScene]
    words: List[FlatWord]
    cue_points: List[CuePoint]


def validate_storyboard_dict(data: Any) -> None:
    """Validate a raw storyboard dict against the frozen storyboard.schema.json contract."""
    if not isinstance(data, dict):
        raise ValueError("storyboard must be a JSON object")
    _require_keys(data, ("job_id", "meta", "voice", "scenes"), "storyboard")
    _reject_unknown_keys(data, {"job_id", "meta", "voice", "scenes"}, "storyboard")

    job_id = data["job_id"]
    if not isinstance(job_id, str) or not job_id or not JOB_ID_PATTERN.match(job_id):
        raise ValueError(f"storyboard.job_id: invalid job_id {job_id!r}")

    meta = data["meta"]
    if not isinstance(meta, dict):
        raise ValueError("storyboard.meta must be an object")
    _require_keys(
        meta, ("title", "language", "width", "height", "fps", "cue_lead_ms"), "storyboard.meta"
    )
    _reject_unknown_keys(
        meta, {"title", "language", "width", "height", "fps", "cue_lead_ms"}, "storyboard.meta"
    )
    if not isinstance(meta["title"], str) or len(meta["title"]) < 1:
        raise ValueError("storyboard.meta.title must be a non-empty string")
    if not isinstance(meta["language"], str) or len(meta["language"]) < 2:
        raise ValueError("storyboard.meta.language must have length >= 2")
    for dim in ("width", "height", "fps"):
        if not _is_int(meta[dim]) or meta[dim] < 1:
            raise ValueError(f"storyboard.meta.{dim} must be an integer >= 1")
    if not _is_int(meta["cue_lead_ms"]):
        raise ValueError("storyboard.meta.cue_lead_ms must be an integer")

    voice = data["voice"]
    if not isinstance(voice, dict):
        raise ValueError("storyboard.voice must be an object")
    _require_keys(voice, ("mode", "prompt", "ref_audio", "ref_text"), "storyboard.voice")
    _reject_unknown_keys(voice, {"mode", "prompt", "ref_audio", "ref_text"}, "storyboard.voice")
    if voice["mode"] not in VALID_VOICE_MODES:
        raise ValueError(f"storyboard.voice.mode must be one of {VALID_VOICE_MODES}")
    for opt_field in ("prompt", "ref_audio", "ref_text"):
        val = voice[opt_field]
        if val is not None and not isinstance(val, str):
            raise ValueError(f"storyboard.voice.{opt_field} must be string or null")

    scenes = data["scenes"]
    if not isinstance(scenes, list) or len(scenes) < 1:
        raise ValueError("storyboard.scenes must be a non-empty list")

    for idx, scene in enumerate(scenes):
        ctx = f"storyboard.scenes[{idx}]"
        if not isinstance(scene, dict):
            raise ValueError(f"{ctx} must be an object")
        _require_keys(scene, ("id", "text", "pause_after_ms", "visual", "cues"), ctx)
        _reject_unknown_keys(scene, {"id", "text", "pause_after_ms", "visual", "cues"}, ctx)
        if not isinstance(scene["id"], str) or not scene["id"]:
            raise ValueError(f"{ctx}.id must be a non-empty string")
        if not isinstance(scene["text"], str) or not scene["text"]:
            raise ValueError(f"{ctx}.text must be a non-empty string")
        if not _is_int(scene["pause_after_ms"]) or scene["pause_after_ms"] < 0:
            raise ValueError(f"{ctx}.pause_after_ms must be an integer >= 0")
        _validate_visual_dict(scene["visual"], f"{ctx}.visual")
        cues = scene["cues"]
        if not isinstance(cues, list):
            raise ValueError(f"{ctx}.cues must be a list")
        for c_idx, cue in enumerate(cues):
            c_ctx = f"{ctx}.cues[{c_idx}]"
            if not isinstance(cue, dict):
                raise ValueError(f"{c_ctx} must be an object")
            _require_keys(
                cue, ("id", "match_text", "occurrence", "action", "target", "lead_ms"), c_ctx
            )
            _reject_unknown_keys(
                cue, {"id", "match_text", "occurrence", "action", "target", "lead_ms"}, c_ctx
            )
            if not isinstance(cue["id"], str) or not cue["id"]:
                raise ValueError(f"{c_ctx}.id must be a non-empty string")
            if not isinstance(cue["match_text"], str) or not cue["match_text"]:
                raise ValueError(f"{c_ctx}.match_text must be a non-empty string")
            if not _is_int(cue["occurrence"]) or cue["occurrence"] < 1:
                raise ValueError(f"{c_ctx}.occurrence must be an integer >= 1")
            if cue["action"] not in VALID_ACTIONS:
                raise ValueError(f"{c_ctx}.action must be one of {VALID_ACTIONS}")
            if not isinstance(cue["target"], str) or not TARGET_PATTERN.match(cue["target"]):
                raise ValueError(f"{c_ctx}.target has invalid value {cue['target']!r}")
            if not _is_int(cue["lead_ms"]):
                raise ValueError(f"{c_ctx}.lead_ms must be an integer")

    _maybe_validate_jsonschema(data, "storyboard.schema.json")


def parse_storyboard(data: Dict[str, Any]) -> Storyboard:
    """Validate and parse a storyboard dictionary into typed dataclasses."""
    validate_storyboard_dict(data)
    meta_d = data["meta"]
    voice_d = data["voice"]
    meta = StoryboardMeta(
        title=meta_d["title"],
        language=meta_d["language"],
        width=meta_d["width"],
        height=meta_d["height"],
        fps=meta_d["fps"],
        cue_lead_ms=meta_d["cue_lead_ms"],
    )
    voice = VoiceConfig(
        mode=voice_d["mode"],
        prompt=voice_d["prompt"],
        ref_audio=voice_d["ref_audio"],
        ref_text=voice_d["ref_text"],
    )
    scenes: List[StoryboardScene] = []
    for scene_d in data["scenes"]:
        vis_d = scene_d["visual"]
        extra_vis = {
            k: v
            for k, v in vis_d.items()
            if k not in {"template", "headline", "subheadline", "accent_color", "items"}
        }
        visual = SceneVisual(
            template=vis_d["template"],
            headline=vis_d["headline"],
            subheadline=vis_d["subheadline"],
            accent_color=vis_d["accent_color"],
            items=list(vis_d["items"]) if "items" in vis_d else None,
            extra=extra_vis,
        )
        cues = [
            StoryboardCue(
                id=c["id"],
                match_text=c["match_text"],
                occurrence=c["occurrence"],
                action=c["action"],
                target=c["target"],
                lead_ms=c["lead_ms"],
            )
            for c in scene_d["cues"]
        ]
        scenes.append(
            StoryboardScene(
                id=scene_d["id"],
                text=scene_d["text"],
                pause_after_ms=scene_d["pause_after_ms"],
                visual=visual,
                cues=cues,
            )
        )
    return Storyboard(job_id=data["job_id"], meta=meta, voice=voice, scenes=scenes)


def load_storyboard(path: Union[str, Path]) -> Storyboard:
    """Load and validate a storyboard.json file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return parse_storyboard(data)


def validate_timeline_dict(data: Any) -> None:
    """Validate a raw timeline dict against the frozen timeline.schema.json contract."""
    if not isinstance(data, dict):
        raise ValueError("timeline must be a JSON object")
    _require_keys(data, ("job_id", "meta", "scenes", "words", "cue_points"), "timeline")
    _reject_unknown_keys(data, {"job_id", "meta", "scenes", "words", "cue_points"}, "timeline")

    job_id = data["job_id"]
    if not isinstance(job_id, str) or not job_id or not JOB_ID_PATTERN.match(job_id):
        raise ValueError(f"timeline.job_id: invalid job_id {job_id!r}")

    meta = data["meta"]
    if not isinstance(meta, dict):
        raise ValueError("timeline.meta must be an object")
    meta_keys = (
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
    )
    _require_keys(meta, meta_keys, "timeline.meta")
    _reject_unknown_keys(meta, set(meta_keys), "timeline.meta")
    if not isinstance(meta["title"], str) or not meta["title"]:
        raise ValueError("timeline.meta.title must be a non-empty string")
    if not isinstance(meta["language"], str) or len(meta["language"]) < 2:
        raise ValueError("timeline.meta.language must have length >= 2")
    for k in ("width", "height", "fps", "total_frames"):
        if not _is_int(meta[k]) or meta[k] < 1:
            raise ValueError(f"timeline.meta.{k} must be an integer >= 1")
    if not _is_int(meta["sample_rate"]) or meta["sample_rate"] != SAMPLE_RATE:
        raise ValueError(f"timeline.meta.sample_rate must be {SAMPLE_RATE}")
    if not _is_num(meta["total_duration"]) or meta["total_duration"] <= 0:
        raise ValueError("timeline.meta.total_duration must be > 0")
    if not isinstance(meta["audio_file"], str) or not meta["audio_file"]:
        raise ValueError("timeline.meta.audio_file must be a non-empty string")
    if meta["aligner_engine"] not in VALID_ALIGNER_ENGINES:
        raise ValueError(f"timeline.meta.aligner_engine must be one of {VALID_ALIGNER_ENGINES}")

    scenes = data["scenes"]
    if not isinstance(scenes, list) or len(scenes) < 1:
        raise ValueError("timeline.scenes must be a non-empty list")
    for idx, scene in enumerate(scenes):
        ctx = f"timeline.scenes[{idx}]"
        if not isinstance(scene, dict):
            raise ValueError(f"{ctx} must be an object")
        s_keys = ("id", "text", "audio_file", "start", "end", "duration", "visual", "words")
        _require_keys(scene, s_keys, ctx)
        _reject_unknown_keys(scene, set(s_keys), ctx)
        for sk in ("id", "text", "audio_file"):
            if not isinstance(scene[sk], str) or not scene[sk]:
                raise ValueError(f"{ctx}.{sk} must be a non-empty string")
        for nk in ("start", "end"):
            if not _is_num(scene[nk]) or scene[nk] < 0:
                raise ValueError(f"{ctx}.{nk} must be >= 0")
        if not _is_num(scene["duration"]) or scene["duration"] <= 0:
            raise ValueError(f"{ctx}.duration must be > 0")
        _validate_visual_dict(scene["visual"], f"{ctx}.visual")
        if not isinstance(scene["words"], list):
            raise ValueError(f"{ctx}.words must be a list")
        for w_idx, w in enumerate(scene["words"]):
            w_ctx = f"{ctx}.words[{w_idx}]"
            if not isinstance(w, dict):
                raise ValueError(f"{w_ctx} must be an object")
            _require_keys(w, ("word", "start", "end"), w_ctx)
            _reject_unknown_keys(w, {"word", "start", "end", "confidence"}, w_ctx)
            if not isinstance(w["word"], str) or not w["word"]:
                raise ValueError(f"{w_ctx}.word must be a non-empty string")
            if not _is_num(w["start"]) or w["start"] < 0 or not _is_num(w["end"]) or w["end"] < 0:
                raise ValueError(f"{w_ctx} start/end must be >= 0")
            if "confidence" in w and (not _is_num(w["confidence"]) or not (0 <= w["confidence"] <= 1)):
                raise ValueError(f"{w_ctx}.confidence must be in [0, 1]")

    if not isinstance(data["words"], list):
        raise ValueError("timeline.words must be a list")
    for idx, fw in enumerate(data["words"]):
        ctx = f"timeline.words[{idx}]"
        if not isinstance(fw, dict):
            raise ValueError(f"{ctx} must be an object")
        _require_keys(fw, ("scene_id", "word", "start", "end"), ctx)
        _reject_unknown_keys(fw, {"scene_id", "word", "start", "end", "confidence"}, ctx)
        if not isinstance(fw["scene_id"], str) or not fw["scene_id"]:
            raise ValueError(f"{ctx}.scene_id must be a non-empty string")
        if not isinstance(fw["word"], str) or not fw["word"]:
            raise ValueError(f"{ctx}.word must be a non-empty string")
        if not _is_num(fw["start"]) or fw["start"] < 0 or not _is_num(fw["end"]) or fw["end"] < 0:
            raise ValueError(f"{ctx} start/end must be >= 0")
        if "confidence" in fw and (
            not _is_num(fw["confidence"]) or not (0 <= fw["confidence"] <= 1)
        ):
            raise ValueError(f"{ctx}.confidence must be in [0, 1]")

    if not isinstance(data["cue_points"], list):
        raise ValueError("timeline.cue_points must be a list")
    cp_keys = (
        "id",
        "scene_id",
        "match_text",
        "word_start",
        "word_end",
        "lead_ms",
        "trigger_time",
        "trigger_frame",
        "action",
        "target",
        "matched",
    )
    for idx, cp in enumerate(data["cue_points"]):
        ctx = f"timeline.cue_points[{idx}]"
        if not isinstance(cp, dict):
            raise ValueError(f"{ctx} must be an object")
        _require_keys(cp, cp_keys, ctx)
        _reject_unknown_keys(cp, set(cp_keys), ctx)
        for sk in ("id", "scene_id", "match_text"):
            if not isinstance(cp[sk], str) or not cp[sk]:
                raise ValueError(f"{ctx}.{sk} must be a non-empty string")
        for nk in ("word_start", "word_end", "trigger_time"):
            val = cp[nk]
            if val is not None and (not _is_num(val) or val < 0):
                raise ValueError(f"{ctx}.{nk} must be number >= 0 or null")
        if not _is_int(cp["lead_ms"]):
            raise ValueError(f"{ctx}.lead_ms must be an integer")
        if cp["trigger_frame"] is not None and (
            not _is_int(cp["trigger_frame"]) or cp["trigger_frame"] < 0
        ):
            raise ValueError(f"{ctx}.trigger_frame must be integer >= 0 or null")
        if cp["action"] not in VALID_ACTIONS:
            raise ValueError(f"{ctx}.action must be one of {VALID_ACTIONS}")
        if not isinstance(cp["target"], str) or not TARGET_PATTERN.match(cp["target"]):
            raise ValueError(f"{ctx}.target has invalid value {cp['target']!r}")
        if not isinstance(cp["matched"], bool):
            raise ValueError(f"{ctx}.matched must be a boolean")

    _maybe_validate_jsonschema(data, "timeline.schema.json")


def timeline_to_dict(timeline: Timeline) -> Dict[str, Any]:
    """Serialize a Timeline dataclass into a JSON-compatible dictionary."""
    data = {
        "job_id": timeline.job_id,
        "meta": {
            "title": timeline.meta.title,
            "language": timeline.meta.language,
            "width": timeline.meta.width,
            "height": timeline.meta.height,
            "fps": timeline.meta.fps,
            "sample_rate": timeline.meta.sample_rate,
            "total_duration": round(float(timeline.meta.total_duration), 3),
            "total_frames": int(timeline.meta.total_frames),
            "audio_file": timeline.meta.audio_file,
            "aligner_engine": timeline.meta.aligner_engine,
        },
        "scenes": [
            {
                "id": s.id,
                "text": s.text,
                "audio_file": s.audio_file,
                "start": round(float(s.start), 3),
                "end": round(float(s.end), 3),
                "duration": round(float(s.duration), 3),
                "visual": dict(s.visual),
                "words": [w.to_scene_dict() for w in s.words],
            }
            for s in timeline.scenes
        ],
        "words": [
            {
                "scene_id": w.scene_id,
                "word": w.word,
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                **({"confidence": round(float(w.confidence), 4)} if w.confidence is not None else {}),
            }
            for w in timeline.words
        ],
        "cue_points": [
            {
                "id": cp.id,
                "scene_id": cp.scene_id,
                "match_text": cp.match_text,
                "word_start": round(float(cp.word_start), 3) if cp.word_start is not None else None,
                "word_end": round(float(cp.word_end), 3) if cp.word_end is not None else None,
                "lead_ms": int(cp.lead_ms),
                "trigger_time": round(float(cp.trigger_time), 3)
                if cp.trigger_time is not None
                else None,
                "trigger_frame": int(cp.trigger_frame) if cp.trigger_frame is not None else None,
                "action": cp.action,
                "target": cp.target,
                "matched": bool(cp.matched),
            }
            for cp in timeline.cue_points
        ],
    }
    validate_timeline_dict(data)
    return data


def save_timeline(timeline: Timeline, path: Union[str, Path]) -> None:
    """Validate and write timeline.json to disk."""
    data = timeline_to_dict(timeline)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
