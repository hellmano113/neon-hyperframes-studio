"""Colab Audio Factory sequential pipeline CLI (Stage A TTS -> unload -> Stage B Align -> unload -> Stage C Bundle)."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pipeline.align_stable import StableWhisperAligner
from pipeline.cue_mapper import build_timeline
from pipeline.models import (
    SAMPLE_RATE,
    AlignedWord,
    Timeline,
    load_storyboard,
    save_timeline,
)
from pipeline.tts_voxcpm2 import VoxCPM2Runner, concatenate_wavs_with_pauses


def package_bundle_zip(bundle_dir: Path, zip_path: Path) -> Path:
    """Create bundle.zip containing master_voice.wav, timeline.json, and scenes/*.wav."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(bundle_dir).as_posix())
    return zip_path


def run_job(
    job_dir: Path,
    whisper_model: str = "medium",
    mock: bool = False,
    make_zip: bool = False,
    force: bool = False,
    device: str = "auto",
) -> Timeline:
    """Execute the 3-stage sequential Colab T4-safe audio factory job."""
    job_dir = Path(job_dir).resolve()
    storyboard_path = job_dir / "storyboard.json"
    if not storyboard_path.is_file():
        raise FileNotFoundError(f"Storyboard not found: {storyboard_path}")

    storyboard = load_storyboard(storyboard_path)
    bundle_dir = job_dir / "bundle"
    scenes_dir = bundle_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage A: VoxCPM2 48kHz TTS synthesis -> explicit VRAM unload()
    # ------------------------------------------------------------------
    print(f"[Stage A] Synthesizing {len(storyboard.scenes)} scenes (mock={mock})...")
    tts = VoxCPM2Runner(load_denoiser=False, mock=mock, sample_rate=SAMPLE_RATE)
    scene_wav_paths: Dict[str, Path] = {}
    try:
        synth_results = tts.synthesize_all(
            storyboard=storyboard,
            scenes_dir=scenes_dir,
            job_dir=job_dir,
            force=force,
        )
        for scene_id, (wav_path, skipped) in synth_results.items():
            scene_wav_paths[scene_id] = wav_path
            status = "resumed (skipped)" if skipped else "synthesized"
            print(f"  - {scene_id}: {status} -> {wav_path.name}")
    finally:
        tts.unload()
        print("[Stage A] TTS model unloaded & VRAM cache cleared.")

    # ------------------------------------------------------------------
    # Stage B: stable-ts + faster-whisper forced alignment -> VRAM unload()
    # ------------------------------------------------------------------
    print(
        f"[Stage B] Aligning {len(storyboard.scenes)} scenes "
        f"(whisper_model={whisper_model}, mock={mock})..."
    )
    aligner = StableWhisperAligner(model_size=whisper_model, device=device, mock=mock)
    scene_local_words: Dict[str, List[AlignedWord]] = {}
    aligner_engine = aligner.engine_name
    try:
        for scene in storyboard.scenes:
            wav_path = scene_wav_paths[scene.id]
            words = aligner.align_scene(
                audio_path=wav_path,
                scene_text=scene.text,
                language=storyboard.meta.language,
            )
            scene_local_words[scene.id] = words
            print(f"  - {scene.id}: aligned {len(words)} tokens")
    finally:
        aligner.unload()
        print("[Stage B] Aligner model unloaded & VRAM cache cleared.")

    # ------------------------------------------------------------------
    # Stage C: Concat 48kHz master_voice.wav + map cues -> timeline.json
    # ------------------------------------------------------------------
    print("[Stage C] Building master_voice.wav and timeline.json...")
    concat_items: List[Tuple[Path, int]] = [
        (scene_wav_paths[scene.id], scene.pause_after_ms) for scene in storyboard.scenes
    ]
    master_wav_path = bundle_dir / "master_voice.wav"
    scene_spans, total_duration = concatenate_wavs_with_pauses(
        scene_items=concat_items,
        output_path=master_wav_path,
        sample_rate=SAMPLE_RATE,
    )

    timeline = build_timeline(
        storyboard=storyboard,
        scene_spans=scene_spans,
        scene_local_words=scene_local_words,
        total_duration=total_duration,
        aligner_engine=aligner_engine,
        sample_rate=SAMPLE_RATE,
        audio_file="master_voice.wav",
    )
    timeline_path = bundle_dir / "timeline.json"
    save_timeline(timeline, timeline_path)

    matched_count = sum(1 for cp in timeline.cue_points if cp.matched)
    print(
        f"[Stage C] Done: duration={timeline.meta.total_duration}s "
        f"({timeline.meta.total_frames} frames @ {timeline.meta.fps}fps), "
        f"cues={matched_count}/{len(timeline.cue_points)} matched"
    )

    if make_zip:
        zip_path = job_dir / "bundle.zip"
        package_bundle_zip(bundle_dir, zip_path)
        print(f"[Stage C] Packaged {zip_path}")

    return timeline


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.colab_audio_job",
        description="Neon HyperFrames Studio sequential VoxCPM2 + stable-ts Colab audio factory.",
    )
    parser.add_argument(
        "--job-dir",
        type=Path,
        required=True,
        help="Job directory containing storyboard.json (outputs to <job-dir>/bundle/).",
    )
    parser.add_argument(
        "--whisper-model",
        default="medium",
        help="faster-whisper model size for stable-ts alignment (default: medium).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Execution device for Whisper alignment (default: auto).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use stdlib WAV synthesis & proportional mock alignment (no GPU/ML deps required).",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Package <job-dir>/bundle/ into <job-dir>/bundle.zip.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate existing valid scene WAV files instead of resuming.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_job(
        job_dir=args.job_dir,
        whisper_model=args.whisper_model,
        mock=args.mock,
        make_zip=args.zip,
        force=args.force,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
