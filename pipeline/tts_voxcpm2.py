"""VoxCPM2 48kHz TTS runner with checkpoint resume, VRAM unload, and stdlib mock fallback."""

from __future__ import annotations

import gc
import math
import struct
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.models import SAMPLE_RATE, Storyboard, StoryboardScene, VoiceConfig


def is_valid_wav(path: Path, expected_sample_rate: int = SAMPLE_RATE) -> bool:
    """Return True if path is a readable non-empty PCM WAV at the expected sample rate."""
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() >= 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == expected_sample_rate
                and wf.getnframes() > 0
            )
    except (wave.Error, EOFError, OSError):
        return False


def get_wav_duration(path: Path) -> float:
    """Return WAV duration in seconds."""
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            raise ValueError(f"Invalid sample rate in {path}: {rate}")
        return frames / float(rate)


def get_wav_frame_count(path: Path) -> Tuple[int, int]:
    """Return (nframes, sample_rate) for a WAV file."""
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes(), wf.getframerate()


def write_pcm16_mono_wav(
    path: Path, samples: Sequence[int], sample_rate: int = SAMPLE_RATE
) -> None:
    """Write 16-bit signed mono PCM WAV using Python stdlib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm_bytes = struct.pack(f"<{len(samples)}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _estimate_mock_duration(text: str) -> float:
    """Estimate realistic spoken duration (seconds) from Chinese/English text length."""
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    ascii_words = len([tok for tok in text.split() if any(c.isascii() and c.isalnum() for c in tok)])
    raw_seconds = 0.35 + cjk_chars * 0.24 + ascii_words * 0.34
    return max(1.2, min(14.0, round(raw_seconds, 3)))


def _synthesize_mock_wav(
    text: str,
    out_path: Path,
    sample_rate: int = SAMPLE_RATE,
    base_freq: float = 210.0,
) -> float:
    """Generate a deterministic 48kHz 16-bit mono WAV with speech-like amplitude modulation."""
    duration = _estimate_mock_duration(text)
    total_samples = max(1, int(round(duration * sample_rate)))
    fade_samples = min(int(0.03 * sample_rate), total_samples // 4)
    samples: List[int] = []
    # Seed slight pitch variation from text so each scene sounds distinct
    pitch_shift = (sum(ord(c) for c in text) % 45) - 20
    freq = base_freq + pitch_shift

    for idx in range(total_samples):
        t = idx / float(sample_rate)
        syllable_env = 0.45 + 0.55 * abs(math.sin(2.0 * math.pi * 3.4 * t))
        tone = 0.65 * math.sin(2.0 * math.pi * freq * t) + 0.25 * math.sin(
            2.0 * math.pi * (freq * 2.0) * t
        )
        amp = 0.18 * syllable_env
        if fade_samples > 0:
            if idx < fade_samples:
                amp *= idx / float(fade_samples)
            elif idx >= total_samples - fade_samples:
                amp *= (total_samples - 1 - idx) / float(fade_samples)
        val = max(-32767, min(32767, int(round(amp * tone * 32767.0))))
        samples.append(val)

    write_pcm16_mono_wav(out_path, samples, sample_rate=sample_rate)
    return total_samples / float(sample_rate)


def _format_voice_design_text(text: str, prompt: Optional[str]) -> str:
    """Prepend VoxCPM2 parenthesized style/voice prompt if provided."""
    cleaned = (prompt or "").strip()
    if not cleaned:
        return text
    if cleaned.startswith("(") and cleaned.endswith(")"):
        return f"{cleaned} {text}"
    return f"({cleaned}) {text}"


def _resolve_ref_audio(ref_audio: str, job_dir: Optional[Path]) -> Path:
    """Resolve voice_clone reference audio path relative to job_dir or cwd."""
    candidate = Path(ref_audio)
    if candidate.is_file():
        return candidate
    if job_dir is not None:
        rel = job_dir / ref_audio
        if rel.is_file():
            return rel
    raise FileNotFoundError(f"voice_clone ref_audio not found: {ref_audio!r}")


def concatenate_wavs_with_pauses(
    scene_items: Sequence[Tuple[Path, int]],
    output_path: Path,
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[List[Tuple[float, float, float]], float]:
    """Concatenate 48kHz mono scene WAVs with trailing pause_after_ms silence.

    Returns ([(scene_start, scene_end, scene_duration), ...], total_duration).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene_spans: List[Tuple[float, float, float]] = []
    cumulative_samples = 0

    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sample_rate)

        for wav_path, pause_after_ms in scene_items:
            with wave.open(str(wav_path), "rb") as in_wf:
                if in_wf.getframerate() != sample_rate:
                    raise ValueError(
                        f"Expected {sample_rate}Hz WAV at {wav_path}, got {in_wf.getframerate()}Hz"
                    )
                if in_wf.getnchannels() != 1 or in_wf.getsampwidth() != 2:
                    raise ValueError(
                        f"Expected 16-bit mono WAV at {wav_path}, got "
                        f"channels={in_wf.getnchannels()} sampwidth={in_wf.getsampwidth()}"
                    )
                nframes = in_wf.getnframes()
                frames_bytes = in_wf.readframes(nframes)

            out_wf.writeframes(frames_bytes)
            start_sec = round(cumulative_samples / float(sample_rate), 3)
            duration_sec = round(nframes / float(sample_rate), 3)
            end_sec = round((cumulative_samples + nframes) / float(sample_rate), 3)
            scene_spans.append((start_sec, end_sec, duration_sec))
            cumulative_samples += nframes

            pause_samples = max(0, int(round((pause_after_ms / 1000.0) * sample_rate)))
            if pause_samples > 0:
                out_wf.writeframes(b"\x00\x00" * pause_samples)
                cumulative_samples += pause_samples

    total_duration = round(cumulative_samples / float(sample_rate), 3)
    return scene_spans, total_duration


class VoxCPM2Runner:
    """Sequential VoxCPM2 48kHz TTS runner with checkpoint resume and explicit VRAM unload."""

    def __init__(
        self,
        model_id: str = "openbmb/VoxCPM2",
        load_denoiser: bool = False,
        mock: bool = False,
        sample_rate: int = SAMPLE_RATE,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
    ) -> None:
        self.model_id = model_id
        self.load_denoiser = load_denoiser
        self.mock = mock
        self.sample_rate = sample_rate
        self.cfg_value = cfg_value
        self.inference_timesteps = inference_timesteps
        self._model: Any = None

    def load(self) -> None:
        """Load VoxCPM2 model lazily when not in mock mode."""
        if self.mock or self._model is not None:
            return
        from voxcpm import VoxCPM  # type: ignore

        self._model = VoxCPM.from_pretrained(
            self.model_id,
            load_denoiser=self.load_denoiser,
        )

    def synthesize_scene(
        self,
        scene: StoryboardScene,
        voice: VoiceConfig,
        out_path: Path,
        job_dir: Optional[Path] = None,
        force: bool = False,
    ) -> Tuple[Path, bool]:
        """Synthesize a single scene WAV. Returns (out_path, skipped_from_checkpoint)."""
        if not force and is_valid_wav(out_path, expected_sample_rate=self.sample_rate):
            return out_path, True

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.mock:
            _synthesize_mock_wav(scene.text, out_path, sample_rate=self.sample_rate)
            return out_path, False

        self.load()
        import numpy as np  # type: ignore
        import soundfile as sf  # type: ignore

        generate_kwargs: Dict[str, Any] = {
            "cfg_value": self.cfg_value,
            "inference_timesteps": self.inference_timesteps,
        }

        if voice.mode == "voice_design":
            generate_kwargs["text"] = _format_voice_design_text(scene.text, voice.prompt)
        elif voice.mode == "voice_clone":
            if not voice.ref_audio:
                raise ValueError("voice_clone mode requires voice.ref_audio")
            ref_path = _resolve_ref_audio(voice.ref_audio, job_dir=job_dir)
            generate_kwargs["text"] = _format_voice_design_text(scene.text, voice.prompt)
            generate_kwargs["reference_wav_path"] = str(ref_path)
            if voice.ref_text:
                generate_kwargs["prompt_wav_path"] = str(ref_path)
                generate_kwargs["prompt_text"] = voice.ref_text
        else:
            raise ValueError(f"Unsupported voice mode: {voice.mode!r}")

        wav = self._model.generate(**generate_kwargs)
        wav_arr = np.asarray(wav, dtype=np.float32).squeeze()
        if wav_arr.ndim > 1:
            wav_arr = wav_arr.mean(axis=-1)
        wav_arr = np.clip(wav_arr, -1.0, 1.0)

        model_sr = getattr(getattr(self._model, "tts_model", None), "sample_rate", self.sample_rate)
        if int(model_sr) != self.sample_rate and len(wav_arr) > 1:
            # Linear resample fallback if an upstream model returns a non-48kHz rate
            target_len = max(1, int(round(len(wav_arr) * (self.sample_rate / float(model_sr)))))
            x_old = np.linspace(0.0, 1.0, num=len(wav_arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            wav_arr = np.interp(x_new, x_old, wav_arr).astype(np.float32)

        sf.write(str(out_path), wav_arr, self.sample_rate, subtype="PCM_16")
        return out_path, False

    def synthesize_all(
        self,
        storyboard: Storyboard,
        scenes_dir: Path,
        job_dir: Optional[Path] = None,
        force: bool = False,
    ) -> Dict[str, Tuple[Path, bool]]:
        """Synthesize all scenes in order with checkpoint resume."""
        scenes_dir.mkdir(parents=True, exist_ok=True)
        results: Dict[str, Tuple[Path, bool]] = {}
        for scene in storyboard.scenes:
            out_path = scenes_dir / f"{scene.id}.wav"
            wav_path, skipped = self.synthesize_scene(
                scene=scene,
                voice=storyboard.voice,
                out_path=out_path,
                job_dir=job_dir,
                force=force,
            )
            results[scene.id] = (wav_path, skipped)
        return results

    def unload(self) -> None:
        """Release VoxCPM2 model references and free CUDA VRAM."""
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
