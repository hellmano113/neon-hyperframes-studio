"""Forced alignment via stable-ts + faster-whisper with Chinese/English normalization."""

from __future__ import annotations

import ctypes
import gc
import re
import site
import sys
import wave
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from pipeline.models import AlignedWord
from pipeline.tts_voxcpm2 import get_wav_duration

WHISPER_SAMPLE_RATE = 16000
_CUDA12_LIBS_PRELOADED = False


def _preload_cuda12_libs() -> None:
    """Preload pip-installed CUDA 12 cuBLAS/cuDNN shared libraries on Linux."""
    global _CUDA12_LIBS_PRELOADED
    if _CUDA12_LIBS_PRELOADED or not sys.platform.startswith("linux"):
        return

    search_roots = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    search_roots.extend(sys.path)

    subpaths = (
        Path("nvidia") / "cublas" / "lib",
        Path("nvidia") / "cudnn" / "lib",
    )
    lib_names = (
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn.so.9",
    )

    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for root in search_roots:
        if not root:
            continue
        root_path = Path(root)
        for sub in subpaths:
            lib_dir = root_path / sub
            if not lib_dir.is_dir():
                continue
            for lib_name in lib_names:
                so_path = lib_dir / lib_name
                if so_path.is_file():
                    try:
                        ctypes.CDLL(str(so_path), mode=rtld_global)
                    except OSError:
                        pass

    _CUDA12_LIBS_PRELOADED = True


def _is_cuda_library_error(exc: BaseException) -> bool:
    """Return True if exc indicates a missing or incompatible CUDA/cuBLAS/cuDNN library."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("libcublas", "libcudnn", "cublas", "cudnn"))


def load_audio_16k_float32(audio_path: Path) -> Union[Any, str]:
    """Decode WAV to a contiguous 16kHz float32 mono NumPy array, bypassing PyAV.

    Falls back to returning str(audio_path) if NumPy is unavailable in the environment.
    """
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return str(audio_path)

    data = None
    sr = 0

    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    except Exception:
        with wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sampwidth} in {audio_path}")
        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels)
        data = pcm

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)

    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if sr > 0 and sr != WHISPER_SAMPLE_RATE:
        target_len = max(1, int(round(arr.shape[0] * (WHISPER_SAMPLE_RATE / float(sr)))))
        x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)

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
        if device == "cuda":
            _preload_cuda12_libs()
        self.device = device
        self.compute_type = compute_type
        self._model = stable_whisper.load_faster_whisper(
            self.model_size,
            device=device,
            compute_type=compute_type,
        )

    def _reload_on_cpu(self) -> None:
        """Unload CUDA model and reload on CPU (int8) as a resilient fallback."""
        self.unload()
        self.device_pref = "cpu"
        self.load()

    def _run_align(
        self,
        audio_input: Union[Any, str],
        scene_text: str,
        language: str,
    ) -> Any:
        try:
            return self._model.align(
                audio_input,
                scene_text,
                language=language,
                input_sr=WHISPER_SAMPLE_RATE,
            )
        except TypeError:
            return self._model.align(audio_input, scene_text, language=language)

    def _run_transcribe(
        self,
        audio_input: Union[Any, str],
        language: str,
    ) -> Any:
        try:
            return self._model.transcribe(
                audio_input,
                language=language,
                word_timestamps=True,
                input_sr=WHISPER_SAMPLE_RATE,
            )
        except TypeError:
            try:
                return self._model.transcribe(
                    audio_input,
                    language=language,
                    word_timestamps=True,
                )
            except TypeError:
                return self._model.transcribe(audio_input, language=language)

    def align_scene(
        self,
        audio_path: Path,
        scene_text: str,
        language: str = "zh",
    ) -> List[AlignedWord]:
        """Align known scene_text against audio_path, with transcribe & CPU fallbacks."""
        duration = get_wav_duration(audio_path)
        if self.mock:
            return _mock_align_text(scene_text, duration)

        self.load()
        audio_input = load_audio_16k_float32(audio_path)
        raw_words: List[Tuple[str, float, float, Optional[float]]] = []

        try:
            align_res = self._run_align(audio_input, scene_text, language)
            raw_words = _extract_raw_words(align_res)
        except Exception as exc:
            if self.device == "cuda" and _is_cuda_library_error(exc):
                print(
                    f"[align_stable] CUDA library error ({exc}); "
                    "reloading on CPU (int8)..."
                )
                self._reload_on_cpu()
                try:
                    align_res = self._run_align(audio_input, scene_text, language)
                    raw_words = _extract_raw_words(align_res)
                except Exception as cpu_exc:
                    print(
                        f"[align_stable] CPU align() warning for {audio_path.name}: {cpu_exc}"
                    )
                    raw_words = []
            else:
                print(f"[align_stable] align() warning for {audio_path.name}: {exc}")
                raw_words = []

        normalized = normalize_word_timings(raw_words, max_duration=duration)
        if normalized:
            return normalized

        # Fallback to full transcription with word timestamps when align yields no words
        try:
            trans_res = self._run_transcribe(audio_input, language)
        except Exception as exc:
            if self.device == "cuda" and _is_cuda_library_error(exc):
                print(
                    f"[align_stable] CUDA library error during transcribe ({exc}); "
                    "reloading on CPU (int8)..."
                )
                self._reload_on_cpu()
                trans_res = self._run_transcribe(audio_input, language)
            else:
                raise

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
