"""Unit and integration tests for the Neon HyperFrames Colab audio pipeline."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock

from pipeline.align_stable import (
    WHISPER_SAMPLE_RATE,
    StableWhisperAligner,
    load_audio_16k_float32,
    normalize_word_timings,
)
from pipeline.colab_audio_job import main as job_main
from pipeline.cue_mapper import build_timeline, map_cue_to_point, match_cue_in_words
from pipeline.models import (
    SAMPLE_RATE,
    AlignedWord,
    StoryboardCue,
    parse_storyboard,
    validate_timeline_dict,
)
from pipeline.tts_voxcpm2 import VoxCPM2Runner, is_valid_wav, write_pcm16_mono_wav


class CueMapperTests(unittest.TestCase):
    def test_chinese_substring_across_adjacent_tokens(self) -> None:
        words = [
            AlignedWord("欢", 0.10, 0.25, 0.98),
            AlignedWord("迎", 0.25, 0.40, 0.98),
            AlignedWord("使", 0.40, 0.55, 0.98),
            AlignedWord("用", 0.55, 0.70, 0.98),
            AlignedWord("VoxCPM2", 0.70, 1.35, 0.99),
            AlignedWord("音", 1.35, 1.55, 0.97),
            AlignedWord("画", 1.55, 1.75, 0.97),
            AlignedWord("对", 1.75, 1.95, 0.97),
            AlignedWord("齐", 1.95, 2.15, 0.97),
        ]
        span_zh = match_cue_in_words(words, "音画对齐", occurrence=1)
        self.assertEqual(span_zh, (1.35, 2.15))

        span_mixed = match_cue_in_words(words, "使用 VoxCPM2", occurrence=1)
        self.assertEqual(span_mixed, (0.40, 1.35))

    def test_english_multi_word_and_boundary_preference(self) -> None:
        words = [
            AlignedWord("HyperFrames", 0.20, 0.80, 0.95),
            AlignedWord("drives", 0.80, 1.10, 0.96),
            AlignedWord("frame", 1.10, 1.40, 0.98),
            AlignedWord("accurate", 1.40, 1.90, 0.97),
            AlignedWord("motion", 1.90, 2.30, 0.99),
        ]
        self.assertEqual(match_cue_in_words(words, "frame accurate", occurrence=1), (1.10, 1.90))
        # Boundary preference picks standalone "frame" (1.10..1.40) over inside "HyperFrames"
        self.assertEqual(match_cue_in_words(words, "frame", occurrence=1), (1.10, 1.40))

    def test_occurrence_selection_and_unmatched(self) -> None:
        words = [
            AlignedWord("第", 0.10, 0.20),
            AlignedWord("一", 0.20, 0.30),
            AlignedWord("帧", 0.30, 0.45),
            AlignedWord("到", 0.50, 0.65),
            AlignedWord("第", 0.70, 0.80),
            AlignedWord("二", 0.80, 0.90),
            AlignedWord("帧", 0.90, 1.05),
        ]
        self.assertEqual(match_cue_in_words(words, "帧", occurrence=1), (0.30, 0.45))
        self.assertEqual(match_cue_in_words(words, "帧", occurrence=2), (0.90, 1.05))
        self.assertIsNone(match_cue_in_words(words, "帧", occurrence=3))

        cue_missing = StoryboardCue(
            id="cue_miss",
            match_text="不存在",
            occurrence=1,
            action="pop_headline",
            target="headline",
            lead_ms=-60,
        )
        cp = map_cue_to_point(cue_missing, "scene_01", words, fps=30)
        self.assertFalse(cp.matched)
        self.assertIsNone(cp.word_start)
        self.assertIsNone(cp.word_end)
        self.assertIsNone(cp.trigger_time)
        self.assertIsNone(cp.trigger_frame)

    def test_lead_ms_clamping_at_zero_seconds(self) -> None:
        words = [
            AlignedWord("开", 0.02, 0.18),
            AlignedWord("场", 0.18, 0.35),
            AlignedWord("亮", 1.20, 1.40),
            AlignedWord("点", 1.40, 1.56),
        ]
        cue_early = StoryboardCue(
            id="cue_01",
            match_text="开场",
            occurrence=1,
            action="pop_headline",
            target="headline",
            lead_ms=-60,
        )
        cp_early = map_cue_to_point(cue_early, "scene_01", words, fps=30)
        self.assertTrue(cp_early.matched)
        self.assertEqual(cp_early.word_start, 0.02)
        self.assertEqual(cp_early.trigger_time, 0.0)
        self.assertEqual(cp_early.trigger_frame, 0)

        cue_mid = StoryboardCue(
            id="cue_02",
            match_text="亮点",
            occurrence=1,
            action="pulse_glow",
            target="stage",
            lead_ms=-60,
        )
        cp_mid = map_cue_to_point(cue_mid, "scene_01", words, fps=30)
        self.assertTrue(cp_mid.matched)
        self.assertEqual(cp_mid.word_start, 1.2)
        self.assertEqual(cp_mid.word_end, 1.56)
        self.assertEqual(cp_mid.trigger_time, 1.14)
        self.assertEqual(cp_mid.trigger_frame, 34)


class AlignNormalizerTests(unittest.TestCase):
    def test_normalize_mixed_chinese_english_tokens(self) -> None:
        raw = [
            (" Neon ", 0.10, 0.45, 0.96),
            ("音画对齐，", 0.45, 1.25, 0.92),
            ("...", 1.25, 1.30, 0.50),
            ("sync-bundle", 1.30, 1.90, 0.95),
        ]
        words = normalize_word_timings(raw, max_duration=2.5)
        self.assertEqual([w.word for w in words], ["Neon", "音", "画", "对", "齐", "sync-bundle"])
        self.assertAlmostEqual(words[1].start, 0.45, places=3)
        self.assertAlmostEqual(words[4].end, 1.25, places=3)
        for prev, nxt in zip(words, words[1:]):
            self.assertLessEqual(prev.end, nxt.start + 1e-6)


class TTSResumeAndUnloadTests(unittest.TestCase):
    def test_resume_skips_valid_wav_unless_force(self) -> None:
        storyboard = parse_storyboard(
            {
                "job_id": "resume-test",
                "meta": {
                    "title": "Resume Test",
                    "language": "zh",
                    "width": 1080,
                    "height": 1920,
                    "fps": 30,
                    "cue_lead_ms": -60,
                },
                "voice": {
                    "mode": "voice_design",
                    "prompt": "清晰男声",
                    "ref_audio": None,
                    "ref_text": None,
                },
                "scenes": [
                    {
                        "id": "scene_01",
                        "text": "第一幕测试。",
                        "pause_after_ms": 200,
                        "visual": {
                            "template": "hook",
                            "headline": "H1",
                            "subheadline": "S1",
                            "accent_color": "#00F5FF",
                        },
                        "cues": [],
                    },
                    {
                        "id": "scene_02",
                        "text": "第二幕测试。",
                        "pause_after_ms": 200,
                        "visual": {
                            "template": "cta",
                            "headline": "H2",
                            "subheadline": "S2",
                            "accent_color": "#00FFA3",
                        },
                        "cues": [],
                    },
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            scenes_dir = Path(tmp) / "scenes"
            scenes_dir.mkdir(parents=True, exist_ok=True)
            sentinel_wav = scenes_dir / "scene_01.wav"
            sentinel_samples = [1234] * 4800  # 0.1s valid 48kHz PCM16 mono sentinel
            write_pcm16_mono_wav(sentinel_wav, sentinel_samples, sample_rate=SAMPLE_RATE)
            self.assertTrue(is_valid_wav(sentinel_wav, expected_sample_rate=SAMPLE_RATE))

            runner = VoxCPM2Runner(mock=True)
            res_resume = runner.synthesize_all(storyboard, scenes_dir, force=False)
            self.assertTrue(res_resume["scene_01"][1])
            self.assertFalse(res_resume["scene_02"][1])
            with wave.open(str(sentinel_wav), "rb") as wf:
                self.assertEqual(wf.getnframes(), 4800)

            res_force = runner.synthesize_all(storyboard, scenes_dir, force=True)
            self.assertFalse(res_force["scene_01"][1])
            with wave.open(str(sentinel_wav), "rb") as wf:
                self.assertGreater(wf.getnframes(), 4800)

    def test_unload_clears_model_and_cuda_cache(self) -> None:
        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True

        tts = VoxCPM2Runner(mock=True)
        tts._model = object()
        aligner = StableWhisperAligner(mock=True)
        aligner._model = object()

        with mock.patch.dict("sys.modules", {"torch": fake_torch}):
            tts.unload()
            aligner.unload()

        self.assertIsNone(tts._model)
        self.assertIsNone(aligner._model)
        self.assertEqual(fake_torch.cuda.empty_cache.call_count, 2)


class EndToEndMockJobTests(unittest.TestCase):
    def test_full_mock_cli_job_on_temp_dir(self) -> None:
        storyboard_data = {
            "job_id": "test-e2e",
            "meta": {
                "title": "E2E Mock Test",
                "language": "zh",
                "width": 1080,
                "height": 1920,
                "fps": 30,
                "cue_lead_ms": -60,
            },
            "voice": {
                "mode": "voice_design",
                "prompt": "科技感中文旁白",
                "ref_audio": None,
                "ref_text": None,
            },
            "scenes": [
                {
                    "id": "scene_01",
                    "text": "Neon Studio 让 VoxCPM2 配音和 HyperFrames 动效精准对齐。",
                    "pause_after_ms": 250,
                    "visual": {
                        "template": "hook",
                        "headline": "Neon Studio",
                        "subheadline": "48kHz 精准对齐",
                        "accent_color": "#00F5FF",
                        "items": ["VoxCPM2", "HyperFrames"],
                    },
                    "cues": [
                        {
                            "id": "cue_01",
                            "match_text": "Neon Studio",
                            "occurrence": 1,
                            "action": "pop_headline",
                            "target": "headline",
                            "lead_ms": -60,
                        },
                        {
                            "id": "cue_02",
                            "match_text": "精准对齐",
                            "occurrence": 1,
                            "action": "pulse_glow",
                            "target": "stage",
                            "lead_ms": -60,
                        },
                    ],
                },
                {
                    "id": "scene_02",
                    "text": "在 Colab T4 上先卸载再对齐，最后打包 sync-bundle 输出。",
                    "pause_after_ms": 300,
                    "visual": {
                        "template": "stat_card",
                        "headline": "T4 15GB",
                        "subheadline": "Sequential VRAM Safety",
                        "accent_color": "#FF2E93",
                    },
                    "cues": [
                        {
                            "id": "cue_03",
                            "match_text": "Colab T4",
                            "occurrence": 1,
                            "action": "highlight_stat",
                            "target": "headline",
                            "lead_ms": -60,
                        },
                        {
                            "id": "cue_04",
                            "match_text": "sync-bundle",
                            "occurrence": 1,
                            "action": "shake_emphasis",
                            "target": "subheadline",
                            "lead_ms": -60,
                        },
                    ],
                },
            ],
        }

        tmp_dir = Path(tempfile.mkdtemp(prefix="nhs_e2e_"))
        try:
            job_dir = tmp_dir / "job"
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "storyboard.json").write_text(
                json.dumps(storyboard_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            exit_code = job_main(
                ["--job-dir", str(job_dir), "--mock", "--zip"]
            )
            self.assertEqual(exit_code, 0)

            bundle_dir = job_dir / "bundle"
            master_wav = bundle_dir / "master_voice.wav"
            timeline_json = bundle_dir / "timeline.json"
            zip_path = job_dir / "bundle.zip"

            self.assertTrue(master_wav.is_file())
            self.assertTrue(timeline_json.is_file())
            self.assertTrue(zip_path.is_file())

            for wav_file in [
                master_wav,
                bundle_dir / "scenes" / "scene_01.wav",
                bundle_dir / "scenes" / "scene_02.wav",
            ]:
                self.assertTrue(is_valid_wav(wav_file, expected_sample_rate=48000))

            timeline = json.loads(timeline_json.read_text(encoding="utf-8"))
            validate_timeline_dict(timeline)
            self.assertEqual(timeline["meta"]["aligner_engine"], "mock")
            self.assertEqual(timeline["meta"]["sample_rate"], 48000)
            self.assertEqual(len(timeline["scenes"]), 2)
            self.assertLessEqual(timeline["scenes"][0]["end"], timeline["scenes"][1]["start"])
            self.assertEqual(len(timeline["cue_points"]), 4)
            self.assertTrue(all(cp["matched"] for cp in timeline["cue_points"]))

            for cp in timeline["cue_points"]:
                expected_trigger = max(0.0, round(cp["word_start"] + cp["lead_ms"] / 1000.0, 3))
                self.assertEqual(cp["trigger_time"], expected_trigger)
                self.assertEqual(cp["trigger_frame"], int(round(expected_trigger * 30)))

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("master_voice.wav", names)
                self.assertIn("timeline.json", names)
                self.assertIn("scenes/scene_01.wav", names)
                self.assertIn("scenes/scene_02.wav", names)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class ColabAlignmentFixTests(unittest.TestCase):
    def test_colab_requirements_pin_av_under_19(self) -> None:
        req_path = Path(__file__).resolve().parents[1] / "requirements-colab.txt"
        content = req_path.read_text(encoding="utf-8")
        self.assertIn("av>=11.0.0,<19.0.0", content)
        self.assertNotIn("mlx-whisper", content)

    def test_align_scene_invokes_align_and_falls_back_to_transcribe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "scene_01.wav"
            samples = [1000] * 48000  # 1.0s at 48kHz
            write_pcm16_mono_wav(wav_path, samples, sample_rate=SAMPLE_RATE)

            audio_loaded = load_audio_16k_float32(wav_path)
            if isinstance(audio_loaded, str):
                self.assertEqual(audio_loaded, str(wav_path))
            else:
                self.assertEqual(audio_loaded.shape[0], WHISPER_SAMPLE_RATE)
                self.assertEqual(str(audio_loaded.dtype), "float32")

            fake_word = mock.MagicMock(word="测试", start=0.1, end=0.5, probability=0.95)
            fake_seg = mock.MagicMock(words=[fake_word])
            fake_res = mock.MagicMock(segments=[fake_seg])

            fake_model = mock.MagicMock()
            fake_model.align.return_value = fake_res
            aligner = StableWhisperAligner(mock=False)
            aligner._model = fake_model

            words = aligner.align_scene(wav_path, "测试", language="zh")
            self.assertEqual([w.word for w in words], ["测", "试"])
            self.assertEqual(fake_model.align.call_count, 1)
            self.assertEqual(fake_model.transcribe.call_count, 0)

            # Now simulate align() returning empty words -> transcribe() fallback
            fake_model.align.return_value = mock.MagicMock(segments=[])
            fake_model.transcribe.return_value = fake_res
            words_fb = aligner.align_scene(wav_path, "测试", language="zh")
            self.assertEqual([w.word for w in words_fb], ["测", "试"])
            self.assertEqual(fake_model.transcribe.call_count, 1)

    def test_align_scene_falls_back_to_cpu_on_libcublas_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "scene_01.wav"
            samples = [1000] * 48000
            write_pcm16_mono_wav(wav_path, samples, sample_rate=SAMPLE_RATE)

            cuda_model = mock.MagicMock()
            cuda_model.align.side_effect = RuntimeError(
                "Library libcublas.so.12 is not found or cannot be loaded"
            )

            cpu_word = mock.MagicMock(word="新闻", start=0.1, end=0.5, probability=0.96)
            cpu_res = mock.MagicMock(segments=[mock.MagicMock(words=[cpu_word])])
            cpu_model = mock.MagicMock()
            cpu_model.align.return_value = cpu_res

            aligner = StableWhisperAligner(mock=False)
            aligner.device = "cuda"
            aligner.compute_type = "float16"
            aligner._model = cuda_model

            def fake_load() -> None:
                aligner.device = "cpu"
                aligner.compute_type = "int8"
                aligner._model = cpu_model

            with mock.patch.object(aligner, "load", side_effect=fake_load):
                words = aligner.align_scene(wav_path, "新闻", language="zh")

            self.assertEqual([w.word for w in words], ["新", "闻"])
            self.assertEqual(aligner.device, "cpu")
            self.assertEqual(aligner.compute_type, "int8")
            self.assertEqual(cpu_model.align.call_count, 1)


if __name__ == "__main__":
    unittest.main()
