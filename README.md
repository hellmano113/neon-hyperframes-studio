# Neon HyperFrames Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hellmano113/neon-hyperframes-studio/blob/main/notebooks/colab_audio_factory.ipynb)

中文 + English Quickstart · **VoxCPM2 48kHz 配音 + `stable-ts` / `faster-whisper` 强制对齐 + HyperFrames 竖屏动效渲染工作流**

A hybrid **Google Colab T4 + Windows Local** motion-graphics studio:
- **Colab T4 Audio Factory** (`pipeline/` + `notebooks/colab_audio_factory.ipynb`): runs **Stage A** (`openbmb/VoxCPM2`, 48kHz TTS, `load_denoiser=False`) → explicit `torch.cuda.empty_cache()` → **Stage B** (`stable-ts` + `faster-whisper` `float16` forced alignment) → **Stage C** (`master_voice.wav` + `timeline.json` with `-60ms` cue lead).
- **Local Windows Video Studio** (`video/`): zero-GPU deterministic **HyperFrames + GSAP** composition (`1080×1920`, `30fps`) driven directly by `timeline.json` word timestamps and `cue_points`.

---

## 1. Repository Layout / 目录结构

```text
neon-hyperframes-studio/
├── docs/contracts/
│   ├── storyboard.schema.json   # 输入分镜脚本契约 (JSON Schema Draft 2020-12)
│   └── timeline.schema.json     # 输出对齐时间轴契约 (JSON Schema Draft 2020-12)
├── pipeline/                    # Colab T4 音频合成与强制对齐产线
├── notebooks/
│   └── colab_audio_factory.ipynb
├── runs/
│   └── demo-01/
│       ├── storyboard.json      # 4-scene ~16s 1080x1920 30fps 中英双语示例
│       └── bundle/              # 生成的 48kHz WAV + timeline.json
├── scripts/
│   └── generate_mock_bundle.py  # 纯 Python 标准库本地 mock 音频与时间轴生成器
└── video/                       # HyperFrames + GSAP 动效工程
```

---

## 2. Local Windows Setup / Windows 本地环境搭建

### Prerequisites / 前置依赖
1. **FFmpeg** (required by HyperFrames for video/audio muxing):
   ```powershell
   winget install Gyan.FFmpeg
   ```
   安装完成后重新打开终端，确认 `ffmpeg -version` 可用。
2. **Node.js 22+** & **Python 3.10+**.

### Install Video Dependencies & Run Local Mock Demo / 安装依赖并运行本地示例

1. **Generate local mock audio & timeline bundle** (no GPU required / 无需 GPU，纯 Python 标准库生成 48kHz WAV + `timeline.json`):
   ```powershell
   python scripts/generate_mock_bundle.py
   ```
2. **Install HyperFrames & GSAP dependencies**:
   ```powershell
   cd video
   npm install
   ```
3. **Sync a job bundle into `video/assets/current/`**:
   ```powershell
   node scripts/sync-bundle.mjs demo-01
   ```
4. **Preview, snapshot, or render MP4**:
   ```powershell
   npx hyperframes preview
   npx hyperframes snapshot
   npx hyperframes render
   ```

---

## 3. Google Colab T4 Workflow / Colab T4 15GB 显存生产流程

Open [`notebooks/colab_audio_factory.ipynb`](notebooks/colab_audio_factory.ipynb) in Google Colab ([一键在 Colab 中打开](https://colab.research.google.com/github/hellmano113/neon-hyperframes-studio/blob/main/notebooks/colab_audio_factory.ipynb)) with a **T4 (15GB VRAM)** GPU runtime:

1. **Cell 1 — Mount Drive & Clone/Pull Repo**: Mount Google Drive, check `nvidia-smi` for T4, and pull the latest repo.
2. **Cell 2 — Install Colab Dependencies**: Installs `pipeline/requirements-colab.txt` (`voxcpm`, `stable-ts`, `faster-whisper`, `soundfile`, `numpy`, `jsonschema`; **no `mlx-whisper`**).
3. **Cell 3 — Run Audio Factory**: Executes:
   ```bash
   python -m pipeline.colab_audio_job --job-dir "$DRIVE_WORK_DIR/runs/$JOB_ID" --whisper-model medium --zip
   ```
   - **Stage A**: Synthesizes per-scene 48kHz WAVs via `VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)`, skipping already completed scenes unless `--force` is passed, then calls `unload()` (`del` + `gc.collect()` + `torch.cuda.empty_cache()`).
   - **Stage B**: Runs `stable-ts` + `faster-whisper` with `compute_type="float16"` (safe on T4; avoids `bf16`) to force-align known scene text and compute `cue_points` with `-60ms` lead clamped `>= 0`.
   - **Stage C**: Concatenates scenes + `pause_after_ms` silence into `bundle/master_voice.wav`, writes `bundle/timeline.json`, and packages `bundle.zip`.
4. **Cell 4 — Export Bundle**: Syncs `bundle/` to Google Drive or triggers `files.download("bundle.zip")`.
5. **Cell 5 (Optional) — Headless Render on Colab**: Installs Node 22 + Chromium and renders directly via HyperFrames if desired.

---

## 4. Full Automation / 全自动一键运行

项目内置了全自动 PowerShell 调度脚本 [`scripts/auto-pipeline.ps1`](scripts/auto-pipeline.ps1)（以及 CMD 入口 [`scripts/auto-run.cmd`](scripts/auto-run.cmd)）与配套 Agent Runbook [`.agents/skills/auto-video-pipeline/SKILL.md`](.agents/skills/auto-video-pipeline/SKILL.md)。

1. **全自动监听模式（推送分镜 → 打开 Colab → 自动等待下载 → 自动防嵌套解压 → 自动同步并渲染 MP4）**：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\auto-pipeline.ps1 -Mode watch-and-render -JobId demo-01 -OpenColab -OpenOutput
   ```
   *(CMD 下可直接运行：`scripts\auto-run.cmd -Mode watch-and-render -JobId demo-01 -OpenColab -OpenOutput`)*
   打开 Colab 后选 **T4 GPU** 并点 **全部运行 (`Ctrl+F9`)**，Notebook 默认跳过 Google Drive 授权弹窗（`USE_GOOGLE_DRIVE = False`），跑完自动下载 `bundle.zip`；本地 PowerShell 脚本会自动检测下载完成、干净解压到 `runs/demo-01/bundle/`、自动定位 Chrome/Edge 并渲染出 `runs/demo-01/final.mp4`。

2. **指定已下载压缩包直接出片**：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\auto-pipeline.ps1 -Mode render -JobId demo-01 -BundleZip "$env:USERPROFILE\Downloads\bundle.zip" -StrictLint -OpenOutput
   ```

---

## 5. GitHub & Google Drive Sync / GitHub 与网盘协同

- **GitHub (Code & Storyboards)**: Commit code (`pipeline/`, `video/`, `docs/`, `scripts/`) and `runs/<job>/storyboard.json`. Binary `.wav`, `.mp4`, `.zip`, and `node_modules/` are ignored via `.gitignore`.
- **Google Drive / `bundle.zip` (Audio & Rendered Media)**:
  1. Edit `runs/<job>/storyboard.json` locally and push to GitHub (or copy to `MyDrive/neon-hyperframes-studio/runs/<job>/` with `USE_GOOGLE_DRIVE = True`).
  2. Run `notebooks/colab_audio_factory.ipynb` on Colab T4 (`Ctrl+F9`) to produce `runs/<job>/bundle/` (`timeline.json`, `master_voice.wav`, `scenes/*.wav`, `bundle.zip`).
  3. Run `scripts\auto-pipeline.ps1 -Mode render -JobId <job> -BundleZip <path-to-bundle.zip>` (or extract manually and run `sync-bundle.mjs` + `hyperframes render`).

---

## 6. Frozen Data Contracts / 核心数据契约

- **Input**: [`docs/contracts/storyboard.schema.json`](docs/contracts/storyboard.schema.json) — defines `job_id`, `meta` (`1080x1920`, `30fps`, `cue_lead_ms: -60`), `voice` (`voice_design` / `voice_clone`), and `scenes[]` (`visual` templates `hook | stat_card | feature_list | cta` and substring `cues[]`).
- **Output**: [`docs/contracts/timeline.schema.json`](docs/contracts/timeline.schema.json) — defines `meta` (`sample_rate: 48000`, `total_duration`, `total_frames`), `scenes[]`, flat `words[]`, and `cue_points[]` (`trigger_time = max(0.0, round(word_start + lead_ms / 1000.0, 3))`).
