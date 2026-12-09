---
name: auto-video-pipeline
description: >-
  Run the end-to-end automated video production pipeline for Neon HyperFrames
  Colab Studio: prepare/push storyboard to GitHub, drive Google Colab T4 via
  the browser subagent to generate and download bundle.zip, then automatically
  extract, sync, lint, and render final.mp4 via PowerShell.
---

# Auto Video Pipeline Runbook

Use this skill whenever the user asks to produce or render a job (e.g. `demo-01`, `demo-02`) end-to-end using Google Colab T4 + local HyperFrames rendering.

## Prerequisites
- Repo root: `C:\Users\Hao\.gemini\antigravity\scratch\neon-hyperframes-studio`
- `runs/<job_id>/storyboard.json` exists and conforms to `docs/contracts/storyboard.schema.json`.
- Local Windows has `ffmpeg`, `node`, `video/node_modules`, and Chrome/Edge installed.

## 3-Step Autonomous Execution

### Step 1: Prepare & Push Storyboard
Run in PowerShell:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\auto-pipeline.ps1 -Mode prepare -JobId <job_id>
```
This validates `runs/<job_id>/storyboard.json`, commits it if modified, and pushes `origin/main` so Colab pulls the exact latest storyboard.

### Step 2: Drive Google Colab T4 via `browser` Subagent
Invoke the `browser` subagent with a clear prompt:
1. Navigate to:
   `https://colab.research.google.com/github/hellmano113/neon-hyperframes-studio/blob/main/notebooks/colab_audio_factory.ipynb`
2. If Google Sign-In (`accounts.google.com`) or a human verification / CAPTCHA gate appears, pause immediately and ask the user to sign in / complete it in the browser pane, then resume via `send_message`.
3. Ensure runtime is **T4 GPU** (*Runtime -> Change runtime type -> T4 GPU*).
4. Update `JOB_ID = '<job_id>'` in Cell 3 (keep `USE_GOOGLE_DRIVE = False`, `DOWNLOAD_ZIP = True`, `RENDER_ON_COLAB = False` unless requested otherwise).
5. Trigger **Runtime -> Run all** (`Ctrl+F9`); dismiss any "Run anyway" warning dialog for the GitHub notebook if prompted by the user/UI.
6. Wait for Cell 4 output containing `=== COLAB_AUDIO_JOB_COMPLETE: <job_id>` and wait for `bundle.zip` to finish downloading.
7. Return the exact downloaded `bundle.zip` file path from the browser download manager.

### Step 3: Auto-Extract, Sync, Lint & Render Locally
Once the `browser` subagent returns the downloaded `.zip` path (or if the user ran Colab manually and saved `bundle.zip` to `Downloads`), run:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\auto-pipeline.ps1 -Mode render -JobId <job_id> -BundleZip "<downloaded_zip_path>" -StrictLint -OpenOutput
```
`auto-pipeline.ps1` automatically handles:
- Safe staging extraction (avoiding double-nested `bundle/bundle/`) into `runs/<job_id>/bundle/`
- `node scripts/sync-bundle.mjs <job_id>`
- Auto-detecting Chrome/Edge into `HYPERFRAMES_BROWSER_PATH`
- `npx --no-install hyperframes lint`
- `npx --no-install hyperframes render --output ../runs/<job_id>/final.mp4`

## Alternative: Human-Triggered Watch Mode
When the user wants to click **Run all** in Colab themselves without the browser subagent:
```powershell
scripts\auto-run.cmd -Mode watch-and-render -JobId <job_id> -OpenColab -OpenOutput
```
This pushes the storyboard, opens Colab, watches `%USERPROFILE%\Downloads` for the newly downloaded `bundle*.zip`, and automatically finishes extraction + MP4 rendering.

## Note on 100% Unattended Headless Automation
Google Colab free tier enforces interactive Google account authentication and occasional anti-bot checks. If you later need 100% unattended cron/CI batch rendering with zero browser interaction, swap the Colab step for a serverless GPU HTTP worker (e.g., Modal, RunPod, or AutoDL) running `python -m pipeline.colab_audio_job`.
