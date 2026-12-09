# Neon HyperFrames Studio (`video/`)

Deterministic `1080x1920` (30fps) HyperFrames motion-graphics composition driven by `runs/<job_id>/bundle/timeline.json` and `master_voice.wav`.

## Quickstart

1. **Sync a generated audio + timeline bundle** into `video/assets/current/`:

   ```bash
   node scripts/sync-bundle.mjs demo-01
   ```

   This copies `../runs/demo-01/bundle/timeline.json` and `master_voice.wav` to `assets/current/`, writes `assets/current/timeline-data.js` (so `index.html` works in both HTTP servers and local `file://` preview), and updates `data-duration` in `index.html`.

2. **Install Node dependencies** (`hyperframes` and `gsap`):

   ```bash
   npm install
   ```

3. **Lint & Preview**:

   ```bash
   npx hyperframes lint
   npx hyperframes preview
   ```

   You can also open `index.html?debug=1` in a browser to inspect the Sync HUD (time, frame, active scene, active karaoke word, cue trigger, and scrub/play controls).

4. **Capture Review Snapshots**:

   ```bash
   npx hyperframes snapshot --at 0,2,5,8,12
   ```

5. **Render Final MP4** (requires FFmpeg in `PATH`, e.g. `winget install Gyan.FFmpeg` on Windows):

   ```bash
   npx hyperframes render -o out/render.mp4
   ```
