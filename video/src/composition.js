(function () {
  "use strict";

  const DEFAULT_FPS = 30;
  const DEFAULT_WIDTH = 1080;
  const DEFAULT_HEIGHT = 1920;
  const DEFAULT_ACCENT = "#00F5FF";

  window.__timelines = window.__timelines || {};

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function hexToRgbTuple(hex) {
    if (typeof hex !== "string") return "0, 245, 255";
    const clean = hex.trim().replace(/^#/, "");
    if (/^[0-9a-fA-F]{3}$/.test(clean)) {
      const r = parseInt(clean[0] + clean[0], 16);
      const g = parseInt(clean[1] + clean[1], 16);
      const b = parseInt(clean[2] + clean[2], 16);
      return `${r}, ${g}, ${b}`;
    }
    if (/^[0-9a-fA-F]{6}$/.test(clean)) {
      const r = parseInt(clean.slice(0, 2), 16);
      const g = parseInt(clean.slice(2, 4), 16);
      const b = parseInt(clean.slice(4, 6), 16);
      return `${r}, ${g}, ${b}`;
    }
    return "0, 245, 255";
  }

  function easeOutCubic(x) {
    const t = clamp(x, 0, 1);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeOutBack(x) {
    const t = clamp(x, 0, 1);
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  }

  function formatSceneBadge(index, template) {
    const num = String(index + 1).padStart(2, "0");
    const label = String(template || "scene")
      .replace(/_/g, " ")
      .toUpperCase();
    return `${num} // ${label}`;
  }

  function getCueDuration(action) {
    switch (action) {
      case "pop_headline":
        return 0.42;
      case "highlight_stat":
        return 0.7;
      case "reveal_item":
        return 0.36;
      case "pulse_glow":
        return 0.65;
      case "shake_emphasis":
        return 0.36;
      default:
        return 0.45;
    }
  }

  function normalizeTimelineData(raw) {
    const data = raw && typeof raw === "object" ? raw : {};
    const meta = data.meta && typeof data.meta === "object" ? data.meta : {};
    const scenes = Array.isArray(data.scenes) ? data.scenes : [];
    const cuePoints = Array.isArray(data.cue_points) ? data.cue_points : [];

    let words = Array.isArray(data.words) ? data.words : [];
    if (words.length === 0 && scenes.length > 0) {
      words = scenes.flatMap((scene) =>
        (Array.isArray(scene.words) ? scene.words : []).map((w) => ({
          scene_id: scene.id,
          word: w.word,
          start: w.start,
          end: w.end
        }))
      );
    }

    const lastSceneEnd = scenes.reduce(
      (maxEnd, s) => Math.max(maxEnd, Number(s.end) || 0),
      0
    );
    const totalDuration =
      Number(meta.total_duration) > 0
        ? Number(meta.total_duration)
        : Math.max(lastSceneEnd, 1);

    return {
      jobId: data.job_id || "demo-01",
      meta: {
        title: meta.title || "Neon HyperFrames",
        width: Number(meta.width) || DEFAULT_WIDTH,
        height: Number(meta.height) || DEFAULT_HEIGHT,
        fps: Number(meta.fps) || DEFAULT_FPS,
        totalDuration
      },
      scenes,
      words,
      cuePoints
    };
  }

  function fitViewportToCanvas(rootEl, width, height) {
    if (!rootEl) return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    if (!vw || !vh || (vw === width && vh === height)) {
      rootEl.style.transform = "";
      return;
    }
    const scale = Math.min(vw / width, vh / height);
    if (scale < 1) {
      const offsetX = Math.max(0, (vw - width * scale) / 2);
      rootEl.style.transformOrigin = "top left";
      rootEl.style.transform = `translate(${offsetX.toFixed(2)}px, 0px) scale(${scale.toFixed(4)})`;
    } else {
      rootEl.style.transformOrigin = "top center";
      rootEl.style.transform = "";
    }
  }

  function createCompositionController(timelineData) {
    const model = normalizeTimelineData(timelineData);
    const rootEl = document.getElementById("root");
    const audioEl = document.getElementById("master-voice");
    const sceneLayerEl = document.getElementById("scene-layer");
    const captionTrackEl = document.getElementById("caption-track");
    const progressFillEl = document.getElementById("progress-fill");
    const sceneCounterEl = document.getElementById("scene-counter");
    const jobLabelEl = document.getElementById("studio-job-label");
    const stageEl = document.getElementById("stage");
    const stageGlowRingEl = document.getElementById("stage-glow-ring");

    // Debug HUD elements
    const params = new URLSearchParams(window.location.search);
    const isDebug = params.get("debug") === "1";
    const debugHudEl = document.getElementById("debug-hud");
    const hudEngineEl = document.getElementById("hud-engine");
    const hudTimeEl = document.getElementById("hud-time");
    const hudFrameEl = document.getElementById("hud-frame");
    const hudSceneEl = document.getElementById("hud-scene");
    const hudWordEl = document.getElementById("hud-word");
    const hudCueEl = document.getElementById("hud-cue");
    const hudScrubberEl = document.getElementById("hud-scrubber");
    const hudPlayBtnEl = document.getElementById("hud-play-btn");

    const hasGsap = typeof window.gsap !== "undefined" && typeof window.gsap.timeline === "function";

    if (rootEl) {
      rootEl.setAttribute("data-duration", String(model.meta.totalDuration));
      rootEl.setAttribute("data-width", String(model.meta.width));
      rootEl.setAttribute("data-height", String(model.meta.height));
      rootEl.setAttribute("data-fps", String(model.meta.fps));
    }
    if (audioEl) {
      audioEl.setAttribute("data-duration", String(model.meta.totalDuration));
    }
    if (jobLabelEl) {
      jobLabelEl.textContent = `${String(model.jobId).toUpperCase()} // HYPERFRAMES`;
    }

    fitViewportToCanvas(rootEl, model.meta.width, model.meta.height);
    window.addEventListener("resize", () =>
      fitViewportToCanvas(rootEl, model.meta.width, model.meta.height)
    );

    // Build scenes DOM
    sceneLayerEl.innerHTML = "";
    const sceneRefs = new Map();
    const revealCueByTarget = new Map();

    for (const cue of model.cuePoints) {
      if (cue && cue.matched !== false && cue.action === "reveal_item") {
        revealCueByTarget.set(`${cue.scene_id}::${cue.target}`, cue);
      }
    }

    model.scenes.forEach((scene, index) => {
      const visual = scene.visual || {};
      const accent = visual.accent_color || DEFAULT_ACCENT;
      const accentRgb = hexToRgbTuple(accent);
      const template = visual.template || "hook";

      const card = document.createElement("section");
      card.className = "scene-card";
      card.dataset.sceneId = scene.id;
      card.dataset.template = template;
      card.style.setProperty("--accent", accent);
      card.style.setProperty("--accent-rgb", accentRgb);

      const badge = document.createElement("div");
      badge.className = "scene-badge";
      badge.dataset.target = "badge";
      badge.textContent = formatSceneBadge(index, template);

      const headline = document.createElement("h1");
      headline.className = "scene-headline";
      headline.dataset.target = "headline";
      headline.textContent = visual.headline || scene.text || "";

      const subheadline = document.createElement("p");
      subheadline.className = "scene-subheadline";
      subheadline.dataset.target = "subheadline";
      subheadline.textContent = visual.subheadline || "";

      card.appendChild(badge);
      card.appendChild(headline);
      if (visual.subheadline) {
        card.appendChild(subheadline);
      }

      const items = Array.isArray(visual.items) ? visual.items : [];
      let itemsContainer = null;
      if (items.length > 0) {
        itemsContainer = document.createElement("div");
        itemsContainer.className = "scene-items";

        items.forEach((itemText, itemIdx) => {
          const targetKey = `item-${itemIdx}`;
          const itemEl = document.createElement("div");
          itemEl.className = "scene-item";
          itemEl.dataset.target = targetKey;

          const idxChip = document.createElement("span");
          idxChip.className = "scene-item__index";
          idxChip.textContent = String(itemIdx + 1).padStart(2, "0");

          const txtSpan = document.createElement("span");
          txtSpan.className = "scene-item__text";
          txtSpan.textContent = itemText;

          itemEl.appendChild(idxChip);
          itemEl.appendChild(txtSpan);
          itemsContainer.appendChild(itemEl);
        });

        if (template === "stat_card") {
          const statPanel = document.createElement("div");
          statPanel.className = "stat-panel";
          statPanel.appendChild(itemsContainer);
          card.appendChild(statPanel);
        } else {
          card.appendChild(itemsContainer);
        }
      }

      sceneLayerEl.appendChild(card);

      const targets = {
        stage: stageEl,
        card,
        badge,
        headline,
        subheadline,
        glowRing: stageGlowRingEl
      };
      card.querySelectorAll("[data-target]").forEach((el) => {
        targets[el.dataset.target] = el;
      });

      sceneRefs.set(scene.id, {
        index,
        scene,
        accent,
        accentRgb,
        card,
        targets
      });
    });

    // Build karaoke caption groups per scene
    captionTrackEl.innerHTML = "";
    const wordRefs = [];
    const wordsByScene = new Map();

    for (const w of model.words) {
      if (!wordsByScene.has(w.scene_id)) {
        wordsByScene.set(w.scene_id, []);
      }
      wordsByScene.get(w.scene_id).push(w);
    }

    const sceneWordContainers = new Map();
    model.scenes.forEach((scene) => {
      const container = document.createElement("div");
      container.className = "caption-scene-group";
      container.dataset.sceneId = scene.id;
      container.style.display = "none";
      container.style.flexWrap = "wrap";
      container.style.justifyContent = "center";
      container.style.alignItems = "baseline";
      container.style.gap = "8px 6px";

      const sceneWords = wordsByScene.get(scene.id) || [];
      sceneWords.forEach((w) => {
        const span = document.createElement("span");
        span.className = "word-token";
        span.textContent = w.word;
        container.appendChild(span);
        wordRefs.push({
          sceneId: scene.id,
          word: w.word,
          start: Number(w.start) || 0,
          end: Number(w.end) || 0,
          el: span
        });
      });

      captionTrackEl.appendChild(container);
      sceneWordContainers.set(scene.id, container);
    });

    function resolveTargetElement(cue) {
      const ref = sceneRefs.get(cue.scene_id);
      if (!ref) return stageEl;
      if (cue.target === "stage") return stageEl;
      return ref.targets[cue.target] || ref.targets.headline || ref.card;
    }

    function findActiveScene(t) {
      if (model.scenes.length === 0) return null;
      for (const s of model.scenes) {
        if (t >= Number(s.start) && t < Number(s.end)) {
          return s;
        }
      }
      if (t >= Number(model.scenes[model.scenes.length - 1].end)) {
        return model.scenes[model.scenes.length - 1];
      }
      return model.scenes[0];
    }

    // Deterministic DOM sync invoked on every seek/frame (both GSAP and fallback)
    function syncDeterministicState(rawTime) {
      const total = model.meta.totalDuration;
      const t = clamp(Number(rawTime) || 0, 0, total);
      const progress = total > 0 ? clamp(t / total, 0, 1) : 0;

      if (progressFillEl && !hasGsap) {
        progressFillEl.style.transform = `scaleX(${progress.toFixed(5)})`;
      }

      const activeScene = findActiveScene(t);
      const activeSceneId = activeScene ? activeScene.id : null;

      // Update theme accent & scene counter
      if (activeScene) {
        const ref = sceneRefs.get(activeScene.id);
        if (rootEl && ref) {
          rootEl.style.setProperty("--accent", ref.accent);
          rootEl.style.setProperty("--accent-rgb", ref.accentRgb);
        }
        if (sceneCounterEl && ref) {
          const cur = String(ref.index + 1).padStart(2, "0");
          const tot = String(model.scenes.length).padStart(2, "0");
          sceneCounterEl.textContent = `${cur} / ${tot}`;
        }
      }

      // Scene visibility + fallback enter/exit motion
      sceneRefs.forEach((ref, sceneId) => {
        const isActive = sceneId === activeSceneId;
        ref.card.classList.toggle("is-active", isActive);

        if (!hasGsap) {
          const sStart = Number(ref.scene.start) || 0;
          const sEnd = Number(ref.scene.end) || total;
          const fadeInDur = Math.min(0.32, Math.max(0.12, (sEnd - sStart) * 0.2));
          const fadeOutDur = Math.min(0.24, Math.max(0.1, (sEnd - sStart) * 0.15));

          let opacity = 0;
          let translateY = 26;
          let scale = 0.97;

          if (t >= sStart && t <= sEnd) {
            const enterP = easeOutCubic((t - sStart) / fadeInDur);
            const exitP =
              sEnd - t < fadeOutDur && ref.index < model.scenes.length - 1
                ? clamp((sEnd - t) / fadeOutDur, 0, 1)
                : 1;
            opacity = enterP * exitP;
            translateY = (1 - enterP) * 26;
            scale = 0.97 + 0.03 * enterP;
          } else if (ref.index === model.scenes.length - 1 && t > sEnd) {
            opacity = 1;
            translateY = 0;
            scale = 1;
          }

          ref.card.style.opacity = opacity.toFixed(4);
          ref.card.style.transform = `translate3d(0, ${translateY.toFixed(2)}px, 0) scale(${scale.toFixed(4)})`;
        }
      });

      // Fallback cue animations & deterministic cue-burst classes (both modes)
      const activeCues = [];
      // Clear transient cue classes
      sceneRefs.forEach((ref) => {
        Object.values(ref.targets).forEach((el) => {
          if (el && el.classList) {
            el.classList.remove("cue-pop-active", "cue-highlight-active", "cue-pulse-active");
          }
        });
        ref.card.classList.remove("cue-pulse-active");
      });

      if (!hasGsap) {
        // Reset per-target transforms before applying active cue transforms
        sceneRefs.forEach((ref) => {
          Object.entries(ref.targets).forEach(([key, el]) => {
            if (!el || key === "card" || key === "glowRing") return;
            if (key.startsWith("item-")) {
              const revealCue = revealCueByTarget.get(`${ref.scene.id}::${key}`);
              if (revealCue) {
                const trig = Number(revealCue.trigger_time) || 0;
                const dur = getCueDuration("reveal_item");
                const p = easeOutCubic((t - trig) / dur);
                el.style.opacity = (t < trig ? 0 : p).toFixed(4);
                el.style.transform = `translate3d(${((1 - p) * -28).toFixed(2)}px, 0, 0) scale(${(0.95 + 0.05 * p).toFixed(4)})`;
              } else {
                el.style.opacity = "1";
                el.style.transform = "none";
              }
            } else {
              el.style.transform = "none";
            }
          });
        });
        if (stageGlowRingEl) {
          stageGlowRingEl.style.transform = "scale(1)";
          stageGlowRingEl.style.opacity = "0.5";
        }
      }

      for (const cue of model.cuePoints) {
        if (!cue || cue.matched === false) continue;
        const trig = Number(cue.trigger_time) || 0;
        const dur = getCueDuration(cue.action);
        const dt = t - trig;
        if (dt < 0 || dt > dur) continue;

        activeCues.push(`${cue.id}:${cue.action}`);
        const targetEl = resolveTargetElement(cue);
        const ref = sceneRefs.get(cue.scene_id);
        const p = clamp(dt / dur, 0, 1);

        if (cue.action === "pop_headline") {
          targetEl.classList.add("cue-pop-active");
          if (!hasGsap) {
            const burst = Math.sin(p * Math.PI);
            const s = 1 + 0.09 * burst;
            const y = -8 * burst;
            targetEl.style.transform = `translate3d(0, ${y.toFixed(2)}px, 0) scale(${s.toFixed(4)})`;
          }
        } else if (cue.action === "highlight_stat") {
          targetEl.classList.add("cue-highlight-active");
          if (!hasGsap) {
            const burst = Math.sin(p * Math.PI);
            const s = 1 + 0.045 * burst;
            targetEl.style.transform = `scale(${s.toFixed(4)})`;
          }
        } else if (cue.action === "pulse_glow") {
          if (ref) ref.card.classList.add("cue-pulse-active");
          if (!hasGsap && stageGlowRingEl) {
            const burst = Math.sin(p * Math.PI);
            stageGlowRingEl.style.transform = `scale(${(1 + 0.14 * burst).toFixed(4)})`;
            stageGlowRingEl.style.opacity = (0.5 + 0.45 * burst).toFixed(4);
          }
        } else if (cue.action === "shake_emphasis") {
          targetEl.classList.add("cue-pop-active");
          if (!hasGsap) {
            const decay = 1 - p;
            const dx = Math.sin(p * Math.PI * 6) * 11 * decay;
            targetEl.style.transform = `translate3d(${dx.toFixed(2)}px, 0, 0)`;
          }
        } else if (cue.action === "reveal_item") {
          targetEl.classList.add("cue-highlight-active");
        }
      }

      // Word-by-word karaoke highlight
      let activeWordText = "-";
      sceneWordContainers.forEach((container, sceneId) => {
        container.style.display = sceneId === activeSceneId ? "flex" : "none";
      });

      for (const w of wordRefs) {
        if (w.sceneId !== activeSceneId) {
          w.el.classList.remove("is-active", "is-spoken");
          continue;
        }
        const isCurrent = t >= w.start && t < w.end;
        const isPast = t >= w.end;
        w.el.classList.toggle("is-active", isCurrent);
        w.el.classList.toggle("is-spoken", !isCurrent && isPast);
        if (isCurrent) {
          activeWordText = w.word;
        }
      }

      // Update ?debug=1 Sync HUD
      if (isDebug && debugHudEl) {
        debugHudEl.hidden = false;
        if (hudEngineEl) hudEngineEl.textContent = hasGsap ? "GSAP" : "FALLBACK";
        if (hudTimeEl) hudTimeEl.textContent = `${t.toFixed(3)}s`;
        if (hudFrameEl) hudFrameEl.textContent = String(Math.floor(t * model.meta.fps));
        if (hudSceneEl) hudSceneEl.textContent = activeSceneId || "-";
        if (hudWordEl) hudWordEl.textContent = activeWordText;
        if (hudCueEl) hudCueEl.textContent = activeCues.length ? activeCues.join(", ") : "none";
        if (hudScrubberEl) {
          hudScrubberEl.max = String(total);
          hudScrubberEl.value = String(t);
        }
      }
    }

    // Build timeline controller (GSAP paused timeline or deterministic fallback)
    let controller;

    if (hasGsap) {
      const gsap = window.gsap;
      const masterTl = gsap.timeline({
        paused: true,
        onUpdate: () => syncDeterministicState(masterTl.time())
      });

      // Base timeline span across totalDuration
      if (progressFillEl) {
        masterTl.fromTo(
          progressFillEl,
          { scaleX: 0 },
          { scaleX: 1, duration: model.meta.totalDuration, ease: "none" },
          0
        );
      } else {
        masterTl.to({}, { duration: model.meta.totalDuration }, 0);
      }

      // Scene transitions bound to scenes[].start / scenes[].end
      model.scenes.forEach((scene, idx) => {
        const ref = sceneRefs.get(scene.id);
        if (!ref) return;
        const sStart = Number(scene.start) || 0;
        const sEnd = Number(scene.end) || model.meta.totalDuration;
        const sDur = Math.max(0.1, sEnd - sStart);
        const fadeIn = Math.min(0.32, sDur * 0.25);
        const fadeOut = Math.min(0.24, sDur * 0.2);

        masterTl.set(ref.card, { opacity: 0, y: 26, scale: 0.97 }, 0);
        masterTl.to(
          ref.card,
          { opacity: 1, y: 0, scale: 1, duration: fadeIn, ease: "power3.out" },
          sStart
        );

        if (idx < model.scenes.length - 1) {
          masterTl.to(
            ref.card,
            {
              opacity: 0,
              y: -18,
              scale: 0.985,
              duration: fadeOut,
              ease: "power2.in"
            },
            Math.max(sStart + fadeIn, sEnd - fadeOut)
          );
        }

        // Pre-hide items that have an explicit reveal_item cue in this scene
        Object.entries(ref.targets).forEach(([key, el]) => {
          if (key.startsWith("item-") && revealCueByTarget.has(`${scene.id}::${key}`)) {
            masterTl.set(el, { opacity: 0, x: -28, scale: 0.95 }, sStart);
          }
        });
      });

      // Cue kinetic animations strictly at cue_points[].trigger_time
      for (const cue of model.cuePoints) {
        if (!cue || cue.matched === false) continue;
        const trig = Math.max(0, Number(cue.trigger_time) || 0);
        const targetEl = resolveTargetElement(cue);

        switch (cue.action) {
          case "pop_headline": {
            masterTl
              .to(targetEl, { scale: 1.09, y: -8, duration: 0.16, ease: "power2.out" }, trig)
              .to(targetEl, { scale: 1, y: 0, duration: 0.26, ease: "back.out(2)" }, trig + 0.16);
            break;
          }
          case "highlight_stat": {
            masterTl
              .to(targetEl, { scale: 1.045, duration: 0.2, ease: "power2.out" }, trig)
              .to(targetEl, { scale: 1, duration: 0.4, ease: "power2.inOut" }, trig + 0.2);
            break;
          }
          case "reveal_item": {
            masterTl.to(
              targetEl,
              { opacity: 1, x: 0, scale: 1, duration: 0.34, ease: "power3.out" },
              trig
            );
            break;
          }
          case "pulse_glow": {
            if (stageGlowRingEl) {
              masterTl
                .to(
                  stageGlowRingEl,
                  { scale: 1.14, opacity: 0.95, duration: 0.25, ease: "power2.out" },
                  trig
                )
                .to(
                  stageGlowRingEl,
                  { scale: 1, opacity: 0.5, duration: 0.4, ease: "power2.inOut" },
                  trig + 0.25
                );
            }
            break;
          }
          case "shake_emphasis": {
            masterTl
              .to(targetEl, { x: -11, duration: 0.06, ease: "none" }, trig)
              .to(targetEl, { x: 11, duration: 0.06, ease: "none" }, trig + 0.06)
              .to(targetEl, { x: -7, duration: 0.06, ease: "none" }, trig + 0.12)
              .to(targetEl, { x: 7, duration: 0.06, ease: "none" }, trig + 0.18)
              .to(targetEl, { x: -3, duration: 0.06, ease: "none" }, trig + 0.24)
              .to(targetEl, { x: 0, duration: 0.06, ease: "none" }, trig + 0.3);
            break;
          }
          default:
            break;
        }
      }

      masterTl.seek(0);
      syncDeterministicState(0);
      controller = masterTl;
    } else {
      let currentTime = 0;
      let isPaused = true;
      const total = model.meta.totalDuration;

      controller = {
        seek(timeSeconds) {
          currentTime = clamp(Number(timeSeconds) || 0, 0, total);
          syncDeterministicState(currentTime);
          return this;
        },
        time(value) {
          if (typeof value === "number") {
            return this.seek(value);
          }
          return currentTime;
        },
        progress(value) {
          if (typeof value === "number") {
            return this.seek(clamp(value, 0, 1) * total);
          }
          return total > 0 ? currentTime / total : 0;
        },
        duration() {
          return total;
        },
        totalDuration() {
          return total;
        },
        pause() {
          isPaused = true;
          return this;
        },
        play() {
          isPaused = false;
          return this;
        },
        paused() {
          return isPaused;
        },
        kill() {}
      };

      controller.seek(0);
    }

    // Wire interactive preview controls when ?debug=1
    if (isDebug && debugHudEl) {
      let rafId = null;
      let playing = false;
      let startPerf = 0;
      let startOffset = 0;

      const stopPlayback = () => {
        playing = false;
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        if (audioEl && !audioEl.paused) {
          audioEl.pause();
        }
        if (hudPlayBtnEl) hudPlayBtnEl.textContent = "Play";
      };

      const stepPlayback = () => {
        if (!playing) return;
        const elapsed = (performance.now() - startPerf) / 1000;
        const nextT = startOffset + elapsed;
        if (nextT >= model.meta.totalDuration) {
          controller.seek(model.meta.totalDuration);
          stopPlayback();
          return;
        }
        controller.seek(nextT);
        rafId = requestAnimationFrame(stepPlayback);
      };

      if (hudScrubberEl) {
        hudScrubberEl.addEventListener("input", (evt) => {
          stopPlayback();
          const t = Number(evt.target.value) || 0;
          controller.seek(t);
          if (audioEl) {
            try {
              audioEl.currentTime = t;
            } catch (_) {
              // Ignore if audio metadata not loaded yet
            }
          }
        });
      }

      if (hudPlayBtnEl) {
        hudPlayBtnEl.addEventListener("click", () => {
          if (playing) {
            stopPlayback();
            return;
          }
          const cur = typeof controller.time === "function" ? controller.time() : 0;
          startOffset = cur >= model.meta.totalDuration ? 0 : cur;
          startPerf = performance.now();
          playing = true;
          hudPlayBtnEl.textContent = "Pause";
          if (audioEl) {
            try {
              audioEl.currentTime = startOffset;
              audioEl.play().catch(() => {});
            } catch (_) {
              // Autoplay blocked or audio missing
            }
          }
          rafId = requestAnimationFrame(stepPlayback);
        });
      }
    }

    return controller;
  }

  function initComposition() {
    if (window.__TIMELINE_DATA__) {
      window.__timelines.root = createCompositionController(window.__TIMELINE_DATA__);
      return;
    }

    // Register immediate proxy timeline while fetching assets/current/timeline.json
    let pendingTime = 0;
    const proxy = {
      seek(t) {
        pendingTime = Number(t) || 0;
        return this;
      },
      time(t) {
        if (typeof t === "number") {
          pendingTime = t;
          return this;
        }
        return pendingTime;
      },
      progress(p) {
        if (typeof p === "number") {
          pendingTime = clamp(p, 0, 1) * 16.5;
          return this;
        }
        return pendingTime / 16.5;
      },
      duration() {
        return 16.5;
      },
      totalDuration() {
        return 16.5;
      },
      pause() {
        return this;
      },
      paused() {
        return true;
      }
    };
    window.__timelines.root = proxy;

    if (typeof fetch === "function") {
      fetch("assets/current/timeline.json")
        .then((res) => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.json();
        })
        .then((data) => {
          window.__TIMELINE_DATA__ = data;
          const ctrl = createCompositionController(data);
          ctrl.seek(pendingTime);
          window.__timelines.root = ctrl;
        })
        .catch(() => {
          // Remain on empty placeholder if no bundle has been synced yet
          window.__timelines.root = createCompositionController({
            job_id: "unsynced",
            meta: { total_duration: 16.5, width: 1080, height: 1920, fps: 30 },
            scenes: [
              {
                id: "scene_01",
                start: 0,
                end: 16.5,
                visual: {
                  template: "hook",
                  headline: "Neon HyperFrames Studio",
                  subheadline: "Run: node scripts/sync-bundle.mjs demo-01",
                  accent_color: "#00F5FF",
                  items: ["Waiting for timeline.json"]
                }
              }
            ],
            words: [],
            cue_points: []
          });
        });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initComposition);
  } else {
    initComposition();
  }
})();
